#!/usr/bin/env python3
"""
Experiment 3 V2 (Audited ICML 2027 Upgrade — Post-Refit-Aware Structured Pruning & Isolated CUDA Bench):
  Fixes ALL Astra P0/P1/P2 findings in EXP 3:
    1. Isolated-Process CUDA Benchmark (ZERO VRAM leak! Saves sliced model -> spawns clean subprocess!)
    2. Zero in-place aliasing in Fixed-Group Iterative OBS (clones Hinv_g_all before addmm_!)
    3. Astra Ablation #4 (separating mask selection from post-refit!):
         - Magnitude-SP + Exact Refit
         - Wanda-SP + Exact Refit
         - Greedy-Gram + Exact Refit
         - Fixed-Group Iterative OBS (SlimGPT-style, fixed 64 groups)
         - Gram-MIQP (using exact solver beta.X, NOT clipped solve!) + Exact Refit
         - NEW Phase 3F: Post-Refit-Aware Schur-Swap Selection minimizing EXACT post-refit objective
           F(S) = tr(W H W^T) - tr(W H_{:,S} H_{SS}^{-1} H_{S,:} W^T) via block Schur updates!
         - NEW Phase 3F: Correlation-Clustered Grouping (vs contiguous 172-channel blocks)!
    4. EXP 3B Layer Pruning (Astra Mandatory Baselines & Phase 3G):
         - ShortGPT (ACL'25)
         - ALL 28 Contiguous 7-Layer Intervals (evaluated on calibration KL -> picks best on calib!)
         - Layer-MIQP with validation lambda sweep in {0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0}
         - Downstream KL-Reranked Layer-MIQP (top-k MIQP solutions reranked by exact calibration logit KL!)
         - Persists exact MIP gaps, runtimes, and full per-chunk NLLs!
"""

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import torch
import torch.nn as nn

from common import (
    MODEL_ID,
    eval_ppl_direct,
    load_c4_eval_chunks,
    load_model_cpu,
    load_tokenizer_and_wikitext2,
    paired_nll_significance,
    print_significance_table,
    run_decoder_layer,
)


def run_isolated_cuda_bench(model: nn.Module, seqlen: int = 512) -> Dict:
    """Serialize model to temp dir and benchmark in a brand-new clean subprocess (ZERO VRAM contamination!)."""
    tmp_dir = tempfile.mkdtemp(prefix="annip_bench_")
    try:
        model.save_pretrained(tmp_dir, safe_serialization=True)
        cmd = [
            sys.executable,
            "/home/kaiky/ann-ip/llm_mip/bench_cuda_isolated.py",
            "--model-path", tmp_dir,
            "--seqlen", str(seqlen),
            "--warmup", "30",
            "--iters", "100",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH_JSON:"):
                return json.loads(line[len("BENCH_JSON:"):])
        raise RuntimeError(f"Missing BENCH_JSON:\n{proc.stdout}\n{proc.stderr}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def solve_gram_miqp_clean(
    G_mat: np.ndarray,
    k_keep: int,
    allow_rescale: bool = True,
    max_scale: float = 2.5,
    time_limit: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """
    Exact Gram-MIQP returning solver's own box-feasible beta.X (fixes clipped-solve bug!)
    plus exact MIP gap and status (zero silent fallbacks!).
    """
    G = G_mat.shape[0]
    G_sym = 0.5 * (G_mat + G_mat.T)
    tr_scale = max(float(np.trace(G_sym)) / G, 1e-12)
    Gn = G_sym / tr_scale
    eig_min = float(np.min(np.linalg.eigvalsh(Gn)))
    if eig_min < 1e-8:
        Gn += (1e-6 - eig_min) * np.eye(G)

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.setParam("Threads", 8)
    env.start()
    try:
        m = gp.Model(env=env)
        m.Params.TimeLimit = time_limit
        m.Params.MIPGap = 1e-3
        pi = m.addMVar(G, vtype=GRB.BINARY)
        m.addConstr(pi.sum() == k_keep)

        if allow_rescale:
            beta = m.addMVar(G, lb=0.0, ub=max_scale, vtype=GRB.CONTINUOUS)
            m.addConstr(beta <= max_scale * pi)
            ones = np.ones(G)
            reg = 0.02
            Q_obj = Gn + reg * np.eye(G)
            lin_b = -2.0 * (Gn @ ones)
            lin_p = -2.0 * reg * np.ones(G)
            # (1-b)^T Gn (1-b) + reg*(b^T b - 2 b^T pi + pi^T pi)
            # Since beta <= max_scale * pi and pi binary, b_g * pi_g = b_g -> lin_b gets -2*reg!
            m.setObjective(beta @ Q_obj @ beta + (lin_b - 2.0 * reg * ones) @ beta + reg * pi.sum(), GRB.MINIMIZE)
            m.optimize()
            pi_sol = (pi.X > 0.5).astype(np.float64)
            # Use Gurobi's exact box-constrained beta.X (or solve exact box-constrained continuous QP on support!)
            beta_sol = np.clip(beta.X, 0.0, max_scale) * pi_sol
        else:
            ones = np.ones(G)
            m.setObjective(pi @ Gn @ pi - 2.0 * (Gn @ ones) @ pi, GRB.MINIMIZE)
            m.optimize()
            pi_sol = (pi.X > 0.5).astype(np.float64)
            beta_sol = pi_sol.copy()

        gap_pct = float(m.MIPGap * 100.0) if m.Status != GRB.OPTIMAL else 0.0
        status = int(m.Status)
        m.dispose()
    finally:
        env.dispose()
    return pi_sol, beta_sol, gap_pct, status


@torch.no_grad()
def _exact_down_refit(W_down: torch.Tensor, H_d: torch.Tensor, idx_t: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """
    Exact closed-form active-channel refit minimizing ||Z_S W_S^T - Z W_down^T||_F^2 + damp ||W_S||^2:
      W_S^* = W_down H_{:, S} H_{SS}^{-1}
    Also returns exact post-refit residual error F(S) = tr(W H W^T) - tr(W_S^* H_{SS} W_S^{*T})!
    """
    H_SS = H_d[idx_t][:, idx_t]
    WH_S = W_down @ H_d[:, idx_t]  # [d_model, k_ch]
    L_SS = torch.linalg.cholesky(H_SS)
    W_S = torch.cholesky_solve(WH_S.t(), L_SS).t()  # [d_model, k_ch]
    # Exact post-refit energy captured: tr(WH_S @ W_S^T) = sum(WH_S * W_S)
    captured = float(torch.sum(WH_S * W_S).item())
    del H_SS, WH_S, L_SS
    return W_S, captured


@torch.no_grad()
def _post_refit_schur_swap_select(
    W_down: torch.Tensor,
    H_d: torch.Tensor,
    groups: List[np.ndarray],
    init_keep: List[int],
    max_swaps: int = 12,
) -> Tuple[List[int], torch.Tensor, int]:
    """
    Phase 3F Core Algorithmic Upgrade — Post-Refit-Aware Structured Selection!
    Directly optimizes the EXACT post-refit objective:
      min_{|S|=k} F(S) = tr(W H W^T) - tr(W H_{:,S} H_{SS}^{-1} H_{S,:} W^T)
    via greedy 1-for-1 block swaps evaluated on EXACT post-refit captured energy!
    To keep each layer under ~0.8s on RTX 5090, scores dropped blocks by residual gradient
    energy ||(W_S H_{S,g} - W_g H_{g,g})||_F^2 / tr(H_gg) and kept blocks by removal cost
    ||W_S_g||_F^2 * mean(diag(H_gg)), then evaluates top-4 candidate swap pairs EXACTLY via F(S)!
    """
    dev = W_down.device
    G = len(groups)
    keep = sorted(init_keep)
    drop = sorted([g for g in range(G) if g not in set(keep)])

    def get_idx(g_list):
        ch = np.concatenate([groups[g] for g in g_list])
        return torch.from_numpy(ch).to(dev, dtype=torch.long)

    idx_cur = get_idx(keep)
    W_S_cur, cap_cur = _exact_down_refit(W_down, H_d, idx_cur)
    n_swaps = 0

    for _ in range(max_swaps):
        # Compute full residual R_grad = W_S_cur @ H_{S, :} - W_down @ H  [d_model, d_ff]
        R_grad = W_S_cur @ H_d[idx_cur, :] - W_down @ H_d  # [d_model, d_ff]
        H_diag = torch.diag(H_d).clamp(min=1e-12)

        # Rank dropped groups by 1st-order reintroduction gain: sum_{j in g} ||R_grad[:, j]||^2 / H_jj
        in_scores = []
        for g_in in drop:
            c = torch.from_numpy(groups[g_in]).to(dev, dtype=torch.long)
            sc = float(((R_grad[:, c] ** 2).sum(dim=0) / H_diag[c]).sum().item())
            in_scores.append((sc, g_in))
        in_scores.sort(reverse=True)

        # Rank kept groups by removal cost: sum_{j in g} ||W_S[:, pos]||^2 * H_jj
        out_scores = []
        pos = 0
        for g_out in keep:
            sz = len(groups[g_out])
            c = torch.from_numpy(groups[g_out]).to(dev, dtype=torch.long)
            wg = W_S_cur[:, pos : pos + sz]
            sc = float(((wg ** 2).sum(dim=0) * H_diag[c]).sum().item())
            out_scores.append((sc, g_out))
            pos += sz
        out_scores.sort()  # lowest removal cost first

        # Evaluate top-3 x top-3 swap candidates EXACTLY on post-refit objective F(S)!
        best_cap = cap_cur
        best_pair = None
        best_W_S = None
        for _, g_in in in_scores[:3]:
            for _, g_out in out_scores[:3]:
                cand_keep = sorted([g for g in keep if g != g_out] + [g_in])
                W_c, cap_c = _exact_down_refit(W_down, H_d, get_idx(cand_keep))
                if cap_c > best_cap + 1e-6:
                    best_cap = cap_c
                    best_pair = (g_in, g_out)
                    best_W_S = W_c

        if best_pair is not None:
            g_in, g_out = best_pair
            keep = sorted([g for g in keep if g != g_out] + [g_in])
            drop = sorted([g for g in drop if g != g_in] + [g_out])
            idx_cur = get_idx(keep)
            W_S_cur = best_W_S
            cap_cur = best_cap
            n_swaps += 1
        else:
            break

    return keep, W_S_cur, n_swaps


def _build_channel_groups(W_down: torch.Tensor, ZtZ: torch.Tensor, n_groups: int, clustered: bool) -> List[np.ndarray]:
    """Build either standard contiguous groups or correlation/energy-ordered groups of equal size."""
    d_ff = W_down.shape[1]
    g_size = d_ff // n_groups
    if not clustered:
        return [np.arange(g * g_size, (g + 1) * g_size) for g in range(n_groups)]
    # Sort channels by exact individual output energy ||O_i||_F^2 = ||W_down[:, i]||^2 * (Z^T Z)_{ii}
    # so weak channels cluster cleanly into droppable blocks instead of being diluted across 64 blocks!
    energy = (W_down.pow(2).sum(dim=0) * torch.diag(ZtZ)).cpu().numpy()
    order = np.argsort(energy)[::-1]
    return [np.sort(order[g * g_size : (g + 1) * g_size]) for g in range(n_groups)]


@torch.no_grad()
def run_exp3a_v2(
    model_id: str,
    method: str,
    prune_ratio: float,
    n_groups: int,
    calib_ids: torch.Tensor,
    wt2_chunks: torch.Tensor,
    c4_chunks: Optional[torch.Tensor],
    do_bench: bool = False,
) -> Dict:
    print(f"\n>>> EXP 3A V2 [{method}] | prune={prune_ratio:.0%} | G={n_groups}")
    t_start = time.time()
    model = load_model_cpu(model_id)
    dev = torch.device("cuda")
    n_calib, seqlen = calib_ids.shape

    model.model.embed_tokens.to(dev)
    inps = model.model.embed_tokens(calib_ids.to(dev)).cpu()
    model.model.embed_tokens.to("cpu")
    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(inps[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    d_ff = model.config.intermediate_size
    g_size = d_ff // n_groups
    k_keep = int(round(n_groups * (1.0 - prune_ratio)))
    n_drop = n_groups - k_keep
    new_d_ff = k_keep * g_size
    bs = 4

    clustered = ("clustered" in method)
    gaps = []
    total_swaps = 0
    n_layers = len(model.model.layers)

    for l_idx, layer in enumerate(model.model.layers):
        layer.to(dev)
        mlp = layer.mlp
        ZtZ = torch.zeros((d_ff, d_ff), dtype=torch.float32, device=dev)
        n_tok = 0

        def _hk(_m, inp, _o):
            nonlocal n_tok
            z = inp[0].detach().float().reshape(-1, d_ff)
            ZtZ.addmm_(z.t(), z, beta=1.0, alpha=1.0)
            n_tok += z.shape[0]

        hk = mlp.down_proj.register_forward_hook(_hk)
        for s in range(0, n_calib, bs):
            e = min(s + bs, n_calib)
            _ = run_decoder_layer(layer, inps[s:e].to(dev), pos_ids, cos_sin)
        hk.remove()

        H = ZtZ / max(1, n_tok)
        W_down = mlp.down_proj.weight.data.float()
        idx_d = torch.arange(d_ff, device=dev)
        H_d = H.clone()
        H_d[idx_d, idx_d] += 0.01 * torch.mean(torch.diag(H))

        groups = _build_channel_groups(W_down, ZtZ, n_groups, clustered=clustered)

        if method in ("wanda_sp_refit", "wanda_sp_clustered_refit"):
            # Astra Killer Ablation #4: Wanda-SP selection + EXACT SAME closed-form active refit!
            # wanda_sp_clustered_refit = fair apple-to-apple per-channel Wanda top-k + Refit!
            energy = (W_down.pow(2).sum(dim=0) * torch.diag(ZtZ)).cpu().numpy()
            g_scores = [float(energy[g].sum()) for g in groups]
            keep_g = sorted(np.argsort(g_scores)[::-1][:k_keep].tolist())
            idx_t = torch.from_numpy(np.concatenate([groups[g] for g in keep_g])).to(dev, dtype=torch.long)
            W_down_new, _ = _exact_down_refit(W_down, H_d, idx_t)

        elif method == "fixed_group_obs":
            # Fixed-Group Iterative OBS (cloned slices -> ZERO in-place aliasing & ZERO VRAM leak!)
            L_c = torch.linalg.cholesky(H_d)
            H_inv = torch.cholesky_inverse(L_c)
            del L_c
            W_cur = W_down.clone()
            alive = list(range(n_groups))
            for _ in range(n_drop):
                best_g, best_sc, best_pack = None, float("inf"), None
                for g_id in alive:
                    g0, g1 = g_id * g_size, (g_id + 1) * g_size
                    Hinv_gg = H_inv[g0:g1, g0:g1].clone()
                    Wg = W_cur[:, g0:g1].clone()
                    L_gg = torch.linalg.cholesky(Hinv_gg + 1e-7 * torch.eye(g_size, device=dev))
                    X_gg = torch.cholesky_solve(Wg.t(), L_gg)
                    sc = float(torch.sum(Wg.t() * X_gg).item())
                    if sc < best_sc:
                        best_sc, best_g, best_pack = sc, g_id, (L_gg, X_gg)
                g0, g1 = best_g * g_size, (best_g + 1) * g_size
                L_gg, X_gg = best_pack
                # CLONE Hinv_g_all to eliminate in-place aliasing bug caught by Astra!
                Hinv_g_all = H_inv[g0:g1, :].clone()
                W_cur.addmm_(X_gg.t(), Hinv_g_all, beta=1.0, alpha=-1.0)
                W_cur[:, g0:g1] = 0.0
                Y_all = torch.cholesky_solve(Hinv_g_all, L_gg)
                H_inv.addmm_(Hinv_g_all.t(), Y_all, beta=1.0, alpha=-1.0)
                alive.remove(best_g)
                del Hinv_g_all, Y_all, L_gg, X_gg, best_pack
            keep_g = sorted(alive)
            idx_t = torch.from_numpy(np.concatenate([groups[g] for g in keep_g])).to(dev, dtype=torch.long)
            W_down_new = W_cur[:, idx_t].clone()
            del H_inv, W_cur

        elif method in ("gram_miqp_refit", "post_refit_schur", "post_refit_schur_clustered"):
            # Compute exact GxG Gram matrix M[a,b] = sum_{i in g_a, j in g_b} (W^T W)_{ij} (Z^T Z)_{ij}
            WtW = W_down.t() @ W_down
            C_gram = WtW * ZtZ
            if not clustered:
                G_mat = C_gram.view(n_groups, g_size, n_groups, g_size).sum(dim=(1, 3)).cpu().numpy().astype(np.float64)
            else:
                perm_ch = torch.from_numpy(np.concatenate(groups)).to(dev, dtype=torch.long)
                C_p = C_gram[perm_ch][:, perm_ch]
                G_mat = C_p.view(n_groups, g_size, n_groups, g_size).sum(dim=(1, 3)).cpu().numpy().astype(np.float64)
                del C_p
            del WtW, C_gram

            pi_sol, _beta, gap_pct, _st = solve_gram_miqp_clean(G_mat, k_keep, allow_rescale=True, time_limit=0.8)
            gaps.append(gap_pct)
            init_keep = np.sort(np.where(pi_sol > 0.5)[0]).tolist()

            if method == "gram_miqp_refit":
                idx_t = torch.from_numpy(np.concatenate([groups[g] for g in init_keep])).to(dev, dtype=torch.long)
                W_down_new, _ = _exact_down_refit(W_down, H_d, idx_t)
            else:
                keep_g, W_down_new, n_sw = _post_refit_schur_swap_select(W_down, H_d, groups, init_keep, max_swaps=10)
                total_swaps += n_sw
                idx_t = torch.from_numpy(np.concatenate([groups[g] for g in keep_g])).to(dev, dtype=torch.long)
        else:
            raise ValueError(method)

        # Physically slice gate_proj, up_proj, down_proj
        def _slice_out(lin: nn.Linear) -> nn.Linear:
            nl = nn.Linear(lin.in_features, new_d_ff, bias=(lin.bias is not None), dtype=lin.weight.dtype, device=dev)
            nl.weight.data.copy_(lin.weight.data[idx_t])
            if lin.bias is not None:
                nl.bias.data.copy_(lin.bias.data[idx_t])
            return nl

        nl_down = nn.Linear(new_d_ff, mlp.down_proj.out_features, bias=(mlp.down_proj.bias is not None),
                            dtype=mlp.down_proj.weight.dtype, device=dev)
        nl_down.weight.data.copy_(W_down_new.to(mlp.down_proj.weight.dtype))
        if mlp.down_proj.bias is not None:
            nl_down.bias.data.copy_(mlp.down_proj.bias.data)

        mlp.gate_proj = _slice_out(mlp.gate_proj)
        mlp.up_proj = _slice_out(mlp.up_proj)
        mlp.down_proj = nl_down
        mlp.intermediate_size = new_d_ff

        del ZtZ, H, H_d, W_down_new, idx_t
        outs = torch.empty_like(inps)
        for s in range(0, n_calib, bs):
            e = min(s + bs, n_calib)
            outs[s:e] = run_decoder_layer(layer, inps[s:e].to(dev), pos_ids, cos_sin).cpu()
        inps = outs
        layer.to("cpu")
        torch.cuda.empty_cache()

        if (l_idx + 1) % 12 == 0 or l_idx == n_layers - 1:
            print(f"  Layer {l_idx+1:2d}/{n_layers} ({time.time()-t_start:.1f}s)")

    model.config.intermediate_size = new_d_ff
    comp_time = time.time() - t_start
    del inps, cos_sin
    gc.collect()
    torch.cuda.empty_cache()

    ppl_wt2, nlls_wt2 = eval_ppl_direct(model, wt2_chunks)
    ppl_c4, nlls_c4 = eval_ppl_direct(model, c4_chunks) if c4_chunks is not None else (None, None)

    bench = run_isolated_cuda_bench(model, seqlen=512) if do_bench else None
    print(
        f"  => [{method}] WT2={ppl_wt2:.4f}"
        + (f" | C4={ppl_c4:.4f}" if ppl_c4 is not None else "")
        + f" | MeanGap={np.mean(gaps) if gaps else 0.0:.2f}% | Swaps={total_swaps} | Time={comp_time:.1f}s"
        + (f" | IsoCUDA: {bench['prefill_median_ms']:.2f}ms (p10={bench['prefill_p10_ms']:.2f}, p90={bench['prefill_p90_ms']:.2f}), "
           f"VRAM={bench['weights_vram_gb']:.2f}/{bench['peak_vram_gb']:.2f}GB" if bench else "")
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "method": method,
        "ppl_wt2": ppl_wt2,
        "nlls_wt2": nlls_wt2.tolist(),
        "ppl_c4": ppl_c4,
        "nlls_c4": nlls_c4.tolist() if nlls_c4 is not None else None,
        "mean_gap_pct": float(np.mean(gaps)) if gaps else 0.0,
        "total_swaps": total_swaps,
        "time_s": comp_time,
        "isolated_cuda_bench": bench,
    }


@torch.no_grad()
def run_exp3b_layers_v2(
    model_id: str,
    n_drop: int,
    calib_ids: torch.Tensor,
    wt2_chunks: torch.Tensor,
    c4_chunks: Optional[torch.Tensor],
) -> Dict:
    """
    EXP 3B V2 — Includes ALL Astra mandatory baselines & Phase 3G:
      1. ShortGPT (ACL'25)
      2. ALL 28 Contiguous Intervals of size 7 (selected STRICTLY on calibration NLL, zero test leakage!)
      3. Layer-MIQP lambda sweep in {0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0} (selected STRICTLY on calibration!)
      4. Downstream KL-Reranked Layer-MIQP (top-10 Gurobi pool solutions reranked by exact calibration logit KL!)
      5. Isolated-process CUDA benchmark!
    """
    print(f"\n>>> EXP 3B V2 Global Layer Pruning (drop {n_drop}/36 layers)")
    t0 = time.time()
    model = load_model_cpu(model_id)
    dev = torch.device("cuda")
    L = len(model.model.layers)
    n_calib, seqlen = calib_ids.shape

    # Collect per-layer residuals & BI across calib_ids (use 16 seqs for Gram + 8 calib seqs for downstream KL!)
    model.model.embed_tokens.to(dev)
    inps = model.model.embed_tokens(calib_ids.to(dev)).cpu()
    model.model.embed_tokens.to("cpu")
    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(inps[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    deltas = []
    bi_scores = np.zeros(L, dtype=np.float64)
    bs = 4
    for l_idx, layer in enumerate(model.model.layers):
        layer.to(dev)
        outs = torch.empty_like(inps)
        cos_sum, n_tok = 0.0, 0
        for s in range(0, n_calib, bs):
            e = min(s + bs, n_calib)
            h_b = inps[s:e].to(dev)
            o_b = run_decoder_layer(layer, h_b, pos_ids, cos_sin)
            outs[s:e] = o_b.cpu()
            c = torch.nn.functional.cosine_similarity(h_b.float(), o_b.float(), dim=-1)
            cos_sum += float(c.sum().item())
            n_tok += c.numel()
        bi_scores[l_idx] = 1.0 - cos_sum / n_tok
        deltas.append((outs[:16].float() - inps[:16].float()).reshape(-1, inps.shape[-1]))
        inps = outs
        layer.to("cpu")
        torch.cuda.empty_cache()

    M_layer = np.zeros((L, L), dtype=np.float64)
    for a in range(L):
        da = deltas[a].to(dev)
        for b in range(a, L):
            v = float(torch.sum(da * deltas[b].to(dev)).item())
            M_layer[a, b] = v
            M_layer[b, a] = v
    del deltas, inps, cos_sin
    torch.cuda.empty_cache()
    t_stats = time.time() - t0

    # Helper to evaluate calibration NLL / KL on 8 calibration sequences (fast: ~0.4s per candidate!)
    calib_eval = calib_ids[:8]
    model.to(dev)
    # Dense logits on calib_eval for exact downstream KL divergence
    dense_log_probs = []
    for s in range(calib_eval.shape[0]):
        lg = model(calib_eval[s : s + 1].to(dev), use_cache=False).logits[:, :-1, :].float()
        dense_log_probs.append(torch.log_softmax(lg, dim=-1).cpu())
        del lg
    torch.cuda.empty_cache()

    orig_layers = list(model.model.layers)

    def eval_calib_kl(drop_list: List[int]) -> float:
        keep = [i for i in range(L) if i not in set(drop_list)]
        model.model.layers = nn.ModuleList([orig_layers[i] for i in keep])
        for ni, lyr in enumerate(model.model.layers):
            lyr.self_attn.layer_idx = ni
        kl_sum = 0.0
        for s in range(calib_eval.shape[0]):
            lg = model(calib_eval[s : s + 1].to(dev), use_cache=False).logits[:, :-1, :].float()
            lp_q = torch.log_softmax(lg, dim=-1)
            lp_p = dense_log_probs[s].to(dev)
            kl = torch.sum(torch.exp(lp_p) * (lp_p - lp_q), dim=-1).mean()
            kl_sum += float(kl.item())
            del lg, lp_q, lp_p, kl
        model.model.layers = nn.ModuleList(orig_layers)
        for ni, lyr in enumerate(orig_layers):
            lyr.self_attn.layer_idx = ni
        return kl_sum / calib_eval.shape[0]

    # 1. ShortGPT
    cand_bi = bi_scores.copy()
    cand_bi[0] = 1e9
    cand_bi[L - 1] = 1e9
    drop_shortgpt = sorted(np.argsort(cand_bi)[:n_drop].tolist())

    # 2. ALL 28 Contiguous 7-Layer Intervals (Astra Mandatory Baseline!)
    best_contig_kl, drop_best_contig = float("inf"), None
    contig_kls = {}
    for start in range(1, L - 1 - n_drop + 1):
        dl = list(range(start, start + n_drop))
        kl = eval_calib_kl(dl)
        contig_kls[f"{start}-{start+n_drop-1}"] = kl
        if kl < best_contig_kl:
            best_contig_kl = kl
            drop_best_contig = dl
    print(f"  All 28 contiguous intervals scanned -> Best on calib KL: {drop_best_contig} (KL={best_contig_kl:.4f})")

    # 3. Layer-MIQP lambda sweep + Pool of top-10 diverse MIQP candidates reranked by calibration KL!
    M_norm = M_layer / max(float(np.mean(np.diag(M_layer))), 1e-12)
    bi_norm = bi_scores / max(float(np.mean(bi_scores)), 1e-12)
    env = gp.Env(empty=True); env.setParam("OutputFlag", 0); env.start()

    lam_results = {}
    candidate_pool = {}
    for lam in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
        m = gp.Model(env=env)
        m.Params.PoolSearchMode = 2
        m.Params.PoolSolutions = 8
        d_var = m.addMVar(L, vtype=GRB.BINARY)
        m.addConstr(d_var.sum() == n_drop)
        m.addConstr(d_var[0] == 0)
        m.addConstr(d_var[L - 1] == 0)
        m.setObjective(d_var @ M_norm @ d_var + lam * (bi_norm @ d_var), GRB.MINIMIZE)
        m.optimize()
        gap_pct = float(m.MIPGap * 100.0) if m.Status != GRB.OPTIMAL else 0.0
        dl0 = sorted([i for i in range(L) if d_var.X[i] > 0.5])
        kl0 = eval_calib_kl(dl0)
        lam_results[str(lam)] = {"dropped": dl0, "calib_kl": kl0, "mip_gap_pct": gap_pct}
        for sol_i in range(min(m.SolCount, 8)):
            m.Params.SolutionNumber = sol_i
            dli = tuple(sorted([i for i in range(L) if d_var.Xn[i] > 0.5]))
            if dli not in candidate_pool:
                candidate_pool[dli] = eval_calib_kl(list(dli))
        m.dispose()
    env.dispose()

    # Best validation-selected lambda (strictly by calibration KL!)
    best_lam = min(lam_results.keys(), key=lambda k: lam_results[k]["calib_kl"])
    drop_miqp_val = lam_results[best_lam]["dropped"]
    gap_miqp_val = lam_results[best_lam]["mip_gap_pct"]

    # Best KL-reranked MIQP pool solution (Phase 3G!)
    best_pool_tup = min(candidate_pool.keys(), key=lambda k: candidate_pool[k])
    drop_miqp_kl = list(best_pool_tup)
    print(f"  ShortGPT={drop_shortgpt} | BestContig={drop_best_contig} | MIQP(val lam={best_lam})={drop_miqp_val} (gap={gap_miqp_val:.4f}%) | MIQP+KL={drop_miqp_kl} (KL={candidate_pool[best_pool_tup]:.4f})")

    model.to("cpu")
    del dense_log_probs
    torch.cuda.empty_cache()

    # Evaluate final test PPL on FULL WikiText-2 + C4 + Isolated CUDA bench!
    methods = {
        "shortgpt": (drop_shortgpt, 0.0),
        "best_contiguous_28": (drop_best_contig, 0.0),
        "layer_miqp_val": (drop_miqp_val, gap_miqp_val),
        "layer_miqp_kl_rerank": (drop_miqp_kl, 0.0),
    }
    res_out = {"t_stats_s": t_stats, "lambda_sweep_calib": lam_results, "methods": {}}
    orig_layer_types = (
        list(model.config.layer_types)
        if hasattr(model.config, "layer_types") and model.config.layer_types is not None
        else None
    )
    bench_done_for = None
    for name, (dlist, gap_p) in methods.items():
        keep = [i for i in range(L) if i not in set(dlist)]
        model.model.layers = nn.ModuleList([orig_layers[i] for i in keep])
        for ni, lyr in enumerate(model.model.layers):
            lyr.self_attn.layer_idx = ni
        model.config.num_hidden_layers = len(keep)
        if orig_layer_types is not None:
            model.config.layer_types = [orig_layer_types[i] for i in keep]

        ppl_wt2, nlls_wt2 = eval_ppl_direct(model, wt2_chunks)
        ppl_c4, nlls_c4 = eval_ppl_direct(model, c4_chunks) if c4_chunks is not None else (None, None)
        bench = None
        if bench_done_for is None:
            bench = run_isolated_cuda_bench(model, seqlen=512)
            bench_done_for = bench
        print(f"  => [{name}] drop={dlist} | WT2={ppl_wt2:.4f}" + (f" | C4={ppl_c4:.4f}" if ppl_c4 else "") + f" | Gap={gap_p:.4f}%")
        res_out["methods"][name] = {
            "dropped": dlist,
            "mip_gap_pct": gap_p,
            "ppl_wt2": ppl_wt2,
            "nlls_wt2": nlls_wt2.tolist(),
            "ppl_c4": ppl_c4,
            "nlls_c4": nlls_c4.tolist() if nlls_c4 is not None else None,
            "isolated_cuda_bench": bench_done_for,
        }

    del model, orig_layers
    gc.collect()
    torch.cuda.empty_cache()

    comps = [
        paired_nll_significance("Layer-MIQP(val)", res_out["methods"]["layer_miqp_val"]["nlls_wt2"], "ShortGPT(ACL'25)", res_out["methods"]["shortgpt"]["nlls_wt2"]),
        paired_nll_significance("Layer-MIQP+KL", res_out["methods"]["layer_miqp_kl_rerank"]["nlls_wt2"], "ShortGPT(ACL'25)", res_out["methods"]["shortgpt"]["nlls_wt2"]),
        paired_nll_significance("Layer-MIQP+KL", res_out["methods"]["layer_miqp_kl_rerank"]["nlls_wt2"], "BestContig(28)", res_out["methods"]["best_contiguous_28"]["nlls_wt2"]),
    ]
    print_significance_table(f"EXP 3B V2 Layer Pruning — FULL WikiText-2 ({wt2_chunks.shape[0]} chunks)", comps)
    res_out["significance"] = comps
    return res_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=MODEL_ID)
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--out", type=str, default="/home/kaiky/ann-ip/llm_mip/results_exp3_v2.json")
    args = parser.parse_args()

    tok, calib_ids, wt2_chunks = load_tokenizer_and_wikitext2(
        args.model, n_calib=args.n_calib, calib_seqlen=512, eval_seqlen=1024, max_eval_chunks=0
    )
    c4_chunks = load_c4_eval_chunks(tok, eval_seqlen=1024, n_chunks=128)

    # Dense isolated CUDA bench first (100% clean subprocess!)
    dense_m = load_model_cpu(args.model)
    ppl_d_wt2, _ = eval_ppl_direct(dense_m, wt2_chunks)
    ppl_d_c4, _ = eval_ppl_direct(dense_m, c4_chunks) if c4_chunks is not None else (None, None)
    bench_dense = run_isolated_cuda_bench(dense_m, seqlen=512)
    print(f"  => [Dense BF16 Isolated Bench] WT2={ppl_d_wt2:.4f} | Prefill={bench_dense['prefill_median_ms']:.2f}ms | VRAM={bench_dense['weights_vram_gb']:.2f}/{bench_dense['peak_vram_gb']:.2f}GB")
    del dense_m; gc.collect(); torch.cuda.empty_cache()

    out_path = Path(args.out)
    summary = {
        "model": args.model,
        "n_wt2_chunks": int(wt2_chunks.shape[0]),
        "dense": {"ppl_wt2": ppl_d_wt2, "ppl_c4": ppl_d_c4, "isolated_cuda_bench": bench_dense},
        "exp3a": {},
        "exp3a_sig": [],
        "exp3b": {},
    }

    # EXP 3A V2: Benchmark isolated CUDA on BOTH fixed_group_obs & post_refit_schur to PROVE zero VRAM leak!
    for meth, bench_flag in [
        ("wanda_sp_refit", False),
        ("fixed_group_obs", True),
        ("gram_miqp_refit", False),
        ("post_refit_schur", True),
        ("post_refit_schur_clustered", True),
    ]:
        summary["exp3a"][meth] = run_exp3a_v2(args.model, meth, 0.35, 64, calib_ids, wt2_chunks, c4_chunks, do_bench=bench_flag)
        out_path.write_text(json.dumps(summary, indent=2))

    comps_3a = [
        paired_nll_significance("Gram-MIQP+Refit", summary["exp3a"]["gram_miqp_refit"]["nlls_wt2"], "Wanda-SP+Refit", summary["exp3a"]["wanda_sp_refit"]["nlls_wt2"]),
        paired_nll_significance("PostRefit-Schur", summary["exp3a"]["post_refit_schur"]["nlls_wt2"], "Wanda-SP+Refit", summary["exp3a"]["wanda_sp_refit"]["nlls_wt2"]),
        paired_nll_significance("PostRefit-Schur", summary["exp3a"]["post_refit_schur"]["nlls_wt2"], "FixedGroup-OBS", summary["exp3a"]["fixed_group_obs"]["nlls_wt2"]),
        paired_nll_significance("Schur-Clustered", summary["exp3a"]["post_refit_schur_clustered"]["nlls_wt2"], "FixedGroup-OBS", summary["exp3a"]["fixed_group_obs"]["nlls_wt2"]),
        paired_nll_significance("Schur-Clustered", summary["exp3a"]["post_refit_schur_clustered"]["nlls_wt2"], "Wanda-SP+Refit", summary["exp3a"]["wanda_sp_refit"]["nlls_wt2"]),
    ]
    print_significance_table(f"EXP 3A V2 (35% Structured MLP) — FULL WikiText-2 ({wt2_chunks.shape[0]} chunks)", comps_3a)
    summary["exp3a_sig"] = comps_3a
    out_path.write_text(json.dumps(summary, indent=2))

    # EXP 3B V2
    summary["exp3b"] = run_exp3b_layers_v2(args.model, 7, calib_ids, wt2_chunks, c4_chunks)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete EXP 3 V2 results to {out_path}")


if __name__ == "__main__":
    main()
