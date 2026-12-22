"""
Experiment 2: 2:4 Hardware Sparsity & 70% Extreme Sparsity on Qwen2.5-3B (3.09B params)
Compares:
  - Magnitude Pruning (2:4 and 70%)
  - Wanda (Sun et al., ICLR 2024 — |W| * ||X||_2)
  - SparseGPT (Frantar & Alistarh, ICML 2023 — OBS Cholesky pruning + weight update)
  - ann-ip Selective Block-MIQP (Exact joint mask + continuous weight MIQP using full off-diagonal H_BB)
Evaluates WikiText-2 Test Perplexity + Paired Wilcoxon Signed-Rank Test across all test chunks.
"""

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import torch

from common import (
    MODEL_ID,
    eval_wikitext2_streaming,
    get_linear_sublayers,
    load_model_cpu,
    load_tokenizer_and_wikitext2,
    paired_nll_significance,
    print_significance_table,
    run_decoder_layer,
)


_WORKER_ENV = None


def _init_worker():
    global _WORKER_ENV
    _WORKER_ENV = gp.Env(empty=True)
    _WORKER_ENV.setParam("OutputFlag", 0)
    _WORKER_ENV.setParam("Threads", 1)
    _WORKER_ENV.start()


def _solve_sparse_block_miqp_batch(tasks):
    """
    Solve exact joint mask + continuous weight MIQP for a block B of size g:
      min_{w_B, gamma_B} (w_B - w0_B)^T H_BB (w_B - w0_B) + 2 h_rest^T (w_B - w0_B)
      s.t.  -M_i * gamma_i <= w_i <= M_i * gamma_i
            2:4 mode: sum_{i=4m}^{4m+3} gamma_i <= 2  for each 4-group m
            70% mode: sum_{i=0}^{g-1}   gamma_i <= k_keep
    Warm-started at SparseGPT's exact (w_init, mask_init) -> strictly <= SparseGPT error!
    """
    global _WORKER_ENV
    if _WORKER_ENV is None:
        _init_worker()

    results = []
    for task in tasks:
        row_idx, g0, g1, H_BB, h_rest, w0_B, w_init, mask_init, mode_str, k_keep, tlim = task
        g = len(w0_B)

        d_init = w_init - w0_B
        obj_init = float(d_init @ (H_BB @ d_init) + 2.0 * (h_rest @ d_init))
        best_w = w_init.copy()
        best_mask = mask_init.copy()
        best_obj = obj_init
        solved_opt = 0

        try:
            m = gp.Model(env=_WORKER_ENV)
            m.Params.TimeLimit = tlim
            m.Params.MIPGap = 1e-3
            m.Params.MIPFocus = 1

            scale_m = max(float(np.max(np.abs(w0_B))), float(np.max(np.abs(w_init))), 0.05)
            M_vec = np.maximum(3.0 * np.maximum(np.abs(w0_B), np.abs(w_init)), 2.0 * scale_m)

            w = m.addMVar(g, lb=-M_vec, ub=M_vec, vtype=GRB.CONTINUOUS)
            gam = m.addMVar(g, vtype=GRB.BINARY)
            w.Start = w_init
            gam.Start = mask_init.astype(np.float64)

            # Big-M linking constraints: -M_i * gam_i <= w_i <= M_i * gam_i
            for i in range(g):
                m.addConstr(w[i] <= M_vec[i] * gam[i])
                m.addConstr(w[i] >= -M_vec[i] * gam[i])

            if mode_str == "2:4":
                for b4 in range(0, g, 4):
                    if b4 + 4 <= g:
                        m.addConstr(gam[b4 : b4 + 4].sum() <= 2)
            else:
                m.addConstr(gam.sum() <= k_keep)

            # Objective: w^T H_BB w + 2 (h_rest - H_BB w0_B)^T w
            lin_vec = 2.0 * (h_rest - H_BB @ w0_B)
            m.setObjective(w @ H_BB @ w + lin_vec @ w, GRB.MINIMIZE)
            m.optimize()

            if m.SolCount > 0:
                if m.Status == GRB.OPTIMAL:
                    solved_opt = 1
                gam_sol = (gam.X > 0.5).astype(np.float64)
                # Exact closed-form continuous solve on the MIQP-selected support!
                active = np.where(gam_sol > 0.5)[0]
                w_cand = np.zeros(g, dtype=np.float64)
                if len(active) > 0:
                    H_aa = H_BB[np.ix_(active, active)]
                    rhs_a = (H_BB @ w0_B - h_rest)[active]
                    try:
                        w_cand[active] = np.linalg.solve(H_aa, rhs_a)
                    except np.linalg.LinAlgError:
                        w_cand = w.X * gam_sol

                d_cand = w_cand - w0_B
                obj_cand = float(d_cand @ (H_BB @ d_cand) + 2.0 * (h_rest @ d_cand))
                if obj_cand < best_obj:
                    best_obj = obj_cand
                    best_w = w_cand
                    best_mask = gam_sol
        except Exception:
            pass

        results.append((row_idx, g0, g1, best_w.astype(np.float32), best_mask.astype(np.float32), obj_init - best_obj, solved_opt))
    return results


# ======================== SOTA SPARSITY BASELINES (GPU) ========================

@torch.no_grad()
def magnitude_prune_matrix(W_orig: torch.Tensor, mode_str: str, sparsity: float) -> torch.Tensor:
    W = W_orig.float().clone()
    d_out, d_in = W.shape
    if mode_str == "2:4":
        W4 = W.view(d_out, d_in // 4, 4)
        idx = torch.topk(W4.abs(), k=2, dim=2, largest=False).indices
        W4.scatter_(2, idx, 0.0)
        return W4.view(d_out, d_in)
    else:
        k_drop = int(d_in * sparsity)
        idx = torch.topk(W.abs(), k=k_drop, dim=1, largest=False).indices
        W.scatter_(1, idx, 0.0)
        return W


@torch.no_grad()
def wanda_prune_matrix(W_orig: torch.Tensor, H_diag: torch.Tensor, mode_str: str, sparsity: float) -> torch.Tensor:
    """Wanda (Sun et al., ICLR 2024): metric = |W_ij| * ||X_j||_2."""
    W = W_orig.float().clone()
    d_out, d_in = W.shape
    metric = W.abs() * torch.sqrt(H_diag.clamp(min=1e-12)).unsqueeze(0)
    if mode_str == "2:4":
        m4 = metric.view(d_out, d_in // 4, 4)
        W4 = W.view(d_out, d_in // 4, 4)
        idx = torch.topk(m4, k=2, dim=2, largest=False).indices
        W4.scatter_(2, idx, 0.0)
        return W4.view(d_out, d_in)
    else:
        k_drop = int(d_in * sparsity)
        idx = torch.topk(metric, k=k_drop, dim=1, largest=False).indices
        W.scatter_(1, idx, 0.0)
        return W


@torch.no_grad()
def sparsegpt_prune_matrix(
    W_orig: torch.Tensor,
    H_in: torch.Tensor,
    mode_str: str,
    sparsity: float,
    blocksize: int = 128,
    percdamp: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact SparseGPT (Frantar & Alistarh, ICML 2023) on GPU.
    Returns (W_pruned, Mask [0/1]).
    """
    dev = W_orig.device
    W = W_orig.float().clone()
    d_out, d_in = W.shape
    H = H_in.float().clone()

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(d_in, device=dev)
    H[diag_idx, diag_idx] += damp

    for mult in (1.0, 10.0, 100.0):
        try:
            H_chol = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(H_chol)
            H_inv = torch.linalg.cholesky(H_inv, upper=True)
            break
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * mult * 5.0

    Mask = torch.ones_like(W)

    for i1 in range(0, d_in, blocksize):
        i2 = min(i1 + blocksize, d_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = H_inv[i1:i2, i1:i2]

        # OBS importance score: W^2 / [H^{-1}]_{jj}^2
        tmp = (W1 ** 2) / (torch.diag(Hinv1).unsqueeze(0) ** 2).clamp(min=1e-12)
        mask1 = torch.ones_like(W1)
        if mode_str == "2:4":
            for j in range(0, count, 4):
                if j + 4 <= count:
                    drop_idx = torch.topk(tmp[:, j : j + 4], k=2, dim=1, largest=False).indices
                    mask1[:, j : j + 4].scatter_(1, drop_idx, 0.0)
        else:
            k_drop = int(round(count * sparsity))
            if k_drop > 0:
                drop_idx = torch.topk(tmp, k=k_drop, dim=1, largest=False).indices
                mask1.scatter_(1, drop_idx, 0.0)

        for j in range(count):
            w_col = W1[:, j]
            d_jj = Hinv1[j, j]
            q_col = w_col * mask1[:, j]
            err = (w_col - q_col) / d_jj
            W1[:, j] = q_col
            Err1[:, j] = err
            if j + 1 < count:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        W[:, i1:i2] = W1
        Mask[:, i1:i2] = mask1
        if i2 < d_in:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    return W, Mask


@torch.no_grad()
def batched_masked_pcg_refit(
    W_orig: torch.Tensor,
    W_init: torch.Tensor,
    Mask: torch.Tensor,
    H_in: torch.Tensor,
    n_iters: int = 25,
    percdamp: float = 0.01,
) -> torch.Tensor:
    """
    Exact Global Active-Support Refit across ALL rows simultaneously on GPU!
    Solves min_{W * (1-M) = 0} 0.5 * tr((W - W0) H (W - W0)^T) via Jacobi-preconditioned
    Batched Masked Conjugate Gradient. Fixes SparseGPT's unidirectional (left-to-right only)
    compensation suboptimality in ~15ms per layer while strictly preserving Mask (2:4 or 70%).
    """
    dev = W_orig.device
    W0 = W_orig.float()
    M = Mask.float()
    W = (W_init.float() * M).clone()

    d_in = W.shape[1]
    H = H_in.float().clone()
    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(d_in, device=dev)
    H[diag_idx, diag_idx] += damp

    # Precompute initial exact per-row Hessian loss for strict monotonic safeguard
    D0 = W - W0
    loss_init = (D0 * (D0 @ H)).sum(dim=1)

    # Normal equations on active support M: M * ((W - W0) @ H) = 0
    # Residual R = M * ((W0 - W) @ H)
    inv_diag = 1.0 / torch.diag(H).clamp(min=1e-12)  # [d_in]

    R = M * ((W0 - W) @ H)
    Z = R * inv_diag.unsqueeze(0)
    P = Z.clone()
    rz_old = (R * Z).sum(dim=1, keepdim=True)  # [d_out, 1]

    for _ in range(n_iters):
        AP = M * (P @ H)
        pAp = (P * AP).sum(dim=1, keepdim=True)
        valid = pAp > 1e-18
        alpha = torch.where(valid, rz_old / pAp.clamp(min=1e-18), torch.zeros_like(rz_old))
        W = W + alpha * P
        R = R - alpha * AP
        Z = R * inv_diag.unsqueeze(0)
        rz_new = (R * Z).sum(dim=1, keepdim=True)
        beta = torch.where(rz_old > 1e-18, rz_new / rz_old.clamp(min=1e-18), torch.zeros_like(rz_old))
        P = Z + beta * P
        rz_old = rz_new

    W = W * M
    # Strict per-row monotonic safeguard (never worse than W_init on any row)
    D1 = W - W0
    loss_new = (D1 * (D1 @ H)).sum(dim=1)
    worse = loss_new > loss_init
    if worse.any():
        W[worse] = (W_init.float() * M)[worse]
    return W


@torch.no_grad()
def selective_sparse_block_miqp(
    W_orig: torch.Tensor,
    W_sgpt: torch.Tensor,
    Mask_sgpt: torch.Tensor,
    H_in: torch.Tensor,
    mode_str: str,
    sparsity: float,
    block_g: int,
    top_blocks: int,
    tlim: float,
    executor: ProcessPoolExecutor,
    n_workers: int,
) -> Tuple[torch.Tensor, float, float, int]:
    """
    ann-ip Selective Block-MIQP + Global Active-Support Refit over SparseGPT:
      1. Global Masked PCG Refit (fixes SparseGPT's unidirectional left-to-right compensation!).
      2. Identify top `top_blocks` highest-error (row, block) windows on the true post-refit residual.
      3. Solve EXACT joint MIQP over binary mask + continuous weights using full off-diagonal H_BB.
      4. Final Global Masked PCG Refit (globally re-compensates ALL active weights left & right for the new MIQP mask!).
    """
    dev = W_orig.device
    d_out, d_in = W_orig.shape
    H = H_in.float().clone()
    damp = 0.01 * torch.mean(torch.diag(H))
    diag_idx = torch.arange(d_in, device=dev)
    H[diag_idx, diag_idx] += damp

    W0 = W_orig.float()
    M = Mask_sgpt.float().clone()

    # Exact SparseGPT baseline error BEFORE our method
    D_before = W_sgpt.float() - W0
    err_before = float(torch.sum(D_before * (D_before @ H)).item())

    # Step 1: Global bidirectional active-support refit via Batched Masked PCG
    W = batched_masked_pcg_refit(W0, W_sgpt, M, H_in, n_iters=25)

    total_opt = 0
    if top_blocks > 0 and executor is not None:
        # Step 2: Rank (row, block) windows on the TRUE post-refit residual!
        D_cur = W - W0
        n_blocks = d_in // block_g
        block_scores = torch.zeros((d_out, n_blocks), device=dev)
        for b_id in range(n_blocks):
            g0 = b_id * block_g
            g1 = g0 + block_g
            db = D_cur[:, g0:g1]
            block_scores[:, b_id] = (db * (db @ H[g0:g1, g0:g1])).sum(dim=1)

        k_sel = min(top_blocks, d_out * n_blocks)
        flat_idx = torch.topk(block_scores.view(-1), k=k_sel).indices.cpu().numpy()
        sel_rows = flat_idx // n_blocks
        sel_blks = flat_idx % n_blocks

        seen = set()
        selected = []
        for r_i, b_i in zip(sel_rows, sel_blks):
            r_i, b_i = int(r_i), int(b_i)
            if r_i not in seen:
                seen.add(r_i)
                selected.append((r_i, b_i))

        uniq_rows = torch.tensor([p[0] for p in selected], dtype=torch.long, device=dev)
        DH_sel = (D_cur[uniq_rows] @ H).cpu().numpy().astype(np.float64)
        H_cpu = H.cpu().numpy().astype(np.float64)
        W0_sel = W0[uniq_rows].cpu().numpy().astype(np.float64)
        W_sel = W[uniq_rows].cpu().numpy().astype(np.float64)
        M_sel = M[uniq_rows].cpu().numpy().astype(np.float64)

        tasks = []
        for idx_local, (r_i, b_i) in enumerate(selected):
            g0 = b_i * block_g
            g1 = g0 + block_g
            H_BB = H_cpu[g0:g1, g0:g1]
            d_B = W_sel[idx_local, g0:g1] - W0_sel[idx_local, g0:g1]
            h_rest = DH_sel[idx_local, g0:g1] - H_BB @ d_B
            k_keep = int(round(M_sel[idx_local, g0:g1].sum()))
            tasks.append((
                r_i, g0, g1, H_BB, h_rest,
                W0_sel[idx_local, g0:g1],
                W_sel[idx_local, g0:g1],
                M_sel[idx_local, g0:g1],
                mode_str, k_keep, tlim,
            ))

        chunk_sz = max(1, (len(tasks) + n_workers - 1) // n_workers)
        chunks = [tasks[i : i + chunk_sz] for i in range(0, len(tasks), chunk_sz)]
        for res_chunk in executor.map(_solve_sparse_block_miqp_batch, chunks):
            for r_i, g0, g1, best_w, best_m, _gain, opt in res_chunk:
                W[r_i, g0:g1] = torch.from_numpy(best_w).to(dev)
                M[r_i, g0:g1] = torch.from_numpy(best_m).to(dev)
                total_opt += opt

        # Step 4: Final Global Masked PCG Refit to propagate MIQP mask gains across ALL active weights!
        W = batched_masked_pcg_refit(W0, W, M, H_in, n_iters=20)

    D_after = W - W0
    err_after = float(torch.sum(D_after * (D_after @ H)).item())
    return W, err_before, err_after, total_opt


@torch.no_grad()
def run_sparse_experiment(
    method: str,
    mode_str: str,
    sparsity: float,
    calib_ids: torch.Tensor,
    test_chunks: torch.Tensor,
    block_g: int = 16,
    top_blocks: int = 400,
    tlim: float = 0.025,
    n_workers: int = 16,
):
    print(f"\n>>> Running EXP 2 [{method}] | pattern={mode_str} (sparsity={sparsity:.0%}) | block_g={block_g} | top_blocks={top_blocks}")
    t_start = time.time()
    model = load_model_cpu(MODEL_ID)
    dev = torch.device("cuda")
    n_calib, seqlen = calib_ids.shape

    model.model.embed_tokens.to(dev)
    inps = model.model.embed_tokens(calib_ids.to(dev)).cpu()
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(inps[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) if method == "annip_miqp" else None

    total_err_before = 0.0
    total_err_after = 0.0
    total_opt = 0
    total_zeros = 0
    total_elems = 0

    try:
        for l_idx, layer in enumerate(model.model.layers):
            layer.to(dev)
            sublayers = get_linear_sublayers(layer)

            hessians = {nm: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=dev)
                        for nm, mod in sublayers.items()}
            counts = {nm: 0 for nm in sublayers}
            hooks = []

            def make_hook(nm):
                def _hook(_mod, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    hessians[nm].addmm_(x.t(), x, beta=1.0, alpha=2.0)
                    counts[nm] += x.shape[0]
                return _hook

            for nm, mod in sublayers.items():
                hooks.append(mod.register_forward_hook(make_hook(nm)))

            bs = 4
            for s in range(0, n_calib, bs):
                e = min(s + bs, n_calib)
                h_b = inps[s:e].to(dev)
                pos_b = pos_ids.expand(e - s, -1)
                cos_b = (cos_sin[0].expand(e - s, -1, -1), cos_sin[1].expand(e - s, -1, -1))
                _ = layer(h_b, position_ids=pos_b, position_embeddings=cos_b)

            for hk in hooks:
                hk.remove()

            for nm, mod in sublayers.items():
                H = hessians[nm] / max(1, counts[nm])
                W0 = mod.weight.data

                if method == "magnitude":
                    Wp = magnitude_prune_matrix(W0, mode_str, sparsity)
                elif method == "wanda":
                    Wp = wanda_prune_matrix(W0, torch.diag(H), mode_str, sparsity)
                elif method == "sparsegpt":
                    Wp, _ = sparsegpt_prune_matrix(W0, H, mode_str, sparsity)
                elif method == "annip_refit_only":
                    W_s, M_s = sparsegpt_prune_matrix(W0, H, mode_str, sparsity)
                    Wp, eb, ea, _ = selective_sparse_block_miqp(
                        W0, W_s, M_s, H, mode_str, sparsity, block_g, 0, tlim, None, n_workers
                    )
                    total_err_before += eb
                    total_err_after += ea
                elif method == "annip_miqp":
                    W_s, M_s = sparsegpt_prune_matrix(W0, H, mode_str, sparsity)
                    tb = top_blocks if ("down_proj" in nm or "o_proj" in nm or "v_proj" in nm) else (top_blocks // 2)
                    Wp, eb, ea, opt_c = selective_sparse_block_miqp(
                        W0, W_s, M_s, H, mode_str, sparsity, block_g, tb, tlim, executor, n_workers
                    )
                    total_err_before += eb
                    total_err_after += ea
                    total_opt += opt_c
                else:
                    raise ValueError(method)

                mod.weight.data.copy_(Wp.to(W0.dtype))
                total_zeros += int((Wp == 0).sum().item())
                total_elems += Wp.numel()
                del H, Wp
            del hessians
            torch.cuda.empty_cache()

            outs = torch.empty_like(inps)
            for s in range(0, n_calib, bs):
                e = min(s + bs, n_calib)
                outs[s:e] = run_decoder_layer(layer, inps[s:e].to(dev), pos_ids, cos_sin).cpu()
            inps = outs
            layer.to("cpu")
            torch.cuda.empty_cache()

            if (l_idx + 1) % 9 == 0 or l_idx == len(model.model.layers) - 1:
                print(f"  Layer {l_idx+1:2d}/{len(model.model.layers)} done ({time.time()-t_start:.1f}s)")
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    comp_time = time.time() - t_start
    del inps, cos_sin
    gc.collect()
    torch.cuda.empty_cache()
    ppl, chunk_nlls = eval_wikitext2_streaming(model, test_chunks)
    actual_sp = 100.0 * total_zeros / max(1, total_elems)
    red_pct = 100.0 * (1.0 - total_err_after / total_err_before) if total_err_before > 0 else 0.0
    print(f"  => [{method} {mode_str}] WikiText-2 PPL = {ppl:.4f} | ActualSparsity = {actual_sp:.2f}% | Time = {comp_time:.1f}s | HessRed = {red_pct:.2f}% | Opt={total_opt}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ppl, chunk_nlls, comp_time, actual_sp, red_pct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--eval-chunks", type=int, default=128)
    parser.add_argument("--top-blocks", type=int, default=400)
    parser.add_argument("--tlim", type=float, default=0.025)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    _, calib_ids, test_chunks = load_tokenizer_and_wikitext2(
        MODEL_ID, n_calib=args.n_calib, calib_seqlen=512, eval_seqlen=1024, max_eval_chunks=args.eval_chunks
    )

    all_summary = {}
    for mode_str, sp, blk_g in [("2:4", 0.50, 16), ("unstructured70", 0.70, 20)]:
        results = {}
        for meth in ["wanda", "sparsegpt", "annip_refit_only", "annip_miqp"]:
            ppl, nlls, t_s, act_sp, red = run_sparse_experiment(
                meth, mode_str, sp, calib_ids, test_chunks,
                block_g=blk_g, top_blocks=args.top_blocks, tlim=args.tlim, n_workers=args.workers
            )
            results[meth] = (ppl, nlls, t_s, act_sp, red)

        comps = [
            paired_nll_significance(f"ann-ip MIQP+Refit ({mode_str})", results["annip_miqp"][1], f"Wanda ({mode_str})", results["wanda"][1]),
            paired_nll_significance(f"ann-ip MIQP+Refit ({mode_str})", results["annip_miqp"][1], f"SparseGPT ({mode_str})", results["sparsegpt"][1]),
            paired_nll_significance(f"ann-ip MIQP+Refit ({mode_str})", results["annip_miqp"][1], f"Abl:RefitOnly ({mode_str})", results["annip_refit_only"][1]),
        ]
        print_significance_table(f"EXP 2 — Qwen2.5-3B Sparsity [{mode_str}] + Global Refit (WikiText-2, {len(results['wanda'][1])} chunks)", comps)
        all_summary[mode_str] = {k: {"ppl": v[0], "time": v[2], "sparsity": v[3], "hess_red": v[4]} for k, v in results.items()}
        all_summary[f"{mode_str}_sig"] = comps

    with open("/home/kaiky/ann-ip/llm_mip/results_exp2_sparse.json", "w") as f:
        json.dump(all_summary, f, indent=2)


if __name__ == "__main__":
    main()
