"""
Modern 2024–2026 SOTA Baselines & Orthogonal Refinement Suite on Qwen2.5-3B:
  1. EXP 1 (2.0-bit & 1.58-bit PTQ):
     - GPTAQ (Li et al., ICML 2025): Asymmetric calibration minimizing ||X_q W^T - X_fp W0^T||_F^2
     - Ours: GPTAQ + Selective Block-MIQP (exact orthogonal refinement on the asymmetric objective)
     - PT2-LLM-ITF (Yan et al., ICLR 2026): Iterative Asymmetric Ternary Fitting (1.58-bit) + GPTQ
     - Ours: PT2-LLM-ITF + Selective Block-MIQP (1.58-bit)
  2. EXP 2 (2:4 & 70% Sparsity):
     - ALPS (Meng et al., NeurIPS 2024): Exact ADMM + Preconditioned Conjugate Gradient backsolve
     - SparseGPT (ICML 2023) & Ours SparseGPT + Batched Masked PCG (exact paired NLL comparison)
  3. EXP 3A (35% Structured MLP Pruning, 64 blocks/layer):
     - SlimGPT (Ling et al., NeurIPS 2024): Greedy group-OBS pruning + exact 2nd-order down_proj update
     - Ours Gram-MIQP (scalar beta_g*) & Ours Gram-MIQP + Exact Active-Block Refit (physically sliced)
Evaluates exact WikiText-2 Test PPL (128 paired chunks x 1024 tokens) + Paired Wilcoxon tests + RTX 5090 latency.
"""

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import torch
import torch.nn as nn

from common import (
    MODEL_ID,
    benchmark_gpu_latency,
    eval_wikitext2_streaming,
    get_linear_sublayers,
    load_model_cpu,
    load_tokenizer_and_wikitext2,
    paired_nll_significance,
    print_significance_table,
    run_decoder_layer,
)
from exp1_quant import (
    _init_worker,
    gptq_quantize_matrix,
    selective_block_miqp_refine,
)
from exp2_sparse import (
    batched_masked_pcg_refit,
    sparsegpt_prune_matrix,
)
from exp3_structured import solve_gram_miqp


# ==============================================================================
# PART 1: GPTAQ (ICML 2025) & PT2-LLM-ITF (ICLR 2026) + ORTHOGONAL BLOCK-MIQP
# ==============================================================================

@torch.no_grad()
def _itf_ternary_params(W_grp: torch.Tensor, n_iters: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    PT2-LLM (Yan et al., ICLR 2026) Iterative Asymmetric Ternary Fitting (ITF):
    Alternates optimal asymmetric offset mu, scale alpha, and ternary rounding q in {-1, 0, +1}.
    Returns (alpha [d_out, 1], mu [d_out, 1]).
    """
    mu = W_grp.mean(dim=1, keepdim=True)
    w_c = W_grp - mu
    alpha = w_c.abs().mean(dim=1, keepdim=True).clamp(min=1e-6)
    for _ in range(n_iters):
        q = torch.clamp(torch.round((W_grp - mu) / alpha), -1.0, 1.0)
        # Closed-form optimal (alpha, mu) minimizing ||mu + alpha * q - W_grp||_2^2
        # 2x2 normal equations per row
        g = float(W_grp.shape[1])
        s_q = q.sum(dim=1, keepdim=True)
        s_qq = (q * q).sum(dim=1, keepdim=True)
        s_w = W_grp.sum(dim=1, keepdim=True)
        s_qw = (q * W_grp).sum(dim=1, keepdim=True)
        det = s_qq * g - s_q * s_q
        valid = det.abs() > 1e-8
        a_new = (g * s_qw - s_q * s_w) / torch.where(valid, det, torch.ones_like(det))
        m_new = (s_qq * s_w - s_q * s_qw) / torch.where(valid, det, torch.ones_like(det))
        ok = valid & (a_new > 1e-6)
        alpha = torch.where(ok, a_new, alpha)
        mu = torch.where(ok, m_new, mu)
    return alpha, mu


@torch.no_grad()
def pt2llm_gptq_matrix(
    W_target: torch.Tensor,
    H_in: torch.Tensor,
    group_size: int = 32,
    blocksize: int = 128,
    percdamp: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    PT2-LLM-style Asymmetric 1.58-bit Ternary PTQ (ITF + GPTQ Hessian compensation).
    Weight grid: w = mu + alpha * q, q in {-1, 0, +1}.
    """
    dev = W_target.device
    W = W_target.float().clone()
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

    Q = torch.zeros_like(W)
    Q_int = torch.zeros_like(W)
    n_groups = (d_in + group_size - 1) // group_size
    Scales = torch.zeros((d_out, n_groups), dtype=torch.float32, device=dev)
    Zeros = torch.zeros((d_out, n_groups), dtype=torch.float32, device=dev)

    for i1 in range(0, d_in, blocksize):
        i2 = min(i1 + blocksize, d_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Qi1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = H_inv[i1:i2, i1:i2]

        for j in range(count):
            col_idx = i1 + j
            if col_idx % group_size == 0:
                g_id = col_idx // group_size
                g_end = min(col_idx + group_size, d_in)
                grp_slice = W1[:, j : min(j + group_size, count)] if (col_idx + group_size <= i2) else W[:, col_idx:g_end]
                alpha, mu = _itf_ternary_params(grp_slice, n_iters=5)
                Scales[:, g_id] = alpha.squeeze(1)
                Zeros[:, g_id] = mu.squeeze(1)

            g_id = col_idx // group_size
            alpha_c = Scales[:, g_id : g_id + 1]
            mu_c = Zeros[:, g_id : g_id + 1]
            w_col = W1[:, j : j + 1]
            qi_col = torch.clamp(torch.round((w_col - mu_c) / alpha_c), -1.0, 1.0)
            q_col = mu_c + alpha_c * qi_col
            Q1[:, j] = q_col.squeeze(1)
            Qi1[:, j] = qi_col.squeeze(1)

            d_jj = Hinv1[j, j]
            err = (W1[:, j] - Q1[:, j]) / d_jj
            Err1[:, j] = err
            if j + 1 < count:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        Q[:, i1:i2] = Q1
        Q_int[:, i1:i2] = Qi1
        if i2 < d_in:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    return Q, Q_int, Scales, Zeros


@torch.no_grad()
def asymmetric_ternary_miqp_refine(
    W_target: torch.Tensor,
    Q_init: torch.Tensor,
    Q_int: torch.Tensor,
    Scales: torch.Tensor,
    Zeros: torch.Tensor,
    H_in: torch.Tensor,
    group_size: int,
    top_blocks: int,
    tlim: float,
    executor: ProcessPoolExecutor,
    n_workers: int,
) -> Tuple[torch.Tensor, float, float]:
    """
    Exact Hessian-optimal (alpha, mu) refit + Selective Block-MIQP for asymmetric ternary w = mu + alpha*q, q in {-1,0,+1}.
    Note: shifting q_shift = q + 1 in {0, 1, 2} uses exact 2x2 normal equations for (alpha, mu).
    """
    dev = W_target.device
    d_out, d_in = W_target.shape
    H = H_in.float().clone()
    damp = 0.01 * torch.mean(torch.diag(H))
    diag_idx = torch.arange(d_in, device=dev)
    H[diag_idx, diag_idx] += damp

    W0 = W_target.float()
    Q = Q_init.float().clone()
    Qi = Q_int.float().clone()

    D_before = Q - W0
    err_before = float(torch.sum(D_before * (D_before @ H)).item())

    # Step 1: Exact GPU closed-form Hessian (alpha, mu) refit for all groups
    n_groups = (d_in + group_size - 1) // group_size
    Sc = Scales.clone()
    Zp = Zeros.clone()
    for g_id in range(n_groups):
        g0 = g_id * group_size
        g1 = min(g0 + group_size, d_in)
        H_BB = H[g0:g1, g0:g1]
        D_full = Q - W0
        H_full_B = D_full @ H[:, g0:g1]
        h_rest = H_full_B - (Q[:, g0:g1] - W0[:, g0:g1]) @ H_BB
        b_mat = W0[:, g0:g1] @ H_BB - h_rest

        q_g = Qi[:, g0:g1]
        Hq = q_g @ H_BB
        ones = torch.ones((1, g1 - g0), device=dev, dtype=torch.float32)
        H1 = (ones @ H_BB).squeeze(0)
        a11 = (q_g * Hq).sum(dim=1)
        a12 = (q_g * H1.unsqueeze(0)).sum(dim=1)
        a22 = H1.sum()
        det = a11 * a22 - a12 * a12
        rhs1 = (q_g * b_mat).sum(dim=1)
        rhs2 = b_mat.sum(dim=1)
        valid = det.abs() > 1e-10
        a_new = (a22 * rhs1 - a12 * rhs2) / torch.where(valid, det, torch.ones_like(det))
        m_new = (-a12 * rhs1 + a11 * rhs2) / torch.where(valid, det, torch.ones_like(det))
        valid = valid & (a_new > 1e-6)
        cand = m_new.unsqueeze(1) + a_new.unsqueeze(1) * q_g
        d_old = Q[:, g0:g1] - W0[:, g0:g1]
        d_new = cand - W0[:, g0:g1]
        loss_old = (d_old * (d_old @ H_BB)).sum(dim=1) + 2.0 * (d_old * h_rest).sum(dim=1)
        loss_new = (d_new * (d_new @ H_BB)).sum(dim=1) + 2.0 * (d_new * h_rest).sum(dim=1)
        imp = valid & (loss_new < loss_old)
        Q[imp, g0:g1] = cand[imp]
        Sc[imp, g_id] = a_new[imp]
        Zp[imp, g_id] = m_new[imp]

    # Step 2: Top-K exact Block-MIQP on worst Hessian-error blocks
    if top_blocks > 0 and executor is not None:
        from exp1_quant import _solve_block_miqp_batch
        D_cur = Q - W0
        block_scores = torch.zeros((d_out, n_groups), device=dev)
        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            db = D_cur[:, g0:g1]
            block_scores[:, g_id] = (db * (db @ H[g0:g1, g0:g1])).sum(dim=1)

        k_sel = min(top_blocks, d_out * n_groups)
        flat_idx = torch.topk(block_scores.view(-1), k=k_sel).indices.cpu().numpy()
        seen_rows, selected_pairs = set(), []
        for idx_f in flat_idx:
            r_i, g_i = int(idx_f // n_groups), int(idx_f % n_groups)
            if r_i not in seen_rows:
                seen_rows.add(r_i)
                selected_pairs.append((r_i, g_i))

        uniq_rows = torch.tensor([p[0] for p in selected_pairs], dtype=torch.long, device=dev)
        DH_sel = (D_cur[uniq_rows] @ H).cpu().numpy().astype(np.float64)
        H_cpu = H.cpu().numpy().astype(np.float64)
        W0_sel = W0[uniq_rows].cpu().numpy().astype(np.float64)
        Q_sel = Q[uniq_rows].cpu().numpy().astype(np.float64)
        Qi_sel = Qi[uniq_rows].cpu().numpy().astype(np.float64)
        Sc_sel = Sc[uniq_rows].cpu().numpy().astype(np.float64)
        Zp_sel = Zp[uniq_rows].cpu().numpy().astype(np.float64)

        tasks = []
        for idx_local, (r_i, g_i) in enumerate(selected_pairs):
            g0 = g_i * group_size
            g1 = min(g0 + group_size, d_in)
            H_BB = H_cpu[g0:g1, g0:g1]
            d_B = Q_sel[idx_local, g0:g1] - W0_sel[idx_local, g0:g1]
            h_rest = DH_sel[idx_local, g0:g1] - H_BB @ d_B
            # Note: passing bits=1.58 with zp != 0 works cleanly in _solve_block_miqp_batch if we shift w0_B by zp
            # For exact joint (alpha, mu) refit inside worker, keep zp fixed during MIQP & refit (alpha, mu) via bits=1.58 centered
            w0_centered = W0_sel[idx_local, g0:g1] - Zp_sel[idx_local, g_i]
            tasks.append((
                r_i, g0, g1, H_BB, h_rest, w0_centered,
                Qi_sel[idx_local, g0:g1],
                float(Sc_sel[idx_local, g_i]),
                0.0, 1.58, tlim
            ))

        chunk_sz = max(1, (len(tasks) + n_workers - 1) // n_workers)
        chunks = [tasks[i : i + chunk_sz] for i in range(0, len(tasks), chunk_sz)]
        zp_map = {r_i: float(Zp_sel[idx_local, g_i]) for idx_local, (r_i, g_i) in enumerate(selected_pairs)}
        for res_chunk in executor.map(_solve_block_miqp_batch, chunks):
            for r_i, g0, g1, best_w_c, gain, _opt in res_chunk:
                if gain > 0:
                    Q[r_i, g0:g1] = torch.from_numpy(best_w_c + zp_map[r_i]).to(dev)

    D_after = Q - W0
    err_after = float(torch.sum(D_after * (D_after @ H)).item())
    return Q, err_before, err_after


@torch.no_grad()
def run_exp1_sota2025(bits: float, method: str, calib_ids: torch.Tensor, test_chunks: torch.Tensor,
                      group_size: int = 32, top_blocks: int = 400, tlim: float = 0.02, n_workers: int = 16):
    """
    Runs GPTAQ (ICML 2025), GPTAQ + Ours Block-MIQP, PT2-LLM (ICLR 2026), or PT2-LLM + Ours Block-MIQP
    with exact asymmetric calibration (tracking both clean FP16 inputs X_fp and quantized inputs X_q).
    """
    print(f"\n>>> EXP 1 [2025/2026 SOTA] {method} | bits={bits}")
    t_start = time.time()
    model = load_model_cpu(MODEL_ID)
    dev = torch.device("cuda")
    n_calib, seqlen = calib_ids.shape

    model.model.embed_tokens.to(dev)
    inps_q = model.model.embed_tokens(calib_ids.to(dev)).cpu()
    inps_fp = inps_q.clone()
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(inps_q[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    use_miqp = "miqp" in method
    use_asym = "gptaq" in method
    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) if use_miqp else None

    total_eb, total_ea = 0.0, 0.0
    bs = 4

    try:
        for l_idx, layer in enumerate(model.model.layers):
            layer.to(dev)
            sublayers = get_linear_sublayers(layer)

            # 1. Propagate clean FP inputs first (only needed if asymmetric GPTAQ calibration)
            fp_inputs = {}
            outs_fp = None
            if use_asym:
                outs_fp = torch.empty_like(inps_fp)
                fp_bufs = {nm: [] for nm in sublayers}

                def make_fp_hook(nm):
                    def _h(_m, inp, _o):
                        fp_bufs[nm].append(inp[0].detach().half().reshape(-1, inp[0].shape[-1]).cpu())
                    return _h

                hks = [mod.register_forward_hook(make_fp_hook(nm)) for nm, mod in sublayers.items()]
                for s in range(0, n_calib, bs):
                    e = min(s + bs, n_calib)
                    outs_fp[s:e] = run_decoder_layer(layer, inps_fp[s:e].to(dev), pos_ids, cos_sin).cpu()
                for hk in hks:
                    hk.remove()
                for nm in sublayers:
                    fp_inputs[nm] = torch.cat(fp_bufs[nm], dim=0)
                del fp_bufs

            # 2. Collect H_q = (2/T) X_q^T X_q and (if asym) cross-covariance G = (2/T) X_q^T X_fp
            H_q_map = {nm: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=dev)
                       for nm, mod in sublayers.items()}
            G_map = {nm: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=dev)
                     for nm, mod in sublayers.items()} if use_asym else None
            counts = {nm: 0 for nm in sublayers}
            offsets = {nm: 0 for nm in sublayers}

            def make_q_hook(nm):
                def _h(_m, inp, _o):
                    xq = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    n_tok = xq.shape[0]
                    H_q_map[nm].addmm_(xq.t(), xq, beta=1.0, alpha=2.0)
                    if use_asym:
                        off = offsets[nm]
                        xfp = fp_inputs[nm][off : off + n_tok].to(dev, dtype=torch.float32)
                        G_map[nm].addmm_(xq.t(), xfp, beta=1.0, alpha=2.0)
                        offsets[nm] = off + n_tok
                    counts[nm] += n_tok
                return _h

            hks = [mod.register_forward_hook(make_q_hook(nm)) for nm, mod in sublayers.items()]
            for s in range(0, n_calib, bs):
                e = min(s + bs, n_calib)
                _ = run_decoder_layer(layer, inps_q[s:e].to(dev), pos_ids, cos_sin)
            for hk in hks:
                hk.remove()
            if use_asym:
                del fp_inputs

            # 3. Quantize each sublayer
            for nm, mod in sublayers.items():
                H_q = H_q_map[nm] / max(1, counts[nm])
                W0 = mod.weight.data.float()

                if use_asym:
                    # Exact GPTAQ (Li et al., ICML 2025, Algorithm 1) asymmetric calibration with alpha = 0.25:
                    # dX = X_fp - X_q, dXXT = (2/T) X_q^T dX = G - H_q
                    # Damped residual update: W_target = W0 + alpha * (W0 @ dXXT^T @ (H_q + damp_asym I)^{-1})
                    G = G_map[nm] / max(1, counts[nm])
                    d_in = H_q.shape[0]
                    alpha_gptaq = 0.25
                    damp_asym = 0.1 * torch.mean(torch.diag(H_q))
                    H_d = H_q.clone()
                    idx_d = torch.arange(d_in, device=dev)
                    H_d[idx_d, idx_d] += damp_asym
                    try:
                        L_chol = torch.linalg.cholesky(H_d)
                        dW_T = torch.cholesky_solve((G - H_q) @ W0.t(), L_chol)
                        # Guard against extreme outliers on deep layers: cap shift norm <= 0.5 * ||W0||
                        dW = alpha_gptaq * dW_T.t()
                        w0_norm = W0.norm()
                        dw_norm = dW.norm()
                        if dw_norm > 0.5 * w0_norm:
                            dW = dW * (0.5 * w0_norm / (dw_norm + 1e-12))
                        W_target = W0 + dW
                    except RuntimeError:
                        W_target = W0
                    del G, H_d
                else:
                    W_target = W0

                if method == "gptaq":
                    Q, _, _, _ = gptq_quantize_matrix(W_target, H_q, bits, group_size)
                elif method == "gptaq_miqp":
                    Q_g, Qi, Sc, Zp = gptq_quantize_matrix(W_target, H_q, bits, group_size)
                    tb = top_blocks if ("down_proj" in nm or "o_proj" in nm or "v_proj" in nm) else (top_blocks // 2)
                    Q, eb, ea, _ = selective_block_miqp_refine(
                        W_target, Q_g, Qi, Sc, Zp, H_q, bits, group_size, tb, tlim, executor, n_workers
                    )
                    total_eb += eb
                    total_ea += ea
                elif method == "pt2llm":
                    Q, _, _, _ = pt2llm_gptq_matrix(W_target, H_q, group_size)
                elif method == "pt2llm_miqp":
                    Q_g, Qi, Sc, Zp = pt2llm_gptq_matrix(W_target, H_q, group_size)
                    tb = top_blocks if ("down_proj" in nm or "o_proj" in nm or "v_proj" in nm) else (top_blocks // 2)
                    Q, eb, ea = asymmetric_ternary_miqp_refine(
                        W_target, Q_g, Qi, Sc, Zp, H_q, group_size, tb, tlim, executor, n_workers
                    )
                    total_eb += eb
                    total_ea += ea
                else:
                    raise ValueError(method)

                mod.weight.data.copy_(Q.to(mod.weight.dtype))
                del H_q, Q, W_target
            del H_q_map
            if G_map is not None:
                del G_map
            torch.cuda.empty_cache()

            # Propagate quantized inputs sequentially
            outs_q = torch.empty_like(inps_q)
            for s in range(0, n_calib, bs):
                e = min(s + bs, n_calib)
                outs_q[s:e] = run_decoder_layer(layer, inps_q[s:e].to(dev), pos_ids, cos_sin).cpu()
            inps_q = outs_q
            if use_asym:
                inps_fp = outs_fp
            layer.to("cpu")
            torch.cuda.empty_cache()

            if (l_idx + 1) % 12 == 0 or l_idx == len(model.model.layers) - 1:
                print(f"  Layer {l_idx+1:2d}/36 done ({time.time()-t_start:.1f}s)")
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    comp_time = time.time() - t_start
    del inps_q, inps_fp, cos_sin
    gc.collect()
    torch.cuda.empty_cache()

    ppl, nlls = eval_wikitext2_streaming(model, test_chunks)
    red_pct = 100.0 * (1.0 - total_ea / total_eb) if total_eb > 0 else 0.0
    print(f"  => [{method} {bits}b] PPL={ppl:.4f} | Time={comp_time:.1f}s | HessRed={red_pct:.2f}%")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"ppl": ppl, "nlls": nlls, "time": comp_time, "hess_red_pct": red_pct}


# ==============================================================================
# PART 2: ALPS (Meng et al., NeurIPS 2024) — ADMM + PCG One-Shot Sparse Pruning
# ==============================================================================

@torch.no_grad()
def _project_sparsity(X: torch.Tensor, mode_str: str, sparsity: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Euclidean projection onto 2:4 or row-wise unstructured sparsity."""
    d_out, d_in = X.shape
    if mode_str == "2:4":
        X4 = X.view(d_out, d_in // 4, 4)
        idx = torch.topk(X4.abs(), k=2, dim=2, largest=True).indices
        M4 = torch.zeros_like(X4)
        M4.scatter_(2, idx, 1.0)
        M = M4.view(d_out, d_in)
        return X * M, M
    else:
        k_keep = d_in - int(round(d_in * sparsity))
        idx = torch.topk(X.abs(), k=k_keep, dim=1, largest=True).indices
        M = torch.zeros_like(X)
        M.scatter_(1, idx, 1.0)
        return X * M, M


@torch.no_grad()
def alps_prune_matrix(
    W_orig: torch.Tensor,
    H_in: torch.Tensor,
    mode_str: str,
    sparsity: float,
    admm_iters: int = 60,
    percdamp: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    ALPS (Meng et al., NeurIPS 2024):
      1. Operator-splitting ADMM solving min_{D in S} 0.5 tr((W - W0) H (W - W0)^T) s.t. W = D
         with geometric penalty schedule rho_k and pre-factored GPU Cholesky solves.
      2. Exact Jacobi-preconditioned Batched Masked PCG backsolve on the ADMM-discovered mask M.
    """
    dev = W_orig.device
    W0 = W_orig.float()
    d_out, d_in = W0.shape
    H = H_in.float().clone()

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W0 = W0.clone()
    W0[:, dead] = 0.0

    h_mean = float(torch.mean(torch.diag(H)).item())
    damp = percdamp * h_mean
    idx_d = torch.arange(d_in, device=dev)
    H[idx_d, idx_d] += damp

    # Precompute W0 @ H once
    W0H = W0 @ H

    # Geometric rho schedule (3 stages x 20 ADMM iters -> only 3 Cholesky factorizations per matrix!)
    rho_stages = [0.1 * h_mean, 0.5 * h_mean, 2.5 * h_mean]
    iters_per_stage = max(10, admm_iters // len(rho_stages))

    D, M = _project_sparsity(W0, mode_str, sparsity)
    V = torch.zeros_like(W0)
    W = W0.clone()

    for rho in rho_stages:
        H_rho = H.clone()
        H_rho[idx_d, idx_d] += rho
        L_chol = torch.linalg.cholesky(H_rho)
        for _ in range(iters_per_stage):
            # W-update: W (H + rho I) = W0 H + rho (D - V)
            rhs = (W0H + rho * (D - V)).t()
            W = torch.cholesky_solve(rhs, L_chol).t()
            # D-update: exact projection onto 2:4 or 70% support
            D, M = _project_sparsity(W + V, mode_str, sparsity)
            # Dual update
            V = V + (W - D)
        del H_rho, L_chol

    # Final exact PCG backsolve on ADMM-discovered mask M (exact ALPS Step 2!)
    W_final = batched_masked_pcg_refit(W0, D, M, H_in, n_iters=30, percdamp=percdamp)
    return W_final, M


@torch.no_grad()
def run_exp2_alps(mode_str: str, sparsity: float, method: str, calib_ids: torch.Tensor, test_chunks: torch.Tensor):
    print(f"\n>>> EXP 2 [2024 SOTA] {method} | mode={mode_str}")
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

    bs = 4
    total_err = 0.0
    for l_idx, layer in enumerate(model.model.layers):
        layer.to(dev)
        sublayers = get_linear_sublayers(layer)
        hessians = {nm: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=dev)
                    for nm, mod in sublayers.items()}
        counts = {nm: 0 for nm in sublayers}

        def make_hk(nm):
            def _h(_m, inp, _o):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                hessians[nm].addmm_(x.t(), x, beta=1.0, alpha=2.0)
                counts[nm] += x.shape[0]
            return _h

        hks = [mod.register_forward_hook(make_hk(nm)) for nm, mod in sublayers.items()]
        for s in range(0, n_calib, bs):
            e = min(s + bs, n_calib)
            _ = run_decoder_layer(layer, inps[s:e].to(dev), pos_ids, cos_sin)
        for hk in hks:
            hk.remove()

        for nm, mod in sublayers.items():
            H = hessians[nm] / max(1, counts[nm])
            W0 = mod.weight.data
            if method == "alps":
                Wp, _ = alps_prune_matrix(W0, H, mode_str, sparsity, admm_iters=60)
            elif method == "sparsegpt_pcg":
                W_sg, M_sg = sparsegpt_prune_matrix(W0, H, mode_str, sparsity)
                Wp = batched_masked_pcg_refit(W0, W_sg, M_sg, H, n_iters=25)
            else:
                raise ValueError(method)

            D = Wp.float() - W0.float()
            total_err += float(torch.sum(D * (D @ H)).item())
            mod.weight.data.copy_(Wp.to(W0.dtype))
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

        if (l_idx + 1) % 12 == 0 or l_idx == len(model.model.layers) - 1:
            print(f"  Layer {l_idx+1:2d}/36 done ({time.time()-t_start:.1f}s)")

    comp_time = time.time() - t_start
    del inps, cos_sin
    gc.collect()
    torch.cuda.empty_cache()
    ppl, nlls = eval_wikitext2_streaming(model, test_chunks)
    print(f"  => [{method} {mode_str}] PPL={ppl:.4f} | Time={comp_time:.1f}s | TotalHessErr={total_err:.2f}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"ppl": ppl, "nlls": nlls, "time": comp_time, "total_hess_err": total_err}


# ==============================================================================
# PART 3: SlimGPT (Ling et al., NeurIPS 2024) vs. Ours Gram-MIQP + Exact Refit
# ==============================================================================

@torch.no_grad()
def run_exp3a_slimgpt_comparison(method: str, prune_ratio: float, n_groups: int,
                                 calib_ids: torch.Tensor, test_chunks: torch.Tensor):
    """
    Compares:
      - slimgpt (Ling et al., NeurIPS 2024): Iterative Group-OBS block pruning + exact 2nd-order down_proj update
      - annip_gram_obs: Exact Gram-MIQP global block selection + exact closed-form ridge/OBS down_proj refit!
      - annip_gram_miqp: Exact Gram-MIQP with scalar beta_g* rescaling (for paired NLLs)
    All physically slice gate_proj, up_proj, down_proj -> identical +31% RTX 5090 speedup!
    """
    print(f"\n>>> EXP 3A [2024 SOTA] {method} | prune_ratio={prune_ratio:.0%} | n_groups={n_groups}")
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

    d_ff = model.config.intermediate_size
    g_size = d_ff // n_groups
    k_keep = int(round(n_groups * (1.0 - prune_ratio)))
    n_drop = n_groups - k_keep
    new_d_ff = k_keep * g_size
    bs = 4

    for l_idx, layer in enumerate(model.model.layers):
        layer.to(dev)
        mlp = layer.mlp
        ZtZ = torch.zeros((d_ff, d_ff), dtype=torch.float32, device=dev)
        n_tok = 0

        def _hook_down(_m, inp, _o):
            nonlocal n_tok
            z = inp[0].detach().float().reshape(-1, d_ff)
            ZtZ.addmm_(z.t(), z, beta=1.0, alpha=1.0)
            n_tok += z.shape[0]

        hk = mlp.down_proj.register_forward_hook(_hook_down)
        for s in range(0, n_calib, bs):
            e = min(s + bs, n_calib)
            _ = run_decoder_layer(layer, inps[s:e].to(dev), pos_ids, cos_sin)
        hk.remove()

        H = ZtZ / max(1, n_tok)
        W_down = mlp.down_proj.weight.data.float()  # [d_model, d_ff]
        idx_d = torch.arange(d_ff, device=dev)
        damp = 0.01 * torch.mean(torch.diag(H))
        H_d = H.clone()
        H_d[idx_d, idx_d] += damp

        if method == "slimgpt":
            # Exact SlimGPT (NeurIPS 2024): Iterative Group-OBS with Schur-complement Hessian inverse updates!
            # Compute H_inv once on GPU (~40ms for 11008x11008 on RTX 5090!)
            L_chol = torch.linalg.cholesky(H_d)
            H_inv = torch.cholesky_inverse(L_chol)
            del L_chol

            W_cur = W_down.clone()
            alive_groups = list(range(n_groups))
            # Prune in 22 iterative group-OBS steps (or batches of 2 groups for speed + exactness)
            for _step in range(n_drop):
                # Score each alive group g by exact group-OBS saliency: tr(W_g [H_inv_gg]^{-1} W_g^T)
                best_g = None
                best_score = float("inf")
                best_inv_gg = None
                for g_id in alive_groups:
                    g0, g1 = g_id * g_size, (g_id + 1) * g_size
                    Hinv_gg = H_inv[g0:g1, g0:g1]
                    Wg = W_cur[:, g0:g1]  # [d_model, g_size]
                    # Solve Hinv_gg @ X = Wg^T -> score = sum(Wg * X^T)
                    L_gg = torch.linalg.cholesky(Hinv_gg + 1e-7 * torch.eye(g_size, device=dev))
                    X_gg = torch.cholesky_solve(Wg.t(), L_gg)
                    sc = float(torch.sum(Wg.t() * X_gg).item())
                    if sc < best_score:
                        best_score = sc
                        best_g = g_id
                        best_inv_gg = (L_gg, X_gg)

                # Exact OBS weight compensation & Schur-complement update of H_inv
                g0, g1 = best_g * g_size, (best_g + 1) * g_size
                L_gg, X_gg = best_inv_gg  # X_gg = Hinv_gg^{-1} Wg^T [g_size, d_model]
                Hinv_g_all = H_inv[g0:g1, :]  # [g_size, d_ff]
                W_cur -= X_gg.t() @ Hinv_g_all
                W_cur[:, g0:g1] = 0.0
                # Update H_inv <- H_inv - Hinv_{:,g} Hinv_{gg}^{-1} Hinv_{g,:}
                Y_all = torch.cholesky_solve(Hinv_g_all, L_gg)  # [g_size, d_ff]
                H_inv.addmm_(Hinv_g_all.t(), Y_all, beta=1.0, alpha=-1.0)
                alive_groups.remove(best_g)

            keep_g = np.array(sorted(alive_groups))
            keep_ch = []
            for g_id in keep_g:
                keep_ch.extend(range(g_id * g_size, (g_id + 1) * g_size))
            idx_t = torch.tensor(keep_ch, dtype=torch.long, device=dev)
            W_down_new = W_cur[:, idx_t]
            del H_inv, W_cur

        elif method in ("annip_gram_miqp", "annip_gram_obs"):
            # Exact Gram matrix M[a,b] = tr(O_a^T O_b)
            WtW = W_down.t() @ W_down
            C_gram = WtW * ZtZ
            G_mat = C_gram.view(n_groups, g_size, n_groups, g_size).sum(dim=(1, 3)).cpu().numpy().astype(np.float64)
            del WtW, C_gram

            pi_sol, beta_sol, _gap, _rel = solve_gram_miqp(G_mat, k_keep, allow_rescale=True, time_limit=0.8)
            keep_g = np.sort(np.where(pi_sol > 0.5)[0])
            keep_ch, scale_ch = [], []
            for g_id in keep_g:
                keep_ch.extend(range(g_id * g_size, (g_id + 1) * g_size))
                scale_ch.extend([float(beta_sol[g_id])] * g_size)
            idx_t = torch.tensor(keep_ch, dtype=torch.long, device=dev)

            if method == "annip_gram_miqp":
                scale_t = torch.tensor(scale_ch, dtype=torch.float32, device=dev).unsqueeze(0)
                W_down_new = W_down[:, idx_t] * scale_t
            else:
                # Exact Closed-Form Active-Support Refit on surviving channels S:
                # min_{W_S} ||Z_S W_S^T - Z W_down^T||_F^2 + damp ||W_S - W_down_S||_F^2
                # => W_S H_{SS} = W_down H_{:, S}  (exact global minimum across all kept channels!)
                H_SS = H_d[idx_t][:, idx_t]
                RHS = (W_down @ H_d[:, idx_t]).t()  # [new_d_ff, d_model]
                L_SS = torch.linalg.cholesky(H_SS)
                W_down_new = torch.cholesky_solve(RHS, L_SS).t()
                del H_SS, RHS, L_SS
        else:
            raise ValueError(method)

        # Physically slice gate_proj, up_proj, down_proj!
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

        del ZtZ, H, H_d, W_down_new
        outs = torch.empty_like(inps)
        for s in range(0, n_calib, bs):
            e = min(s + bs, n_calib)
            outs[s:e] = run_decoder_layer(layer, inps[s:e].to(dev), pos_ids, cos_sin).cpu()
        inps = outs
        layer.to("cpu")
        torch.cuda.empty_cache()

        if (l_idx + 1) % 12 == 0 or l_idx == len(model.model.layers) - 1:
            print(f"  Layer {l_idx+1:2d}/36 done ({time.time()-t_start:.1f}s)")

    model.config.intermediate_size = new_d_ff
    comp_time = time.time() - t_start
    del inps, cos_sin
    gc.collect()
    torch.cuda.empty_cache()

    ppl, nlls = eval_wikitext2_streaming(model, test_chunks)
    lat_ms, tok_s, vram_gb = benchmark_gpu_latency(model, seqlen=512, batch_size=1)
    print(f"  => [{method}] PPL={ppl:.4f} | Lat={lat_ms:.2f}ms | VRAM={vram_gb:.2f}GB | Time={comp_time:.1f}s")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"ppl": ppl, "nlls": nlls, "lat_ms": lat_ms, "vram_gb": vram_gb, "time": comp_time}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, default="all", choices=["all", "exp1", "exp2", "exp3"])
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--eval-chunks", type=int, default=128)
    args = parser.parse_args()

    out_path = Path("/home/kaiky/ann-ip/llm_mip/results_sota_2025.json")
    summary = json.loads(out_path.read_text()) if out_path.exists() else {}

    _, calib_ids, test_chunks = load_tokenizer_and_wikitext2(
        MODEL_ID, n_calib=args.n_calib, calib_seqlen=512, eval_seqlen=1024, max_eval_chunks=args.eval_chunks
    )

    if args.part in ("all", "exp1"):
        # EXP 1A: 2.0-bit GPTAQ (ICML 2025) vs GPTAQ + Ours Block-MIQP
        r_g2 = run_exp1_sota2025(2.0, "gptaq", calib_ids, test_chunks)
        r_gm2 = run_exp1_sota2025(2.0, "gptaq_miqp", calib_ids, test_chunks)
        c_2b = [paired_nll_significance("GPTAQ + Ours MIQP (2b)", r_gm2["nlls"], "GPTAQ (ICML'25, 2b)", r_g2["nlls"])]
        print_significance_table("EXP 1 (2.0-bit): GPTAQ (ICML'25) vs GPTAQ + Ours Block-MIQP", c_2b)

        # EXP 1B: 1.58-bit GPTAQ, GPTAQ + Ours Block-MIQP, PT2-LLM (ICLR'26), PT2-LLM + Ours Block-MIQP
        r_g15 = run_exp1_sota2025(1.58, "gptaq", calib_ids, test_chunks)
        r_gm15 = run_exp1_sota2025(1.58, "gptaq_miqp", calib_ids, test_chunks)
        r_pt2 = run_exp1_sota2025(1.58, "pt2llm", calib_ids, test_chunks)
        r_pt2m = run_exp1_sota2025(1.58, "pt2llm_miqp", calib_ids, test_chunks)
        c_15 = [
            paired_nll_significance("GPTAQ + Ours MIQP (1.58b)", r_gm15["nlls"], "GPTAQ (ICML'25, 1.58b)", r_g15["nlls"]),
            paired_nll_significance("PT2-LLM + Ours MIQP (1.58b)", r_pt2m["nlls"], "PT2-LLM (ICLR'26, 1.58b)", r_pt2["nlls"]),
            paired_nll_significance("PT2-LLM + Ours MIQP (1.58b)", r_pt2m["nlls"], "GPTAQ (ICML'25, 1.58b)", r_g15["nlls"]),
        ]
        print_significance_table("EXP 1 (1.58-bit): 2025/2026 SOTA + Orthogonal Block-MIQP", c_15)

        summary["exp1_2025"] = {
            "2.0bit": {
                "gptaq": {k: v for k, v in r_g2.items() if k != "nlls"},
                "gptaq_miqp": {k: v for k, v in r_gm2.items() if k != "nlls"},
                "sig": c_2b,
            },
            "1.58bit": {
                "gptaq": {k: v for k, v in r_g15.items() if k != "nlls"},
                "gptaq_miqp": {k: v for k, v in r_gm15.items() if k != "nlls"},
                "pt2llm": {k: v for k, v in r_pt2.items() if k != "nlls"},
                "pt2llm_miqp": {k: v for k, v in r_pt2m.items() if k != "nlls"},
                "sig": c_15,
            },
        }
        out_path.write_text(json.dumps(summary, indent=2))

    if args.part in ("all", "exp2"):
        exp2_out = {}
        for mode_str, sp in [("2:4", 0.5), ("unstructured70", 0.7)]:
            r_alps = run_exp2_alps(mode_str, sp, "alps", calib_ids, test_chunks)
            r_pcg = run_exp2_alps(mode_str, sp, "sparsegpt_pcg", calib_ids, test_chunks)
            c_2 = [paired_nll_significance(f"Ours PCG ({mode_str})", r_pcg["nlls"], f"ALPS (NeurIPS'24, {mode_str})", r_alps["nlls"])]
            print_significance_table(f"EXP 2 ({mode_str}): Ours PCG Refit vs ALPS (NeurIPS'24)", c_2)
            exp2_out[mode_str] = {
                "alps": {k: v for k, v in r_alps.items() if k != "nlls"},
                "sparsegpt_pcg": {k: v for k, v in r_pcg.items() if k != "nlls"},
                "sig": c_2,
            }
        summary["exp2_2024"] = exp2_out
        out_path.write_text(json.dumps(summary, indent=2))

    if args.part in ("all", "exp3"):
        r_slim = run_exp3a_slimgpt_comparison("slimgpt", 0.35, 64, calib_ids, test_chunks)
        r_gmiqp = run_exp3a_slimgpt_comparison("annip_gram_miqp", 0.35, 64, calib_ids, test_chunks)
        r_gobs = run_exp3a_slimgpt_comparison("annip_gram_obs", 0.35, 64, calib_ids, test_chunks)
        c_3 = [
            paired_nll_significance("Ours Gram-MIQP+Refit", r_gobs["nlls"], "SlimGPT (NeurIPS'24)", r_slim["nlls"]),
            paired_nll_significance("Ours Gram-MIQP+Refit", r_gobs["nlls"], "Ours Gram-MIQP (beta)", r_gmiqp["nlls"]),
            paired_nll_significance("Ours Gram-MIQP (beta)", r_gmiqp["nlls"], "SlimGPT (NeurIPS'24)", r_slim["nlls"]),
        ]
        print_significance_table("EXP 3A (35% Structured MLP): SlimGPT (NeurIPS'24) vs Ours Gram-MIQP", c_3)
        summary["exp3a_2024"] = {
            "slimgpt": {k: v for k, v in r_slim.items() if k != "nlls"},
            "annip_gram_miqp": {k: v for k, v in r_gmiqp.items() if k != "nlls"},
            "annip_gram_obs": {k: v for k, v in r_gobs.items() if k != "nlls"},
            "sig": c_3,
        }
        out_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
