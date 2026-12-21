"""
Experiment 1: 1.58-bit Ternary & 2-bit PTQ on Qwen2.5-3B (3.09B params)
Compares:
  - FP16/BF16 Dense (reference)
  - RTN (Round-to-Nearest, per-group)
  - GPTQ (Frantar et al., ICLR 2023 — exact Cholesky column-by-column Hessian quantization)
  - ann-ip Selective Block-MIQP (GPTQ + Exact Gurobi Block-MIQP + Closed-form Hessian Scale Refit)
Evaluates WikiText-2 Test Perplexity + Paired Wilcoxon Signed-Rank Test across all test chunks.
"""

import argparse
import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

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


# ======================== WORKER PROCESS FOR PARALLEL BLOCK-MIQP ========================

_WORKER_ENV = None


def _init_worker():
    global _WORKER_ENV
    _WORKER_ENV = gp.Env(empty=True)
    _WORKER_ENV.setParam("OutputFlag", 0)
    _WORKER_ENV.setParam("Threads", 1)
    _WORKER_ENV.start()


def _solve_block_miqp_batch(tasks):
    """
    Solve a batch of exact g x g convex MIQPs for 1.58-bit or 2-bit group quantization.
    Each task: (row_idx, g_start, g_end, H_BB, h_rest_plus, w0_B, q_init, alpha_init, zp_init, bits, time_limit)
    Minimizes exact Hessian loss: (w_B(q) - w0_B)^T H_BB (w_B(q) - w0_B) + 2 * h_rest^T (w_B(q) - w0_B)
    where w_B(q) = zp + alpha * q, q in {-1,0,1} (1.58b) or {0,1,2,3} (2b).
    Then performs exact closed-form Hessian-optimal (alpha, zp) refit on the solved discrete q*!
    """
    global _WORKER_ENV
    if _WORKER_ENV is None:
        _init_worker()

    results = []
    for task in tasks:
        row_idx, g_start, g_end, H_BB, h_rest, w0_B, q_init, alpha, zp, bits, tlim = task
        g = len(w0_B)
        q_lb = -1 if bits < 2.0 else 0
        q_ub = 1 if bits < 2.0 else 3

        # Target RHS vector b = H_BB @ w0_B - h_rest
        b_vec = H_BB @ w0_B - h_rest

        # Initial Hessian objective value (for strict monotonic safeguard)
        w_init = zp + alpha * q_init
        d_init = w_init - w0_B
        obj_init = float(d_init @ (H_BB @ d_init) + 2.0 * (h_rest @ d_init))

        best_w = w_init
        best_obj = obj_init
        solved_opt = 0

        try:
            m = gp.Model(env=_WORKER_ENV)
            m.Params.TimeLimit = tlim
            m.Params.MIPGap = 1e-3
            m.Params.MIPFocus = 1

            q = m.addMVar(g, lb=q_lb, ub=q_ub, vtype=GRB.INTEGER)
            q.Start = q_init

            # Objective: alpha^2 * q^T H_BB q + 2 * alpha * (H_BB @ (zp*1 - w0_B) + h_rest)^T q
            Q_mat = (alpha * alpha) * H_BB
            lin_vec = 2.0 * alpha * (H_BB @ (zp - w0_B) + h_rest)
            m.setObjective(q @ Q_mat @ q + lin_vec @ q, GRB.MINIMIZE)
            m.optimize()

            if m.SolCount > 0:
                q_sol = np.clip(np.round(q.X), q_lb, q_ub)
                if m.Status == GRB.OPTIMAL:
                    solved_opt = 1

                # Closed-form Hessian-optimal scale (and zero-point for 2-bit) given q_sol!
                Hq = H_BB @ q_sol
                denom = float(q_sol @ Hq)
                if bits < 2.0:
                    if denom > 1e-12:
                        alpha_opt = float(q_sol @ b_vec) / denom
                        alpha_opt = max(alpha_opt, 1e-6)
                    else:
                        alpha_opt = alpha
                    w_cand = alpha_opt * q_sol
                else:
                    ones = np.ones(g, dtype=np.float64)
                    H1 = H_BB @ ones
                    a11 = denom
                    a12 = float(q_sol @ H1)
                    a22 = float(ones @ H1)
                    det = a11 * a22 - a12 * a12
                    if abs(det) > 1e-12:
                        rhs1 = float(q_sol @ b_vec)
                        rhs2 = float(ones @ b_vec)
                        alpha_opt = (a22 * rhs1 - a12 * rhs2) / det
                        zp_opt = (-a12 * rhs1 + a11 * rhs2) / det
                        if alpha_opt < 1e-6:
                            alpha_opt, zp_opt = alpha, zp
                    else:
                        alpha_opt, zp_opt = alpha, zp
                    w_cand = zp_opt + alpha_opt * q_sol

                d_cand = w_cand - w0_B
                obj_cand = float(d_cand @ (H_BB @ d_cand) + 2.0 * (h_rest @ d_cand))
                if obj_cand < best_obj:
                    best_obj = obj_cand
                    best_w = w_cand
        except Exception:
            pass

        results.append((row_idx, g_start, g_end, best_w.astype(np.float32), obj_init - best_obj, solved_opt))
    return results


# ======================== QUANTIZATION ALGORITHMS (GPU) ========================

def _compute_group_params(W_grp: torch.Tensor, bits: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (scale [d_out, 1], zero_point [d_out, 1]) for a group."""
    if bits < 2.0:
        # 1.58-bit BitNet/TWN ternary: scale = mean(|W_grp|), zero_point = 0
        scale = W_grp.abs().mean(dim=1, keepdim=True).clamp(min=1e-6)
        zp = torch.zeros_like(scale)
    else:
        # 2-bit asymmetric: {0, 1, 2, 3}
        w_min = W_grp.min(dim=1, keepdim=True).values
        w_max = W_grp.max(dim=1, keepdim=True).values
        scale = ((w_max - w_min) / 3.0).clamp(min=1e-6)
        zp = w_min
    return scale, zp


def _quant_dequant(w_col: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor, bits: float):
    if bits < 2.0:
        q = torch.clamp(torch.round(w_col / scale), -1.0, 1.0)
        return q * scale, q
    else:
        q = torch.clamp(torch.round((w_col - zp) / scale), 0.0, 3.0)
        return zp + q * scale, q


@torch.no_grad()
def rtn_quantize_matrix(W_orig: torch.Tensor, bits: float, group_size: int = 32) -> torch.Tensor:
    W = W_orig.float().clone()
    d_out, d_in = W.shape
    Q = torch.empty_like(W)
    for g0 in range(0, d_in, group_size):
        g1 = min(g0 + group_size, d_in)
        scale, zp = _compute_group_params(W[:, g0:g1], bits)
        q_blk, _ = _quant_dequant(W[:, g0:g1], scale, zp, bits)
        Q[:, g0:g1] = q_blk
    return Q


@torch.no_grad()
def gptq_quantize_matrix(
    W_orig: torch.Tensor,
    H_in: torch.Tensor,
    bits: float,
    group_size: int = 32,
    blocksize: int = 128,
    percdamp: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact GPTQ (Frantar et al., ICLR 2023) on GPU.
    Returns (Q_dequant, Q_int, Scales [d_out, n_groups], Zeros [d_out, n_groups]).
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

    # Stable Cholesky inverse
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
                # Compute group params from current compensated weights W
                grp_slice = W1[:, j : min(j + group_size, count)] if (col_idx + group_size <= i2) else W[:, col_idx:g_end]
                scale, zp = _compute_group_params(grp_slice, bits)
                Scales[:, g_id] = scale.squeeze(1)
                Zeros[:, g_id] = zp.squeeze(1)

            g_id = col_idx // group_size
            scale_c = Scales[:, g_id : g_id + 1]
            zp_c = Zeros[:, g_id : g_id + 1]

            w_col = W1[:, j : j + 1]
            q_col, qi_col = _quant_dequant(w_col, scale_c, zp_c, bits)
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
def selective_block_miqp_refine(
    W_orig: torch.Tensor,
    Q_gptq: torch.Tensor,
    Q_int: torch.Tensor,
    Scales: torch.Tensor,
    Zeros: torch.Tensor,
    H_in: torch.Tensor,
    bits: float,
    group_size: int,
    top_blocks: int,
    tlim_per_block: float,
    executor: ProcessPoolExecutor,
    n_workers: int,
) -> Tuple[torch.Tensor, float, float, int]:
    """
    ann-ip Selective Block-MIQP Refinement over GPTQ:
      1. Fast GPU Hessian-optimal scale refit across ALL groups (zero extra bits).
      2. Rank ALL (row, group) blocks by exact Hessian error delta_B^T H_BB delta_B.
      3. Solve EXACT g x g convex MIQP in parallel on the top `top_blocks` worst blocks!
    Guaranteed strictly <= GPTQ Hessian error on every block.
    """
    dev = W_orig.device
    d_out, d_in = W_orig.shape
    H = H_in.float().clone()
    damp = 0.01 * torch.mean(torch.diag(H))
    diag_idx = torch.arange(d_in, device=dev)
    H[diag_idx, diag_idx] += damp

    W0 = W_orig.float()
    Q = Q_gptq.float().clone()
    Qi = Q_int.float().clone()

    # Measure exact GPTQ Hessian error BEFORE refinement
    D_before = Q - W0
    err_before = float(torch.sum(D_before * (D_before @ H)).item())

    # Step 1: Fast exact GPU closed-form Hessian scale refit on ALL groups (0 extra bits!)
    n_groups = (d_in + group_size - 1) // group_size
    Sc = Scales.clone()
    Zp = Zeros.clone()
    for g_id in range(n_groups):
        g0 = g_id * group_size
        g1 = min(g0 + group_size, d_in)
        H_BB = H[g0:g1, g0:g1]
        # Exact residual interaction with all other columns
        D_full = Q - W0
        H_full_B = D_full @ H[:, g0:g1]  # [d_out, g]
        h_rest = H_full_B - (Q[:, g0:g1] - W0[:, g0:g1]) @ H_BB
        b_mat = W0[:, g0:g1] @ H_BB - h_rest  # [d_out, g]

        q_g = Qi[:, g0:g1]
        Hq = q_g @ H_BB
        denom = (q_g * Hq).sum(dim=1)  # [d_out]
        if bits < 2.0:
            valid = denom > 1e-10
            num = (q_g * b_mat).sum(dim=1)
            a_new = torch.where(valid, (num / denom.clamp(min=1e-10)).clamp(min=1e-6), Sc[:, g_id])
            cand = a_new.unsqueeze(1) * q_g
            # Strict monotonic check per row
            d_old = Q[:, g0:g1] - W0[:, g0:g1]
            d_new = cand - W0[:, g0:g1]
            loss_old = (d_old * (d_old @ H_BB)).sum(dim=1) + 2.0 * (d_old * h_rest).sum(dim=1)
            loss_new = (d_new * (d_new @ H_BB)).sum(dim=1) + 2.0 * (d_new * h_rest).sum(dim=1)
            imp = loss_new < loss_old
            Q[imp, g0:g1] = cand[imp]
            Sc[imp, g_id] = a_new[imp]
        else:
            ones = torch.ones((1, g1 - g0), device=dev, dtype=torch.float32)
            H1 = (ones @ H_BB).squeeze(0)  # [g]
            a11 = denom
            a12 = (q_g * H1.unsqueeze(0)).sum(dim=1)
            a22 = H1.sum()
            det = a11 * a22 - a12 * a12
            rhs1 = (q_g * b_mat).sum(dim=1)
            rhs2 = b_mat.sum(dim=1)
            valid = det.abs() > 1e-10
            a_new = (a22 * rhs1 - a12 * rhs2) / torch.where(valid, det, torch.ones_like(det))
            z_new = (-a12 * rhs1 + a11 * rhs2) / torch.where(valid, det, torch.ones_like(det))
            valid = valid & (a_new > 1e-6)
            cand = z_new.unsqueeze(1) + a_new.unsqueeze(1) * q_g
            d_old = Q[:, g0:g1] - W0[:, g0:g1]
            d_new = cand - W0[:, g0:g1]
            loss_old = (d_old * (d_old @ H_BB)).sum(dim=1) + 2.0 * (d_old * h_rest).sum(dim=1)
            loss_new = (d_new * (d_new @ H_BB)).sum(dim=1) + 2.0 * (d_new * h_rest).sum(dim=1)
            imp = valid & (loss_new < loss_old)
            Q[imp, g0:g1] = cand[imp]
            Sc[imp, g_id] = a_new[imp]
            Zp[imp, g_id] = z_new[imp]

    # Step 2: Rank ALL (row, group) blocks by exact Hessian error and solve TOP blocks with Gurobi MIQP!
    if top_blocks > 0:
        D_cur = Q - W0
        block_scores = torch.zeros((d_out, n_groups), device=dev)
        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            db = D_cur[:, g0:g1]
            block_scores[:, g_id] = (db * (db @ H[g0:g1, g0:g1])).sum(dim=1)

        k_sel = min(top_blocks, d_out * n_groups)
        flat_idx = torch.topk(block_scores.view(-1), k=k_sel).indices.cpu().numpy()
        sel_rows = flat_idx // n_groups
        sel_grps = flat_idx % n_groups

        # Avoid modifying two groups of the same row in the same parallel batch (ensures strict monotonicity!)
        seen_rows = set()
        selected_pairs = []
        for r_i, g_i in zip(sel_rows, sel_grps):
            r_i, g_i = int(r_i), int(g_i)
            if r_i not in seen_rows:
                seen_rows.add(r_i)
                selected_pairs.append((r_i, g_i))

        # Precompute H_full_rows = D_cur[r] @ H for selected rows on GPU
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
            tasks.append((
                r_i, g0, g1, H_BB, h_rest,
                W0_sel[idx_local, g0:g1],
                Qi_sel[idx_local, g0:g1],
                float(Sc_sel[idx_local, g_i]),
                float(Zp_sel[idx_local, g_i]),
                bits, tlim_per_block,
            ))

        # Dispatch in chunks across parallel worker processes
        chunk_sz = max(1, (len(tasks) + n_workers - 1) // n_workers)
        chunks = [tasks[i : i + chunk_sz] for i in range(0, len(tasks), chunk_sz)]
        total_opt = 0
        for res_chunk in executor.map(_solve_block_miqp_batch, chunks):
            for r_i, g0, g1, best_w, _gain, opt in res_chunk:
                Q[r_i, g0:g1] = torch.from_numpy(best_w).to(dev)
                total_opt += opt
    else:
        total_opt = 0

    D_after = Q - W0
    err_after = float(torch.sum(D_after * (D_after @ H)).item())
    return Q, err_before, err_after, total_opt


@torch.no_grad()
def run_quant_experiment(
    method: str,
    bits: float,
    calib_ids: torch.Tensor,
    test_chunks: torch.Tensor,
    group_size: int = 32,
    top_blocks: int = 400,
    tlim: float = 0.02,
    n_workers: int = 16,
):
    print(f"\n>>> Running EXP 1 [{method}] | bits={bits} | group_size={group_size} | top_blocks={top_blocks}")
    t_start = time.time()
    model = load_model_cpu(MODEL_ID)
    dev = torch.device("cuda")
    n_calib, seqlen = calib_ids.shape

    # Compute initial calibration hidden states
    model.model.embed_tokens.to(dev)
    inps = model.model.embed_tokens(calib_ids.to(dev)).cpu()  # [n_calib, seqlen, d_model]
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(inps[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) if method == "annip_miqp" else None

    total_err_before = 0.0
    total_err_after = 0.0
    total_miqp_opt = 0

    try:
        for l_idx, layer in enumerate(model.model.layers):
            layer.to(dev)
            sublayers = get_linear_sublayers(layer)

            # Accumulate exact H = 2 X^T X on GPU for every sublayer in this Transformer block
            hessians = {name: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=dev)
                        for name, mod in sublayers.items()}
            counts = {name: 0 for name in sublayers}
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

            # Compress each linear sublayer
            for nm, mod in sublayers.items():
                H = hessians[nm] / max(1, counts[nm])
                W0 = mod.weight.data

                if method == "rtn":
                    Q = rtn_quantize_matrix(W0, bits, group_size)
                elif method == "gptq":
                    Q, _, _, _ = gptq_quantize_matrix(W0, H, bits, group_size)
                elif method == "annip_scale_only":
                    Q_g, Qi, Sc, Zp = gptq_quantize_matrix(W0, H, bits, group_size)
                    Q, eb, ea, _ = selective_block_miqp_refine(
                        W0, Q_g, Qi, Sc, Zp, H, bits, group_size, 0, tlim, None, n_workers
                    )
                    total_err_before += eb
                    total_err_after += ea
                elif method == "annip_miqp":
                    Q_g, Qi, Sc, Zp = gptq_quantize_matrix(W0, H, bits, group_size)
                    # Focus more MIQP budget on sensitive projections (down_proj, o_proj, v_proj)
                    tb = top_blocks if ("down_proj" in nm or "o_proj" in nm or "v_proj" in nm) else (top_blocks // 2)
                    Q, eb, ea, opt_c = selective_block_miqp_refine(
                        W0, Q_g, Qi, Sc, Zp, H, bits, group_size, tb, tlim, executor, n_workers
                    )
                    total_err_before += eb
                    total_err_after += ea
                    total_miqp_opt += opt_c
                else:
                    raise ValueError(method)

                mod.weight.data.copy_(Q.to(W0.dtype))
                del H, Q
            del hessians
            torch.cuda.empty_cache()

            # Propagate compressed layer outputs sequentially to next layer (exact GPTQ protocol)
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
    red_pct = 100.0 * (1.0 - total_err_after / total_err_before) if total_err_before > 0 else 0.0
    print(f"  => [{method} {bits}-bit] WikiText-2 PPL = {ppl:.4f} | Time = {comp_time:.1f}s | HessianErrReduction = {red_pct:.2f}% | MIQP_opt={total_miqp_opt}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ppl, chunk_nlls, comp_time, red_pct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=float, nargs="+", default=[1.58, 2.0])
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--eval-chunks", type=int, default=128)
    parser.add_argument("--top-blocks", type=int, default=400)
    parser.add_argument("--tlim", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    _, calib_ids, test_chunks = load_tokenizer_and_wikitext2(
        MODEL_ID, n_calib=args.n_calib, calib_seqlen=512, eval_seqlen=1024, max_eval_chunks=args.eval_chunks
    )

    # Dense BF16 baseline
    print("\n>>> Evaluating Dense BF16 Baseline (Qwen2.5-3B)...")
    dense_model = load_model_cpu(MODEL_ID)
    ppl_dense, nll_dense = eval_wikitext2_streaming(dense_model, test_chunks)
    print(f"  => [Dense BF16] WikiText-2 PPL = {ppl_dense:.4f} ({len(nll_dense)} chunks of 1024 tokens)")
    del dense_model
    gc.collect()
    torch.cuda.empty_cache()

    all_summary = {"dense_bf16": ppl_dense}

    for bits in args.bits:
        results = {}
        for meth in ["rtn", "gptq", "annip_scale_only", "annip_miqp"]:
            ppl, nlls, t_s, red = run_quant_experiment(
                meth, bits, calib_ids, test_chunks,
                group_size=args.group_size, top_blocks=args.top_blocks, tlim=args.tlim, n_workers=args.workers
            )
            results[meth] = (ppl, nlls, t_s, red)

        comps = [
            paired_nll_significance(f"ann-ip MIQP ({bits}b)", results["annip_miqp"][1], f"RTN ({bits}b)", results["rtn"][1]),
            paired_nll_significance(f"ann-ip MIQP ({bits}b)", results["annip_miqp"][1], f"GPTQ ({bits}b)", results["gptq"][1]),
            paired_nll_significance(f"ann-ip MIQP ({bits}b)", results["annip_miqp"][1], f"Abl:ScaleOnly ({bits}b)", results["annip_scale_only"][1]),
        ]
        print_significance_table(f"EXP 1 — Qwen2.5-3B {bits}-bit PTQ (WikiText-2, {len(nll_dense)} paired chunks)", comps)
        all_summary[f"{bits}bit"] = {k: {"ppl": v[0], "time": v[2], "hess_red_pct": v[3]} for k, v in results.items()}
        all_summary[f"{bits}bit_sig"] = comps

    with open("/home/kaiky/ann-ip/llm_mip/results_exp1_quant.json", "w") as f:
        json.dump(all_summary, f, indent=2)


if __name__ == "__main__":
    main()
