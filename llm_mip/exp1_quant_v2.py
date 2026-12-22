#!/usr/bin/env python3
"""
Experiment 1 V2 (Audited ICML 2027 Upgrade — Paper A Core Engine):
  Implements ALL P0 fixes, faithful official 2023–2026 baselines, AND Phase 3 algorithmic upgrades:
    Baselines (ZERO strawmen):
      1. Strong GPTQ (ICLR'23): actorder=True + MSE-optimal clipping grid search + optimal ternary init
      2. Official GPTAQ (ICML'25): Exact P = alpha * ((dXXT @ Hinv.T).triu(1)) @ Hinv inside Cholesky OBS
      3. Full PT2-LLM (ICLR'26): SSR column reordering + ITF (10 iters) + AGA (Hessian-aligned grid inside OBS)
      4. JARQ-style / Cheap Discrete Search (2026): Global Row Scale QP + fast GPU 1-opt CD + 2-opt swaps
    Our Upgraded Algorithms (Phase 3):
      A. Global Row-Wise Joint Scale QP: theta* = (A^T H A + lam I)^{-1} A^T H w_tgt across ALL groups jointly!
      B. Potential-Gain Block Selection: score every block by exact continuous relaxation drop
         Delta_relax = g_B^T H_BB^{-1} g_B, pick best block per row, then top-K distinct rows (100% budget used)
      C. True Joint Code+Scale+Offset Block-MIQP (exact binary x continuous McCormick linearization):
           Ternary: q_i = b_i^+ - b_i^-,  u_i^± = alpha * b_i^±,  w_i = z + u_i^+ - u_i^-
           2-bit:   q_i = b_{i,0} + 2 b_{i,1},  u_{i,k} = alpha * b_{i,k},  w_i = z + u_{i,0} + 2 u_{i,1}
         Simultaneously optimizes discrete codes q_B, continuous scale alpha_B, AND offset z_B!
  Zero silent exceptions: records full Gurobi telemetry (Status, SolCount, MIPGap, runtime, codes_changed).
  Evaluates FULL WikiText-2 + C4 perplexity + moving-block bootstrap CIs + exact effective bits/weight.
"""

import argparse
import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import torch

from common import (
    MODEL_ID,
    compute_effective_bits,
    eval_ppl_direct,
    get_linear_sublayers,
    load_c4_eval_chunks,
    load_model_cpu,
    load_tokenizer_and_wikitext2,
    paired_nll_significance,
    print_significance_table,
    run_decoder_layer,
)


# ======================== GUROBI WORKER: TRUE JOINT CODE+SCALE+OFFSET MIQP ========================

_WORKER_ENV = None


def _init_worker():
    global _WORKER_ENV
    _WORKER_ENV = gp.Env(empty=True)
    _WORKER_ENV.setParam("OutputFlag", 0)
    _WORKER_ENV.setParam("Threads", 1)
    _WORKER_ENV.start()


def _solve_joint_block_miqp_batch(tasks):
    """
    Solve TRUE WHOLE-GROUP COUPLED Joint (q_sub, alpha, z) convex MIQP via exact binary*continuous
    McCormick linearization (ZERO bilinear approximations, ZERO group-scale mismatch for ANY group size g!):
      Group B = B_sub U B_fix:
        - On B_sub (|B_sub|=s): discrete codes q_i in {-1,0,+1} or {0,1,2,3} with exact McCormick u_i = alpha * b_i.
        - On B_fix (|B_fix|=g-s): fixed codes q_F, exact affine weights w_F = z*1 + alpha*q_F.
      Let v = [w_sub; alpha; z] (or [w_sub; alpha] if symmetric), so w_B = A v.
      Then the EXACT whole-group quadratic objective is:
        v^T (A^T H_BB A) v + 2 (A^T (h_out_B - H_BB w_tgt_B))^T v  (guaranteed convex PSD!).
    Returns full solver telemetry (zero silent exceptions!).
    """
    global _WORKER_ENV
    if _WORKER_ENV is None:
        _init_worker()

    results = []
    for task in tasks:
        (row_idx, grp_id, g0, g1, sub_local, H_BB, h_out_B, w_tgt_B, q_grp_init,
         alpha_init, zp_init, bits, use_offset, tlim) = task
        g = len(w_tgt_B)
        s = len(sub_local)
        mask_sub = np.zeros(g, dtype=bool)
        mask_sub[sub_local] = True
        fix_local = np.where(~mask_sub)[0]

        w_grp_init = (zp_init if use_offset else 0.0) + alpha_init * q_grp_init
        d_init = w_grp_init - w_tgt_B
        obj_init = float(d_init @ (H_BB @ d_init) + 2.0 * (h_out_B @ d_init))

        best_w_grp = w_grp_init.copy()
        best_q_grp = q_grp_init.copy()
        best_alpha = float(alpha_init)
        best_zp = float(zp_init if use_offset else 0.0)
        best_obj = obj_init

        status = -1
        sol_count = 0
        mip_gap = 1.0
        n_changed = 0
        exc_msg = ""
        t0 = time.perf_counter()

        try:
            # Build exact linear map A: v -> w_B where v = [w_sub (s), alpha (1), (optional z (1))]
            n_v = s + (2 if use_offset else 1)
            A = np.zeros((g, n_v), dtype=np.float64)
            for idx_k, loc_k in enumerate(sub_local):
                A[loc_k, idx_k] = 1.0
            if len(fix_local) > 0:
                A[fix_local, s] = q_grp_init[fix_local]
                if use_offset:
                    A[fix_local, s + 1] = 1.0

            Q_red = A.T @ H_BB @ A
            Q_red = 0.5 * (Q_red + Q_red.T)  # exact symmetry
            lin_red = 2.0 * (A.T @ (h_out_B - H_BB @ w_tgt_B))

            m = gp.Model(env=_WORKER_ENV)
            m.Params.TimeLimit = tlim
            m.Params.MIPGap = 1e-3
            m.Params.MIPFocus = 1

            L_a = max(1e-6, 0.45 * alpha_init)
            U_a = max(L_a * 1.1, 1.85 * alpha_init)

            v_vars = m.addMVar(n_v, lb=-GRB.INFINITY, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name="v")
            w_sub = v_vars[:s]
            alpha_v = v_vars[s]
            alpha_v.LB = L_a
            alpha_v.UB = U_a

            v_start = np.zeros(n_v, dtype=np.float64)
            v_start[:s] = w_grp_init[sub_local]
            v_start[s] = float(np.clip(alpha_init, L_a, U_a))

            if use_offset:
                z_rad = max(0.75 * alpha_init, 1e-4)
                z_v = v_vars[s + 1]
                z_v.LB = zp_init - z_rad
                z_v.UB = zp_init + z_rad
                v_start[s + 1] = float(zp_init)
            else:
                z_v = None
            v_vars.Start = v_start

            q_sub_init = q_grp_init[sub_local]
            if bits < 2.0:
                bp = m.addMVar(s, vtype=GRB.BINARY)
                bm = m.addMVar(s, vtype=GRB.BINARY)
                up = m.addMVar(s, lb=0.0, ub=U_a, vtype=GRB.CONTINUOUS)
                um = m.addMVar(s, lb=0.0, ub=U_a, vtype=GRB.CONTINUOUS)

                bp_init = (q_sub_init > 0.5).astype(np.float64)
                bm_init = (q_sub_init < -0.5).astype(np.float64)
                bp.Start = bp_init
                bm.Start = bm_init
                up.Start = alpha_init * bp_init
                um.Start = alpha_init * bm_init

                m.addConstr(bp + bm <= 1.0)
                m.addConstr(up >= L_a * bp)
                m.addConstr(up <= U_a * bp)
                m.addConstr(up >= alpha_v - U_a * (1.0 - bp))
                m.addConstr(up <= alpha_v - L_a * (1.0 - bp))

                m.addConstr(um >= L_a * bm)
                m.addConstr(um <= U_a * bm)
                m.addConstr(um >= alpha_v - U_a * (1.0 - bm))
                m.addConstr(um <= alpha_v - L_a * (1.0 - bm))

                if use_offset:
                    m.addConstr(w_sub == z_v + up - um)
                else:
                    m.addConstr(w_sub == up - um)
            else:
                b0 = m.addMVar(s, vtype=GRB.BINARY)
                b1 = m.addMVar(s, vtype=GRB.BINARY)
                u0 = m.addMVar(s, lb=0.0, ub=U_a, vtype=GRB.CONTINUOUS)
                u1 = m.addMVar(s, lb=0.0, ub=U_a, vtype=GRB.CONTINUOUS)

                qi_int = np.clip(np.round(q_sub_init), 0, 3).astype(int)
                b0_init = (qi_int % 2).astype(np.float64)
                b1_init = (qi_int // 2).astype(np.float64)
                b0.Start = b0_init
                b1.Start = b1_init
                u0.Start = alpha_init * b0_init
                u1.Start = alpha_init * b1_init

                m.addConstr(u0 >= L_a * b0)
                m.addConstr(u0 <= U_a * b0)
                m.addConstr(u0 >= alpha_v - U_a * (1.0 - b0))
                m.addConstr(u0 <= alpha_v - L_a * (1.0 - b0))

                m.addConstr(u1 >= L_a * b1)
                m.addConstr(u1 <= U_a * b1)
                m.addConstr(u1 >= alpha_v - U_a * (1.0 - b1))
                m.addConstr(u1 <= alpha_v - L_a * (1.0 - b1))

                m.addConstr(w_sub == z_v + u0 + 2.0 * u1)

            m.setObjective(v_vars @ Q_red @ v_vars + lin_red @ v_vars, GRB.MINIMIZE)
            m.optimize()

            status = int(m.Status)
            sol_count = int(m.SolCount)
            if sol_count > 0:
                mip_gap = float(m.MIPGap) if status != GRB.OPTIMAL else 0.0
                if bits < 2.0:
                    q_sub_sol = np.round(bp.X) - np.round(bm.X)
                else:
                    q_sub_sol = np.round(b0.X) + 2.0 * np.round(b1.X)

                q_full_sol = q_grp_init.copy()
                q_full_sol[sub_local] = q_sub_sol

                # Exact closed-form continuous polish of shared (alpha, z) over the ENTIRE group B!
                b_vec = H_BB @ w_tgt_B - h_out_B
                Hq = H_BB @ q_full_sol
                a11 = float(q_full_sol @ Hq)
                if not use_offset:
                    a_opt = float(q_full_sol @ b_vec) / a11 if a11 > 1e-12 else float(alpha_v.X)
                    a_opt = max(a_opt, 1e-6)
                    z_opt = 0.0
                    w_cand = a_opt * q_full_sol
                else:
                    ones = np.ones(g, dtype=np.float64)
                    H1 = H_BB @ ones
                    a12 = float(q_full_sol @ H1)
                    a22 = float(ones @ H1)
                    det = a11 * a22 - a12 * a12
                    if abs(det) > 1e-12:
                        r1 = float(q_full_sol @ b_vec)
                        r2 = float(ones @ b_vec)
                        a_opt = (a22 * r1 - a12 * r2) / det
                        z_opt = (-a12 * r1 + a11 * r2) / det
                        if a_opt < 1e-6:
                            a_opt, z_opt = float(alpha_v.X), float(z_v.X)
                    else:
                        a_opt, z_opt = float(alpha_v.X), float(z_v.X)
                    w_cand = z_opt + a_opt * q_full_sol

                d_cand = w_cand - w_tgt_B
                obj_cand = float(d_cand @ (H_BB @ d_cand) + 2.0 * (h_out_B @ d_cand))
                # External strict monotonic acceptance rule over the ENTIRE group B!
                if obj_cand < best_obj - 1e-12:
                    best_obj = obj_cand
                    best_w_grp = w_cand
                    best_q_grp = q_full_sol
                    best_alpha = float(a_opt)
                    best_zp = float(z_opt)
                    n_changed = int(np.sum(np.abs(q_sub_sol - q_sub_init) > 0.5))
            m.dispose()
        except Exception as e:
            exc_msg = f"{type(e).__name__}: {e}"

        elapsed = time.perf_counter() - t0
        results.append((
            row_idx, grp_id, g0, g1, best_w_grp.astype(np.float32), best_q_grp.astype(np.float32),
            best_alpha, best_zp, obj_init - best_obj, status, sol_count, mip_gap, n_changed, elapsed, exc_msg
        ))
    return results


# ======================== FAITHFUL QUANTIZATION INITIALIZERS (GPU) ========================

@torch.no_grad()
def _mse_2bit_params(W_grp: torch.Tensor, n_grid: int = 12) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official GPTQ mse=True asymmetric 2-bit grid search minimizing ||q - w||_2^2."""
    w_min = W_grp.min(dim=1, keepdim=True).values
    w_max = W_grp.max(dim=1, keepdim=True).values
    best_err = torch.full((W_grp.shape[0], 1), float("inf"), device=W_grp.device, dtype=W_grp.dtype)
    best_s = ((w_max - w_min) / 3.0).clamp(min=1e-6)
    best_z = w_min.clone()
    for p in np.linspace(1.0, 0.72, n_grid):
        mn = w_min * p
        mx = w_max * p
        s = ((mx - mn) / 3.0).clamp(min=1e-6)
        q = torch.clamp(torch.round((W_grp - mn) / s), 0.0, 3.0)
        err = ((mn + s * q) - W_grp).pow(2).sum(dim=1, keepdim=True)
        imp = err < best_err
        best_err = torch.where(imp, err, best_err)
        best_s = torch.where(imp, s, best_s)
        best_z = torch.where(imp, mn, best_z)
    return best_s, best_z


@torch.no_grad()
def _mse_sym_ternary_params(W_grp: torch.Tensor, n_iters: int = 6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optimal MSE symmetric ternary fitting (eliminates weak AbsMean strawman!)."""
    alpha = W_grp.abs().mean(dim=1, keepdim=True).clamp(min=1e-6)
    for _ in range(n_iters):
        q = torch.clamp(torch.round(W_grp / alpha), -1.0, 1.0)
        denom = (q * q).sum(dim=1, keepdim=True)
        num = (q * W_grp).sum(dim=1, keepdim=True)
        ok = denom > 0.5
        alpha = torch.where(ok, (num / denom.clamp(min=1.0)).clamp(min=1e-6), alpha)
    return alpha, torch.zeros_like(alpha)


@torch.no_grad()
def _itf_asym_ternary_params(
    W_grp: torch.Tensor,
    H_BB: Optional[torch.Tensor] = None,
    n_iters: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    PT2-LLM (Yan et al., ICLR 2026) Iterative Asymmetric Ternary Fitting (ITF) +
    Activation-aware Grid Alignment (AGA when H_BB is provided!).
    """
    mu = W_grp.mean(dim=1, keepdim=True)
    alpha = (W_grp - mu).abs().mean(dim=1, keepdim=True).clamp(min=1e-6)
    g = float(W_grp.shape[1])

    # Stage 1: Exact ITF in weight space (up to 10 iterations)
    for _ in range(n_iters):
        q = torch.clamp(torch.round((W_grp - mu) / alpha), -1.0, 1.0)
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

    # Stage 2: Official PT2-LLM Activation-aware Grid Alignment (AGA) using block Hessian H_BB!
    if H_BB is not None:
        ones = torch.ones((1, W_grp.shape[1]), device=W_grp.device, dtype=W_grp.dtype)
        H1 = (ones @ H_BB).squeeze(0)
        a22 = H1.sum()
        b_mat = W_grp @ H_BB
        for _ in range(3):
            q = torch.clamp(torch.round((W_grp - mu) / alpha), -1.0, 1.0)
            Hq = q @ H_BB
            a11 = (q * Hq).sum(dim=1, keepdim=True)
            a12 = (q * H1.unsqueeze(0)).sum(dim=1, keepdim=True)
            det = a11 * a22 - a12 * a12
            r1 = (q * b_mat).sum(dim=1, keepdim=True)
            r2 = b_mat.sum(dim=1, keepdim=True)
            valid = det.abs() > 1e-10
            a_new = (a22 * r1 - a12 * r2) / torch.where(valid, det, torch.ones_like(det))
            m_new = (-a12 * r1 + a11 * r2) / torch.where(valid, det, torch.ones_like(det))
            ok = valid & (a_new > 1e-6)
            alpha = torch.where(ok, a_new, alpha)
            mu = torch.where(ok, m_new, mu)
    return alpha, mu


@torch.no_grad()
def quantize_obs_matrix(
    W_orig: torch.Tensor,
    H_in: torch.Tensor,
    bits: float,
    mode: str,  # "gptq_strong", "gptaq_official", "pt2llm_full"
    dXXT_in: Optional[torch.Tensor] = None,
    group_size: int = 128,
    blocksize: int = 128,
    percdamp: float = 0.01,
    alpha_gptaq: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Faithful official-grade OBS quantization:
      - gptq_strong:   actorder=True + MSE-optimal grid search (no weak AbsMean strawman!)
      - gptaq_official: Exact GPTAQ (Li et al., ICML'25) P = alpha * ((dXXT @ Hinv.T).triu(1)) @ Hinv + actorder + MSE
      - pt2llm_full:   Exact PT2-LLM (Yan et al., ICLR'26) SSR column reordering + ITF + AGA inside OBS!
    Returns (Q_dequant, Q_int, Scales, Zeros, perm, invperm) in ORIGINAL column order (and perm for group mapping).
    """
    dev = W_orig.device
    W = W_orig.float().clone()
    W_orig_perm = W.clone()
    d_out, d_in = W.shape
    H = H_in.float().clone()

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    W_orig_perm[:, dead] = 0.0

    # Column reordering: actorder (GPTQ/GPTAQ) or SSR (PT2-LLM: descending activation-weighted saliency)
    if mode == "pt2llm_full":
        # SSR: reorder by descending column activation energy * weight norm (groups structurally salient cols!)
        saliency = torch.diag(H).clamp(min=0.0).sqrt() * W.norm(dim=0)
        perm = torch.argsort(saliency, descending=True)
    else:
        # Official GPTQ / GPTAQ actorder=True: descending Hessian diagonal
        perm = torch.argsort(torch.diag(H), descending=True)

    invperm = torch.argsort(perm)
    W = W[:, perm]
    W_orig_perm = W_orig_perm[:, perm]
    H = H[perm][:, perm]

    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(d_in, device=dev)
    H_orig_perm = H.clone()
    H[diag_idx, diag_idx] += damp

    for mult in (1.0, 10.0, 100.0):
        try:
            H_chol = torch.linalg.cholesky(H)
            H_inv_full = torch.cholesky_inverse(H_chol)
            H_inv = torch.linalg.cholesky(H_inv_full, upper=True)
            break
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * mult * 5.0

    # Exact official GPTAQ (ICML 2025) P matrix:
    # P = alpha * ((dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv
    P_mat = None
    if mode == "gptaq_official" and dXXT_in is not None:
        dXXT_p = dXXT_in.float()[perm][:, perm]
        dXXT_p[dead[perm], :] = 0.0
        dXXT_p[:, dead[perm]] = 0.0
        P_mat = alpha_gptaq * ((dXXT_p @ H_inv.t()).triu_(diagonal=1)) @ H_inv
        del dXXT_p

    Q = torch.zeros_like(W)
    Q_int = torch.zeros_like(W)
    n_groups = (d_in + group_size - 1) // group_size
    Scales = torch.zeros((d_out, n_groups), dtype=torch.float32, device=dev)
    Zeros = torch.zeros((d_out, n_groups), dtype=torch.float32, device=dev)

    use_asym = (bits >= 2.0) or (mode == "pt2llm_full")

    for i1 in range(0, d_in, blocksize):
        i2 = min(i1 + blocksize, d_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        W0_1 = W_orig_perm[:, i1:i2]
        Q1 = torch.zeros_like(W1)
        Qi1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = H_inv[i1:i2, i1:i2]
        P1 = P_mat[i1:i2, i1:i2] if P_mat is not None else None

        for j in range(count):
            col_idx = i1 + j
            if col_idx % group_size == 0:
                g_id = col_idx // group_size
                g_end = min(col_idx + group_size, d_in)
                grp_slice = W1[:, j : min(j + group_size, count)] if (col_idx + group_size <= i2) else W[:, col_idx:g_end]
                if bits >= 2.0:
                    sc, zp = _mse_2bit_params(grp_slice, n_grid=12)
                elif mode == "pt2llm_full":
                    H_BB = H[col_idx:g_end, col_idx:g_end]
                    sc, zp = _itf_asym_ternary_params(grp_slice, H_BB=H_BB, n_iters=10)
                else:
                    sc, zp = _mse_sym_ternary_params(grp_slice, n_iters=6)
                Scales[:, g_id] = sc.squeeze(1)
                Zeros[:, g_id] = zp.squeeze(1)

            g_id = col_idx // group_size
            sc_c = Scales[:, g_id : g_id + 1]
            zp_c = Zeros[:, g_id : g_id + 1]
            w_col = W1[:, j : j + 1]

            if bits < 2.0:
                qi_col = torch.clamp(torch.round((w_col - zp_c) / sc_c), -1.0, 1.0)
                q_col = zp_c + sc_c * qi_col
            else:
                qi_col = torch.clamp(torch.round((w_col - zp_c) / sc_c), 0.0, 3.0)
                q_col = zp_c + sc_c * qi_col

            Q1[:, j] = q_col.squeeze(1)
            Qi1[:, j] = qi_col.squeeze(1)

            d_jj = Hinv1[j, j]
            err = (W1[:, j] - Q1[:, j]) / d_jj
            Err1[:, j] = err
            if j + 1 < count:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
                if P1 is not None:
                    # Official GPTAQ asymmetric compensation step!
                    W1[:, j + 1 :] += W0_1[:, j : j + 1] * P1[j, j + 1 :].unsqueeze(0)

        Q[:, i1:i2] = Q1
        Q_int[:, i1:i2] = Qi1
        if i2 < d_in:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]
            if P_mat is not None:
                W[:, i2:] += W0_1 @ P_mat[i1:i2, i2:]

    return Q, Q_int, Scales, Zeros, perm, invperm


# ======================== PHASE 3A: GLOBAL ROW-WISE JOINT SCALE QP (GPU) ========================

@torch.no_grad()
def global_row_scale_qp(
    W_tgt_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    group_size: int,
    use_offset: bool,
    n_sweeps: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Phase 3A Upgrade: Solve ALL group scales (and offsets) of EVERY row JOINTLY across cross-group H interactions!
    For each row j with fixed integer codes Q_int, w_j = A_j theta_j where theta_j = [alpha_1, ..., alpha_G, (z_1, ..., z_G)].
    Exact global normal equations per row: (A_j^T H A_j + eps I) theta_j = A_j^T H w_tgt_j.
    Vectorized on GPU using exact group-block contractions -> ~20ms per 3B projection!
    Strict per-row monotonic acceptance!
    """
    dev = W_tgt_p.device
    d_out, d_in = W_tgt_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    Q = Q_p.clone()
    Sc_out = Sc.clone()
    Zp_out = Zp.clone()

    # Initial per-row Hessian loss (strict monotonic safeguard)
    D0 = Q - W_tgt_p
    loss_init = (D0 * (D0 @ H_p)).sum(dim=1)

    # Check if d_in is divisible by group_size (true for ALL Qwen2.5-3B layers: 2048, 11008 -> 11008/128=86, 11008/32=344!)
    if d_in % group_size == 0 and n_groups <= 128:
        # EXACT JOINT SOLVE across ALL n_groups simultaneously per row in batched GPU!
        # Let G = n_groups, g = group_size. Reshape H_p -> [G, g, G, g], Qi -> [d_out, G, g]
        G, g = n_groups, group_size
        H_4d = H_p.view(G, g, G, g)
        Qi_3d = Qi_p.view(d_out, G, g)
        # Precompute HW_tgt = W_tgt_p @ H_p -> [d_out, G, g]
        HW_3d = (W_tgt_p @ H_p).view(d_out, G, g)

        # Build batched Gram matrix M_row [d_out, M, M] and RHS r_row [d_out, M]
        # where M = G (symmetric) or 2*G (asymmetric: alpha_0..G-1, z_0..G-1)
        # Process in row chunks of 512 to keep VRAM tiny (< 400 MB)
        chunk_r = 512
        ones_g = torch.ones((1, G, g), device=dev, dtype=torch.float32)
        for r0 in range(0, d_out, chunk_r):
            r1 = min(r0 + chunk_r, d_out)
            rc = r1 - r0
            q_c = Qi_3d[r0:r1]     # [rc, G, g]
            hw_c = HW_3d[r0:r1]    # [rc, G, g]

            # Compute Q_H[r, a, b, j] = sum_i q[r, a, i] * H[a, i, b, j]
            qH = torch.einsum("rai,aibj->rabj", q_c, H_4d)  # [rc, G, G, g]
            M_qq = torch.einsum("rabj,rbj->rab", qH, q_c)   # [rc, G, G]
            rhs_q = (q_c * hw_c).sum(dim=2)                  # [rc, G]

            if not use_offset:
                eye_G = torch.eye(G, device=dev, dtype=torch.float32).unsqueeze(0)
                M_reg = M_qq + 1e-6 * eye_G
                theta = torch.linalg.solve(M_reg, rhs_q.unsqueeze(2)).squeeze(2)  # [rc, G]
                alpha_new = theta.clamp(min=1e-6)
                Q_cand = (alpha_new.unsqueeze(2) * q_c).reshape(rc, d_in)
                zp_new = torch.zeros_like(alpha_new)
            else:
                M_q1 = qH.sum(dim=3)                                    # [rc, G, G]
                M_11 = H_4d.sum(dim=(1, 3)).unsqueeze(0).expand(rc, G, G)
                rhs_1 = hw_c.sum(dim=2)                                 # [rc, G]
                M_full = torch.empty((rc, 2 * G, 2 * G), device=dev, dtype=torch.float32)
                M_full[:, :G, :G] = M_qq
                M_full[:, :G, G:] = M_q1
                M_full[:, G:, :G] = M_q1.transpose(1, 2)
                M_full[:, G:, G:] = M_11
                eye_2G = torch.eye(2 * G, device=dev, dtype=torch.float32).unsqueeze(0)
                M_full = M_full + 1e-6 * eye_2G
                rhs_full = torch.cat([rhs_q, rhs_1], dim=1)
                theta = torch.linalg.solve(M_full, rhs_full.unsqueeze(2)).squeeze(2)
                alpha_new = theta[:, :G].clamp(min=1e-6)
                zp_new = theta[:, G:]
                Q_cand = (zp_new.unsqueeze(2) + alpha_new.unsqueeze(2) * q_c).reshape(rc, d_in)

            # Strict per-row monotonic acceptance
            D_c = Q_cand - W_tgt_p[r0:r1]
            loss_c = (D_c * (D_c @ H_p)).sum(dim=1)
            imp = loss_c < loss_init[r0:r1]
            if imp.any():
                idx_imp = torch.where(imp)[0] + r0
                Q[idx_imp] = Q_cand[imp]
                Sc_out[idx_imp] = alpha_new[imp]
                Zp_out[idx_imp] = zp_new[imp]
                loss_init[idx_imp] = loss_c[imp]
    else:
        # Multi-sweep exact block coordinate Gauss-Seidel (for large G > 128 like g=32 on d_in=11008)
        for _ in range(n_sweeps):
            for g_id in range(n_groups):
                g0 = g_id * group_size
                g1 = min(g0 + group_size, d_in)
                H_BB = H_p[g0:g1, g0:g1]
                D_full = Q - W_tgt_p
                h_rest = D_full @ H_p[:, g0:g1] - (Q[:, g0:g1] - W_tgt_p[:, g0:g1]) @ H_BB
                b_mat = W_tgt_p[:, g0:g1] @ H_BB - h_rest
                q_g = Qi_p[:, g0:g1]
                Hq = q_g @ H_BB
                a11 = (q_g * Hq).sum(dim=1)
                if not use_offset:
                    valid = a11 > 1e-10
                    a_new = torch.where(valid, ((q_g * b_mat).sum(dim=1) / a11.clamp(min=1e-10)).clamp(min=1e-6), Sc_out[:, g_id])
                    cand = a_new.unsqueeze(1) * q_g
                    z_new = Zp_out[:, g_id]
                else:
                    ones = torch.ones((1, g1 - g0), device=dev, dtype=torch.float32)
                    H1 = (ones @ H_BB).squeeze(0)
                    a12 = (q_g * H1.unsqueeze(0)).sum(dim=1)
                    a22 = H1.sum()
                    det = a11 * a22 - a12 * a12
                    r1 = (q_g * b_mat).sum(dim=1)
                    r2 = b_mat.sum(dim=1)
                    valid = det.abs() > 1e-10
                    a_new = (a22 * r1 - a12 * r2) / torch.where(valid, det, torch.ones_like(det))
                    z_new = (-a12 * r1 + a11 * r2) / torch.where(valid, det, torch.ones_like(det))
                    valid = valid & (a_new > 1e-6)
                    cand = z_new.unsqueeze(1) + a_new.unsqueeze(1) * q_g
                d_old = Q[:, g0:g1] - W_tgt_p[:, g0:g1]
                d_new = cand - W_tgt_p[:, g0:g1]
                l_old = (d_old * (d_old @ H_BB)).sum(dim=1) + 2.0 * (d_old * h_rest).sum(dim=1)
                l_new = (d_new * (d_new @ H_BB)).sum(dim=1) + 2.0 * (d_new * h_rest).sum(dim=1)
                imp = valid & (l_new < l_old)
                Q[imp, g0:g1] = cand[imp]
                Sc_out[imp, g_id] = a_new[imp]
                Zp_out[imp, g_id] = z_new[imp]

    return Q, Sc_out, Zp_out


# ======================== JARQ-STYLE CHEAP DISCRETE REFINER (GPU 1-OPT + 2-OPT) ========================

@torch.no_grad()
def jarq_cheap_discrete_refine(
    W_tgt_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    bits: float,
    group_size: int,
    use_offset: bool,
    n_rounds: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    JARQ-style (2026) Strong Plug-in Non-MIQP Competitor:
    Alternates Global Row Scale QP with exact vectorized GPU Coordinate Descent (1-opt) over ALL weights!
    For every column j across all rows simultaneously:
      grad_j = ((Q - W_tgt) @ H)[:, j]
      Trying every candidate integer q in Q_set updates delta_w = (z + alpha*q) - Q[:, j]
      Exact objective change = H_jj * delta_w^2 + 2 * grad_j * delta_w  (O(1) per coordinate!)
    """
    dev = W_tgt_p.device
    d_out, d_in = W_tgt_p.shape
    Q = Q_p.clone()
    Qi = Qi_p.clone()
    Sc_c, Zp_c = Sc.clone(), Zp.clone()
    H_diag = torch.diag(H_p)  # [d_in]
    q_grid_t = torch.tensor(
        [-1.0, 0.0, 1.0] if bits < 2.0 else [0.0, 1.0, 2.0, 3.0],
        device=dev, dtype=torch.float32
    ).unsqueeze(0)  # [1, K]

    for _ in range(n_rounds):
        # 1. Exact Global Row Scale QP
        Q, Sc_c, Zp_c = global_row_scale_qp(W_tgt_p, Q, Qi, Sc_c, Zp_c, H_p, group_size, use_offset)
        # 2. Block-lazy EXACT 1-opt coordinate descent with ZERO CPU-GPU syncs!
        grad_mat = (Q - W_tgt_p) @ H_p  # [d_out, d_in]
        blk_sz = 128
        for b0 in range(0, d_in, blk_sz):
            b1 = min(b0 + blk_sz, d_in)
            nb = b1 - b0
            H_blk = H_p[b0:b1, b0:b1]          # [nb, nb]
            g_blk = grad_mat[:, b0:b1].clone() # [d_out, nb]
            delta_blk = torch.zeros((d_out, nb), device=dev, dtype=torch.float32)

            for loc in range(nb):
                j = b0 + loc
                g_id = j // group_size
                sc_j = Sc_c[:, g_id : g_id + 1]
                zp_j = Zp_c[:, g_id : g_id + 1] if use_offset else 0.0
                h_jj = H_diag[j]
                g_j = g_blk[:, loc : loc + 1]
                q_old = Q[:, j : j + 1]

                # Vectorized exact evaluation over all K grid candidates simultaneously (ZERO syncs!)
                w_cands = zp_j + sc_j * q_grid_t        # [d_out, K]
                dw_all = w_cands - q_old                # [d_out, K]
                d_obj_all = h_jj * (dw_all * dw_all) + 2.0 * g_j * dw_all
                best_d_obj, best_idx = d_obj_all.min(dim=1)  # [d_out]
                imp = best_d_obj < -1e-12
                best_dw = torch.where(imp, dw_all.gather(1, best_idx.unsqueeze(1)).squeeze(1), torch.zeros(d_out, device=dev))
                best_qi = torch.where(imp, q_grid_t[0, best_idx], Qi[:, j])

                Q[:, j] = Q[:, j] + best_dw
                Qi[:, j] = best_qi
                delta_blk[:, loc] = best_dw
                if loc + 1 < nb:
                    g_blk[:, loc + 1 :].add_(best_dw.unsqueeze(1) * H_blk[loc : loc + 1, loc + 1 :])

            # Flush exact block update to remaining columns (b1:) in ONE cuBLAS GEMM!
            if b1 < d_in:
                grad_mat[:, b1:].addmm_(delta_blk, H_p[b0:b1, b1:])

    # Final exact global scale polish
    Q, Sc_c, Zp_c = global_row_scale_qp(W_tgt_p, Q, Qi, Sc_c, Zp_c, H_p, group_size, use_offset)
    return Q, Qi, Sc_c, Zp_c


# ======================== PHASE 3B+3C: POTENTIAL-GAIN JOINT BLOCK-MIQP ========================

@torch.no_grad()
def potential_gain_joint_miqp_refine(
    W_tgt_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    bits: float,
    group_size: int,
    use_offset: bool,
    top_rows: int,
    sub_block_size: int,
    tlim: float,
    executor: ProcessPoolExecutor,
    n_workers: int,
) -> Tuple[torch.Tensor, float, float, Dict]:
    """
    Phase 3B + 3C Upgrade:
      1. First run exact Global Row Scale QP (so MIQP's incremental gain is 100% isolated!).
      2. Rank EVERY (row, group) by EXACT continuous relaxation potential reduction:
           Delta_relax(j, B) = g_{j,B}^T H_{BB}^{-1} g_{j,B},   g_{j,B} = ((Q - W_tgt) H)_{j, B}
      3. Pick the SINGLE BEST group per row, then select the top-K rows (100% budget utilization!).
      4. Within each selected group (e.g. g=32 or g=128), extract the exact sub-block of size `sub_block_size` (16)
         with highest coordinate gradient energy |g_i|^2 / H_ii and solve TRUE JOINT (q, alpha, z) MIQP!
    """
    dev = W_tgt_p.device
    d_out, d_in = W_tgt_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    Q = Q_p.clone()
    Qi = Qi_p.clone()

    D_before = Q - W_tgt_p
    err_before = float(torch.sum(D_before * (D_before @ H_p)).item())

    # Step 1: Exact Global Row Scale QP
    t_ref0 = time.perf_counter()
    Q, Sc_c, Zp_c = global_row_scale_qp(W_tgt_p, Q, Qi, Sc, Zp, H_p, group_size, use_offset)
    t_refit = time.perf_counter() - t_ref0

    D_post_scale = Q - W_tgt_p
    err_post_scale = float(torch.sum(D_post_scale * (D_post_scale @ H_p)).item())

    telemetry = {
        "err_before": err_before,
        "err_post_scale": err_post_scale,
        "err_after": err_post_scale,
        "refit_time_s": t_refit,
        "solver_time_s": 0.0,
        "n_subproblems": 0,
        "n_optimal": 0,
        "n_improved": 0,
        "n_exceptions": 0,
        "n_codes_changed": 0,
        "mean_gap": 0.0,
    }
    if top_rows <= 0 or executor is None:
        return Q, err_before, err_post_scale, telemetry

    # Step 2: Compute EXACT continuous-relaxation potential gain Delta_relax = g_B^T H_BB^{-1} g_B
    G_grad = D_post_scale @ H_p  # [d_out, d_in]
    H_diag = torch.diag(H_p).clamp(min=1e-12)
    potential_scores = torch.zeros((d_out, n_groups), device=dev, dtype=torch.float32)

    for g_id in range(n_groups):
        g0 = g_id * group_size
        g1 = min(g0 + group_size, d_in)
        H_BB = H_p[g0:g1, g0:g1]
        g_B = G_grad[:, g0:g1]  # [d_out, g]
        try:
            L_BB = torch.linalg.cholesky(H_BB + 1e-7 * torch.eye(g1 - g0, device=dev))
            sol = torch.cholesky_solve(g_B.t(), L_BB).t()
            potential_scores[:, g_id] = (g_B * sol).sum(dim=1)
        except RuntimeError:
            potential_scores[:, g_id] = (g_B.pow(2) / H_diag[g0:g1].unsqueeze(0)).sum(dim=1)

    # Pick BEST group per row FIRST, then pick top-K rows (guarantees 100% distinct rows & full budget!)
    best_grp_per_row = potential_scores.argmax(dim=1)  # [d_out]
    best_val_per_row = potential_scores.max(dim=1).values
    k_rows = min(top_rows, d_out)
    sel_rows = torch.topk(best_val_per_row, k=k_rows).indices.cpu().numpy()
    sel_grps = best_grp_per_row[sel_rows].cpu().numpy()

    # Transfer minimal data to CPU for parallel Gurobi pool
    uniq_t = torch.tensor(sel_rows, dtype=torch.long, device=dev)
    G_sel = G_grad[uniq_t].cpu().numpy().astype(np.float64)
    W_sel = W_tgt_p[uniq_t].cpu().numpy().astype(np.float64)
    Q_sel = Q[uniq_t].cpu().numpy().astype(np.float64)
    Qi_sel = Qi[uniq_t].cpu().numpy().astype(np.float64)
    Sc_sel = Sc_c[uniq_t].cpu().numpy().astype(np.float64)
    Zp_sel = Zp_c[uniq_t].cpu().numpy().astype(np.float64)
    H_cpu = H_p.cpu().numpy().astype(np.float64)
    H_diag_cpu = np.maximum(np.diag(H_cpu), 1e-12)

    tasks = []
    for idx_l, (r_i, g_i) in enumerate(zip(sel_rows, sel_grps)):
        r_i, g_i = int(r_i), int(g_i)
        g0 = g_i * group_size
        g1 = min(g0 + group_size, d_in)
        g_len = g1 - g0

        if g_len <= sub_block_size:
            sub_local = np.arange(g_len, dtype=np.int64)
        else:
            # Select top `sub_block_size` highest-gradient-energy coordinates inside this group
            coord_scores = (G_sel[idx_l, g0:g1] ** 2) / H_diag_cpu[g0:g1]
            sub_local = np.sort(np.argsort(coord_scores)[::-1][:sub_block_size])

        H_BB = H_cpu[g0:g1, g0:g1]
        d_grp = Q_sel[idx_l, g0:g1] - W_sel[idx_l, g0:g1]
        # Exact cross-column interaction with ALL columns outside group B!
        h_out_B = G_sel[idx_l, g0:g1] - H_BB @ d_grp

        tasks.append((
            r_i, g_i, g0, g1, sub_local, H_BB, h_out_B, W_sel[idx_l, g0:g1],
            Qi_sel[idx_l, g0:g1], float(Sc_sel[idx_l, g_i]), float(Zp_sel[idx_l, g_i]),
            bits, use_offset, tlim
        ))

    t_sol0 = time.perf_counter()
    chunk_sz = max(1, (len(tasks) + n_workers - 1) // n_workers)
    chunks = [tasks[i : i + chunk_sz] for i in range(0, len(tasks), chunk_sz)]
    gaps = []
    for res_chunk in executor.map(_solve_joint_block_miqp_batch, chunks):
        for (r_i, g_i, g0, g1, best_w_grp, best_q_grp, best_a, best_z, gain, status, sol_cnt, gap, n_chg, _el, exc) in res_chunk:
            telemetry["n_subproblems"] += 1
            if exc:
                telemetry["n_exceptions"] += 1
            if status == GRB.OPTIMAL:
                telemetry["n_optimal"] += 1
            if sol_cnt > 0:
                gaps.append(gap)
            if gain > 1e-12:
                # Whole-group coupled update: ZERO mismatch between (alpha, z) and ALL g weights in group!
                Q[r_i, g0:g1] = torch.from_numpy(best_w_grp).to(dev)
                Qi[r_i, g0:g1] = torch.from_numpy(best_q_grp).to(dev)
                Sc_c[r_i, g_i] = best_a
                Zp_c[r_i, g_i] = best_z
                telemetry["n_improved"] += 1
                telemetry["n_codes_changed"] += n_chg

    telemetry["solver_time_s"] = time.perf_counter() - t_sol0
    telemetry["mean_gap"] = float(np.mean(gaps)) if gaps else 0.0

    # Final Global Row Scale QP polish after discrete updates
    Q, Sc_c, Zp_c = global_row_scale_qp(W_tgt_p, Q, Qi, Sc_c, Zp_c, H_p, group_size, use_offset)
    D_after = Q - W_tgt_p
    err_after = float(torch.sum(D_after * (D_after @ H_p)).item())
    telemetry["err_after"] = err_after
    return Q, err_before, err_after, telemetry


# ======================== END-TO-END EXPERIMENT RUNNER ========================

@torch.no_grad()
def run_quant_v2(
    model_id: str,
    bits: float,
    init_mode: str,   # "gptq_strong", "gptaq_official", "pt2llm_full"
    refine_mode: str, # "none", "global_scale", "jarq_cd", "joint_miqp", "jarq_plus_miqp"
    calib_ids: torch.Tensor,
    wt2_chunks: torch.Tensor,
    c4_chunks: Optional[torch.Tensor],
    group_size: int = 32,
    top_rows: int = 300,
    sub_block_size: int = 12,
    tlim: float = 0.025,
    n_workers: int = 16,
    zeroshot_tasks: Optional[Dict] = None,
    tok=None,
) -> Dict:
    tag = f"{init_mode}+{refine_mode} ({bits}b, g={group_size})"
    print(f"\n>>> EXP 1 V2: {tag} on {model_id}")
    t_start = time.time()
    model = load_model_cpu(model_id)
    dev = torch.device("cuda")
    n_calib, seqlen = calib_ids.shape
    use_asym_cal = (init_mode == "gptaq_official")
    use_offset = (bits >= 2.0) or (init_mode == "pt2llm_full")

    model.model.embed_tokens.to(dev)
    inps_q = model.model.embed_tokens(calib_ids.to(dev)).cpu()
    inps_fp = inps_q.clone() if use_asym_cal else None
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(inps_q[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) if refine_mode in ("joint_miqp", "jarq_plus_miqp") else None
    agg_tel = {
        "err_before": 0.0, "err_post_scale": 0.0, "err_after": 0.0,
        "refit_time_s": 0.0, "solver_time_s": 0.0,
        "n_subproblems": 0, "n_optimal": 0, "n_improved": 0,
        "n_exceptions": 0, "n_codes_changed": 0, "gaps": [],
    }
    bs = 4
    n_layers = len(model.model.layers)

    try:
        for l_idx, layer in enumerate(model.model.layers):
            layer.to(dev)
            sublayers = get_linear_sublayers(layer)

            # Collect clean FP activations if official GPTAQ
            fp_inputs = {}
            outs_fp = None
            if use_asym_cal:
                outs_fp = torch.empty_like(inps_fp)
                fp_bufs = {nm: [] for nm in sublayers}

                def make_fp_hk(nm):
                    def _h(_m, inp, _o):
                        fp_bufs[nm].append(inp[0].detach().half().reshape(-1, inp[0].shape[-1]).cpu())
                    return _h

                hks = [mod.register_forward_hook(make_fp_hk(nm)) for nm, mod in sublayers.items()]
                for s in range(0, n_calib, bs):
                    e = min(s + bs, n_calib)
                    outs_fp[s:e] = run_decoder_layer(layer, inps_fp[s:e].to(dev), pos_ids, cos_sin).cpu()
                for hk in hks:
                    hk.remove()
                for nm in sublayers:
                    fp_inputs[nm] = torch.cat(fp_bufs[nm], dim=0)
                del fp_bufs

            # Collect H_q = (2/T) X_q^T X_q and official GPTAQ dXXT = (2/T) (X_fp - X_q)^T X_q
            H_map = {nm: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=dev)
                     for nm, mod in sublayers.items()}
            dXXT_map = {nm: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=dev)
                        for nm, mod in sublayers.items()} if use_asym_cal else None
            counts = {nm: 0 for nm in sublayers}
            offsets = {nm: 0 for nm in sublayers}

            def make_q_hk(nm):
                def _h(_m, inp, _o):
                    xq = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    nt = xq.shape[0]
                    H_map[nm].addmm_(xq.t(), xq, beta=1.0, alpha=2.0)
                    if use_asym_cal:
                        off = offsets[nm]
                        xfp = fp_inputs[nm][off : off + nt].to(dev, dtype=torch.float32)
                        dx = xfp - xq
                        dXXT_map[nm].addmm_(dx.t(), xq, beta=1.0, alpha=2.0)
                        offsets[nm] = off + nt
                    counts[nm] += nt
                return _h

            hks = [mod.register_forward_hook(make_q_hk(nm)) for nm, mod in sublayers.items()]
            for s in range(0, n_calib, bs):
                e = min(s + bs, n_calib)
                _ = run_decoder_layer(layer, inps_q[s:e].to(dev), pos_ids, cos_sin)
            for hk in hks:
                hk.remove()
            if use_asym_cal:
                del fp_inputs

            for nm, mod in sublayers.items():
                H = H_map[nm] / max(1, counts[nm])
                dXXT = (dXXT_map[nm] / max(1, counts[nm])) if use_asym_cal else None
                W0 = mod.weight.data

                # 1. Faithful OBS Initializer (returns permuted Q, Qi, Sc, Zp + perm/invperm)
                Q_p, Qi_p, Sc, Zp, perm, invperm = quantize_obs_matrix(
                    W0, H, bits, init_mode, dXXT_in=dXXT, group_size=group_size
                )

                # Build exact damped permuted Hessian & target for refinement
                H_p = H[perm][:, perm].clone()
                d_in = H_p.shape[0]
                idx_d = torch.arange(d_in, device=dev)
                H_p[idx_d, idx_d] += 0.01 * torch.mean(torch.diag(H_p))
                W_tgt_p = W0.float()[:, perm]
                # For official GPTAQ, include asymmetric cross-term target:
                # min_W ||X_q W^T - X_fp W0^T||^2 <=> W_tgt = W0 + 0.25 * (W0 @ dXXT @ H_p^{-1})
                if use_asym_cal and dXXT is not None:
                    try:
                        L_c = torch.linalg.cholesky(H_p)
                        dXXT_p = dXXT[perm][:, perm]
                        dW_T = torch.cholesky_solve(dXXT_p.t() @ W_tgt_p.t(), L_c)
                        W_tgt_p = W_tgt_p + 0.25 * dW_T.t()
                    except RuntimeError:
                        pass

                if refine_mode == "none":
                    Q_final_p = Q_p
                elif refine_mode == "global_scale":
                    D0 = Q_p - W_tgt_p
                    eb = float(torch.sum(D0 * (D0 @ H_p)).item())
                    t_r0 = time.perf_counter()
                    Q_final_p, _, _ = global_row_scale_qp(W_tgt_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, use_offset)
                    agg_tel["refit_time_s"] += time.perf_counter() - t_r0
                    D1 = Q_final_p - W_tgt_p
                    ea = float(torch.sum(D1 * (D1 @ H_p)).item())
                    agg_tel["err_before"] += eb
                    agg_tel["err_post_scale"] += ea
                    agg_tel["err_after"] += ea
                elif refine_mode == "jarq_cd":
                    D0 = Q_p - W_tgt_p
                    eb = float(torch.sum(D0 * (D0 @ H_p)).item())
                    t_r0 = time.perf_counter()
                    Q_final_p, _, _, _ = jarq_cheap_discrete_refine(
                        W_tgt_p, Q_p, Qi_p, Sc, Zp, H_p, bits, group_size, use_offset, n_rounds=2
                    )
                    agg_tel["refit_time_s"] += time.perf_counter() - t_r0
                    D1 = Q_final_p - W_tgt_p
                    ea = float(torch.sum(D1 * (D1 @ H_p)).item())
                    agg_tel["err_before"] += eb
                    agg_tel["err_after"] += ea
                elif refine_mode in ("joint_miqp", "jarq_plus_miqp"):
                    D_raw = Q_p - W_tgt_p
                    eb_raw = float(torch.sum(D_raw * (D_raw @ H_p)).item())
                    if refine_mode == "jarq_plus_miqp":
                        t_j0 = time.perf_counter()
                        Q_p, Qi_p, Sc, Zp = jarq_cheap_discrete_refine(
                            W_tgt_p, Q_p, Qi_p, Sc, Zp, H_p, bits, group_size, use_offset, n_rounds=2
                        )
                        agg_tel["refit_time_s"] += time.perf_counter() - t_j0
                    tr = top_rows if ("down_proj" in nm or "o_proj" in nm or "v_proj" in nm) else (top_rows // 2)
                    Q_final_p, eb_pre_miqp, ea, tel = potential_gain_joint_miqp_refine(
                        W_tgt_p, Q_p, Qi_p, Sc, Zp, H_p, bits, group_size, use_offset,
                        tr, sub_block_size, tlim, executor, n_workers
                    )
                    agg_tel["err_before"] += eb_raw
                    agg_tel["err_post_scale"] += tel["err_post_scale"]
                    agg_tel["err_after"] += ea
                    for k in ("refit_time_s", "solver_time_s",
                              "n_subproblems", "n_optimal", "n_improved", "n_exceptions", "n_codes_changed"):
                        agg_tel[k] += tel[k]
                    if tel["n_subproblems"] > 0:
                        agg_tel["gaps"].append(tel["mean_gap"])
                else:
                    raise ValueError(refine_mode)

                # Unpermute back to original column order and copy to BF16 weight
                Q_final = Q_final_p[:, invperm]
                mod.weight.data.copy_(Q_final.to(W0.dtype))
                del H, H_p, Q_p, Qi_p, Q_final_p, Q_final

            del H_map
            if dXXT_map is not None:
                del dXXT_map
            torch.cuda.empty_cache()

            outs_q = torch.empty_like(inps_q)
            for s in range(0, n_calib, bs):
                e = min(s + bs, n_calib)
                outs_q[s:e] = run_decoder_layer(layer, inps_q[s:e].to(dev), pos_ids, cos_sin).cpu()
            inps_q = outs_q
            if use_asym_cal:
                inps_fp = outs_fp
            layer.to("cpu")
            torch.cuda.empty_cache()

            if (l_idx + 1) % 12 == 0 or l_idx == n_layers - 1:
                print(f"  Layer {l_idx+1:2d}/{n_layers} ({time.time()-t_start:.1f}s)")
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    comp_time = time.time() - t_start
    del inps_q, inps_fp, cos_sin
    gc.collect()
    torch.cuda.empty_cache()

    ppl_wt2, nlls_wt2 = eval_ppl_direct(model, wt2_chunks)
    ppl_c4, nlls_c4 = eval_ppl_direct(model, c4_chunks) if c4_chunks is not None else (None, None)
    zeroshot_res = None
    if zeroshot_tasks is not None and tok is not None:
        from eval_zeroshot import evaluate_zeroshot_suite
        zeroshot_res = evaluate_zeroshot_suite(model, tok, zeroshot_tasks)

    eff_bits = compute_effective_bits(1.585 if bits < 2.0 else 2.0, group_size, 2 if use_offset else 1)
    hess_red = 100.0 * (1.0 - agg_tel["err_after"] / agg_tel["err_before"]) if agg_tel["err_before"] > 0 else 0.0
    opt_rate = 100.0 * agg_tel["n_optimal"] / max(1, agg_tel["n_subproblems"])
    zs_str = f" | ZS_avg={zeroshot_res['avg_zeroshot']:.2f}%" if zeroshot_res is not None else ""
    print(
        f"  => [{tag}] WT2={ppl_wt2:.4f}"
        + (f" | C4={ppl_c4:.4f}" if ppl_c4 is not None else "")
        + zs_str
        + f" | eff_bits={eff_bits:.3f} | Time={comp_time:.1f}s | HessRed={hess_red:.2f}%"
        + (f" | MIQP opt={opt_rate:.1f}% ({agg_tel['n_optimal']}/{agg_tel['n_subproblems']}), chg={agg_tel['n_codes_changed']}, exc={agg_tel['n_exceptions']}"
           if agg_tel["n_subproblems"] > 0 else "")
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "bits": bits,
        "group_size": group_size,
        "eff_bits": eff_bits,
        "init_mode": init_mode,
        "refine_mode": refine_mode,
        "ppl_wt2": ppl_wt2,
        "nlls_wt2": nlls_wt2.tolist(),
        "ppl_c4": ppl_c4,
        "nlls_c4": nlls_c4.tolist() if nlls_c4 is not None else None,
        "zeroshot": zeroshot_res,
        "time_total_s": comp_time,
        "hess_red_pct": hess_red,
        "telemetry": {
            "refit_time_s": agg_tel["refit_time_s"],
            "solver_time_s": agg_tel["solver_time_s"],
            "n_subproblems": agg_tel["n_subproblems"],
            "n_optimal": agg_tel["n_optimal"],
            "n_improved": agg_tel["n_improved"],
            "n_exceptions": agg_tel["n_exceptions"],
            "n_codes_changed": agg_tel["n_codes_changed"],
            "opt_rate_pct": opt_rate,
            "mean_gap": float(np.mean(agg_tel["gaps"])) if agg_tel["gaps"] else 0.0,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=MODEL_ID)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--top-rows", type=int, default=300)
    parser.add_argument("--sub-block", type=int, default=32)
    parser.add_argument("--tlim", type=float, default=0.03)
    parser.add_argument("--out", type=str, default="/home/kaiky/ann-ip/llm_mip/results_exp1_v2.json")
    args = parser.parse_args()

    tok, calib_ids, wt2_chunks = load_tokenizer_and_wikitext2(
        args.model, n_calib=args.n_calib, calib_seqlen=512, eval_seqlen=1024, max_eval_chunks=0
    )
    print(f"Loaded FULL WikiText-2 test: {wt2_chunks.shape[0]} chunks x {wt2_chunks.shape[1]} tokens")
    c4_chunks = load_c4_eval_chunks(tok, eval_seqlen=1024, n_chunks=128)
    if c4_chunks is not None:
        print(f"Loaded C4 validation: {c4_chunks.shape[0]} chunks x {c4_chunks.shape[1]} tokens")

    # Dense reference
    dense_m = load_model_cpu(args.model)
    ppl_d_wt2, nlls_d_wt2 = eval_ppl_direct(dense_m, wt2_chunks)
    ppl_d_c4, _ = eval_ppl_direct(dense_m, c4_chunks) if c4_chunks is not None else (None, None)
    print(f"  => [Dense BF16] WT2={ppl_d_wt2:.4f}" + (f" | C4={ppl_d_c4:.4f}" if ppl_d_c4 else ""))
    del dense_m; gc.collect(); torch.cuda.empty_cache()

    out_path = Path(args.out)
    summary = {
        "model": args.model,
        "n_wt2_chunks": int(wt2_chunks.shape[0]),
        "n_c4_chunks": int(c4_chunks.shape[0]) if c4_chunks is not None else 0,
        "group_size": args.group_size,
        "dense_wt2": ppl_d_wt2,
        "dense_c4": ppl_d_c4,
        "runs": {},
        "significance": {},
    }

    # Astra Decisive Ablation Matrix #1, #2, #3 (ALL official-grade initializers x ALL refiners!)
    plan = [
        # 2.0-bit: Official GPTAQ -> GlobalScaleQP -> JARQ-CD -> JointBlockMIQP -> JARQ+JointMIQP
        (2.0, "gptq_strong",    "none"),
        (2.0, "gptq_strong",    "global_scale"),
        (2.0, "gptq_strong",    "jarq_cd"),
        (2.0, "gptq_strong",    "jarq_plus_miqp"),
        (2.0, "gptaq_official", "none"),
        (2.0, "gptaq_official", "global_scale"),
        (2.0, "gptaq_official", "jarq_cd"),
        (2.0, "gptaq_official", "joint_miqp"),
        (2.0, "gptaq_official", "jarq_plus_miqp"),
        # 1.58-bit Ternary: Full PT2-LLM (SSR+ITF+AGA) -> GlobalScaleQP -> JARQ-CD -> JointBlockMIQP -> JARQ+JointMIQP
        (1.58, "pt2llm_full",   "none"),
        (1.58, "pt2llm_full",   "global_scale"),
        (1.58, "pt2llm_full",   "jarq_cd"),
        (1.58, "pt2llm_full",   "joint_miqp"),
        (1.58, "pt2llm_full",   "jarq_plus_miqp"),
    ]

    for bits, imode, rmode in plan:
        key = f"{bits}b_{imode}_{rmode}"
        res = run_quant_v2(
            args.model, bits, imode, rmode, calib_ids, wt2_chunks, c4_chunks,
            group_size=args.group_size, top_rows=args.top_rows, sub_block_size=args.sub_block, tlim=args.tlim
        )
        summary["runs"][key] = res
        out_path.write_text(json.dumps(summary, indent=2))

    # Pairwise moving-block bootstrap significance tables
    for bits, imode in [(2.0, "gptq_strong"), (2.0, "gptaq_official"), (1.58, "pt2llm_full")]:
        k_none = f"{bits}b_{imode}_none"
        k_gsc = f"{bits}b_{imode}_global_scale"
        k_jarq = f"{bits}b_{imode}_jarq_cd"
        k_jmiqp = f"{bits}b_{imode}_jarq_plus_miqp"
        comps = [
            paired_nll_significance(f"{imode}+GlobalScale", summary["runs"][k_gsc]["nlls_wt2"], f"{imode}", summary["runs"][k_none]["nlls_wt2"]),
            paired_nll_significance(f"{imode}+JARQ-CD", summary["runs"][k_jarq]["nlls_wt2"], f"{imode}+GlobalScale", summary["runs"][k_gsc]["nlls_wt2"]),
            paired_nll_significance(f"{imode}+JARQ+JointMIQP", summary["runs"][k_jmiqp]["nlls_wt2"], f"{imode}", summary["runs"][k_none]["nlls_wt2"]),
            paired_nll_significance(f"{imode}+JARQ+JointMIQP", summary["runs"][k_jmiqp]["nlls_wt2"], f"{imode}+GlobalScale", summary["runs"][k_gsc]["nlls_wt2"]),
            paired_nll_significance(f"{imode}+JARQ+JointMIQP", summary["runs"][k_jmiqp]["nlls_wt2"], f"{imode}+JARQ-CD", summary["runs"][k_jarq]["nlls_wt2"]),
        ]
        k_solo = f"{bits}b_{imode}_joint_miqp"
        if k_solo in summary["runs"]:
            comps.append(paired_nll_significance(f"{imode}+JointMIQP", summary["runs"][k_solo]["nlls_wt2"], f"{imode}+GlobalScale", summary["runs"][k_gsc]["nlls_wt2"]))
        print_significance_table(f"EXP 1 V2 ({bits}b {imode}) — FULL WikiText-2 ({wt2_chunks.shape[0]} chunks)", comps)
        summary["significance"][f"{bits}b_{imode}"] = comps

    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete EXP 1 V2 results to {out_path}")


if __name__ == "__main__":
    main()
