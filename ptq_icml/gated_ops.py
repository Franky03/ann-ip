"""
Phase 2 Core Algorithms — Directional t-Gated Joint Refinement (ICML 2027, Direction A):

  Mathematical Core:
    Partition calibration sequences into M disjoint folds with Hessians H^{(1)}, ..., H^{(M)}
    (mean H = (1/M) sum_m H^{(m)}). For any candidate discrete move Delta w_B = w'_B - w_B
    (single-code, 1-opt + analytical (alpha,z), GPU 2-opt + analytical (alpha,z), or Gurobi
    Whole-Group Coupled Joint-MIQP), the EXACT per-fold loss reduction is:
      delta_m = E^{(m)}(w) - E^{(m)}(w') = -2 <g^{(m)}_{j,B}, Delta w_B> - Delta w_B^T H^{(m)}_{BB} Delta w_B.

    Directional Student-t / Empirical-Bernstein Acceptance Gate:
      mean_d = (1/M) sum_m delta_m
      se_d   = sqrt( (1 / (M*(M-1))) * sum_m (delta_m - mean_d)^2 )
      t_stat = mean_d / (se_d + eps)
      ACCEPT iff  mean_d > 0  AND  t_stat >= tau!

    Key GPU engineering insight:
      On RTX 5090 (32 GB), all M=8 fold Hessians H^{(m)} fit directly in VRAM (<= 3.8 GB even
      for down_proj d_in=11008!), and inside each group B, updating fold sufficient statistics
      for 1-opt & 2-opt with exact analytical (alpha, z) elimination costs only O(M) scalar ops!

  Also supports exact Asymmetric Teacher-Aligned Target (optional `teacher_alpha > 0`):
    min_Q || X_q Q^T - X_fp W^T ||_F^2  <=>  W_tgt = W + alpha_t * W (X_fp - X_q)^T X_q H_q^{-1}
    where alpha_t = 0.0 is standard symmetric reconstruction and alpha_t in (0, 1] corrects
    upstream quantization drift without changing the quadratic Hessian structure.
"""

import gc
import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import get_linear_sublayers, get_sequential_sublayer_groups
from .metrics import run_decoder_layer
from .quant_ops import (
    _solve_joint_miqp_batch,
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    eval_hessian_loss,
    global_scale_qp,
    init_gurobi_worker,
    select_top_k_groups,
    strong_gptq,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ======================== 1. DIRECTIONAL t-GATED 1-OPT CD (PURE GPU) ========================

@torch.no_grad()
def t_gated_cd(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    H_folds_p: torch.Tensor,  # [M, d_in, d_in] float32 on GPU!
    bits: int = 2,
    group_size: int = 128,
    tau: float = 2.0,
    use_offset: bool = True,
    max_rounds: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    GPU-vectorized 1-opt Coordinate Descent gated by exact M-fold directional t-statistic:
      For EVERY weight coordinate j across ALL d_out rows and K=2^bits candidates:
        delta_m = -2 * g_fold[m, :, j] * dw - H_fold_diag[m, j] * dw^2
        t_stat  = mean_m(delta_m) / (std_m(delta_m)/sqrt(M) + 1e-12)
      Accepts best candidate iff mean_d > 1e-9 AND t_stat >= tau!
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    M = int(H_folds_p.shape[0])
    inv_sqrt_M = 1.0 / math.sqrt(float(M))

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    W32 = W_p.to(torch.float32)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    # Precompute fold diagonals [M, d_in]
    H_fold_diag = torch.diagonal(H_folds_p, dim1=1, dim2=2)  # [M, d_in]
    q_grid = torch.arange(1 << bits, device=dev, dtype=torch.float32).unsqueeze(0)  # [1, K]

    total_accepted = 0
    total_rejected_by_gate = 0
    rounds_run = 0

    for rd in range(max_rounds):
        rounds_run = rd + 1
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
        Q32 = Q.to(torch.float32)
        Qi32 = Qi.to(torch.float32)
        Sc32 = Sc_c.to(torch.float32)
        Zp32 = Zp_c.to(torch.float32)

        # Compute exact M fold gradients [M, d_out, d_in]
        D32 = Q32 - W32
        grad_folds = torch.einsum("ri,mij->mrj", D32, H_folds_p)  # [M, d_out, d_in]

        blk_sz = 128
        rd_acc = 0
        rd_rej = 0

        for b0 in range(0, d_in, blk_sz):
            b1 = min(b0 + blk_sz, d_in)
            nb = b1 - b0
            Hf_blk = H_folds_p[:, b0:b1, b0:b1]          # [M, nb, nb]
            gf_blk = grad_folds[:, :, b0:b1].clone()     # [M, d_out, nb]
            delta_blk = torch.zeros((d_out, nb), device=dev, dtype=torch.float32)

            for loc in range(nb):
                j = b0 + loc
                g_id = j // group_size
                sc_j = Sc32[:, g_id : g_id + 1]
                zp_j = Zp32[:, g_id : g_id + 1]
                q_old = Q32[:, j : j + 1]

                w_cands = zp_j + sc_j * q_grid           # [d_out, K]
                dw_all = w_cands - q_old                 # [d_out, K]
                dw2_all = dw_all * dw_all                # [d_out, K]

                # Exact gain on all M folds simultaneously: [M, d_out, K]
                gf_j = gf_blk[:, :, loc : loc + 1]       # [M, d_out, 1]
                hd_j = H_fold_diag[:, j].view(M, 1, 1)   # [M, 1, 1]
                gains_m = -2.0 * gf_j * dw_all.unsqueeze(0) - hd_j * dw2_all.unsqueeze(0)

                mean_gain = gains_m.mean(dim=0)          # [d_out, K]
                # Pick candidate maximizing mean gain (same as minimizing mean damped loss)
                best_gain, best_idx = mean_gain.max(dim=1)  # [d_out]

                # Check gate ONLY on rows that strictly improve mean calibration objective
                cand_imp = best_gain > 1e-9
                if cand_imp.any():
                    # Gather fold gains for best candidate: [M, d_out]
                    idx_g = best_idx.view(1, d_out, 1).expand(M, d_out, 1)
                    best_gm = gains_m.gather(2, idx_g).squeeze(2)  # [M, d_out]
                    std_gm = best_gm.std(dim=0, unbiased=True)     # [d_out]
                    se_gm = std_gm * inv_sqrt_M
                    t_val = best_gain / (se_gm + 1e-12)

                    if tau > -1e8:
                        pass_gate = cand_imp & (t_val >= tau)
                    else:
                        pass_gate = cand_imp

                    best_qi_cand = q_grid[0, best_idx]
                    real_change = best_qi_cand != Qi32[:, j]
                    rd_acc += int((pass_gate & real_change).sum().item())
                    rd_rej += int((cand_imp & (~pass_gate) & real_change).sum().item())

                    best_dw = torch.where(
                        pass_gate,
                        dw_all.gather(1, best_idx.unsqueeze(1)).squeeze(1),
                        torch.zeros(d_out, device=dev, dtype=torch.float32),
                    )
                    Q32[:, j] += best_dw
                    Qi32[:, j] = torch.where(pass_gate, best_qi_cand, Qi32[:, j])
                    delta_blk[:, loc] = best_dw
                    if loc + 1 < nb:
                        # Update ALL M fold gradients inside block
                        gf_blk[:, :, loc + 1 :] += best_dw.view(1, d_out, 1) * Hf_blk[:, loc : loc + 1, loc + 1 :]

            # Flush block update to remaining columns for ALL M folds in M GEMMs
            if b1 < d_in:
                for m_idx in range(M):
                    grad_folds[m_idx, :, b1:].addmm_(delta_blk, H_folds_p[m_idx, b0:b1, b1:])

        Q = Q32.to(torch.float64)
        Qi = Qi32.to(torch.float64)
        total_accepted += rd_acc
        total_rejected_by_gate += rd_rej
        if rd_acc == 0:
            break

    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
    return Q, Qi, Sc_c, Zp_c, {
        "tau": tau,
        "rounds_run": rounds_run,
        "accepted_flips": total_accepted,
        "rejected_by_gate": total_rejected_by_gate,
        "accept_rate": float(total_accepted / max(1, total_accepted + total_rejected_by_gate)),
    }


# ======================== 2. DIRECTIONAL t-GATED JOINTQ-AFFINE (PURE GPU, O(M) SCALAR) ========================

@torch.no_grad()
def t_gated_jointq_affine(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    H_folds_p: torch.Tensor,  # [M, d_in, d_in] float32 on GPU!
    bits: int = 2,
    group_size: int = 128,
    tau: float = 2.0,
    n_rounds: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    GPU-vectorized JointQ-Affine (1-opt with exact analytical (alpha, z) elimination)
    coupled with our EXACT O(M) scalar M-fold Directional Student-t Gate!

    For EVERY candidate single-coordinate move (q'_k, alpha*, z*) inside group B:
      - Mean optimal (alpha*, z*) is solved in closed form on mean Hessian H_BB;
      - Exact fold-m objective drop delta_m = J^{(m)}_cur - J^{(m)}_new is evaluated
        simultaneously across all M folds in O(M) scalar arithmetic (NO matvecs!);
      - Move is accepted iff mean_d > 1e-8 AND t_stat = mean_d / (se_d + 1e-12) >= tau!
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    M = int(H_folds_p.shape[0])
    inv_sqrt_M = 1.0 / math.sqrt(float(M))
    n_groups = (d_in + group_size - 1) // group_size
    q_grid = torch.arange(1 << bits, device=dev, dtype=torch.float32).unsqueeze(0)  # [1, K]

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    W32 = W_p.to(torch.float32)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    H32 = H_p.to(torch.float32)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    total_accepted = 0
    total_rejected_by_gate = 0

    for rd in range(n_rounds):
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=True)
        Q32 = Q.to(torch.float32)
        Qi32 = Qi.to(torch.float32)
        Sc32 = Sc_c.to(torch.float32)
        Zp32 = Zp_c.to(torch.float32)

        # Maintain exact mean gradient [d_out, d_in] AND M fold gradients [M, d_out, d_in]
        D32 = Q32 - W32
        grad_mean = D32 @ H32
        grad_folds = torch.einsum("ri,mij->mrj", D32, H_folds_p)  # [M, d_out, d_in]

        rd_acc = 0
        rd_rej = 0

        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            g = g1 - g0

            # Mean block stats
            H_BB = H32[g0:g1, g0:g1]
            H_diag = torch.diag(H_BB)
            H1 = H_BB.sum(dim=1)
            s11 = float(H1.sum().item())

            Q_B_old = Q32[:, g0:g1].clone()
            d_B_old = Q_B_old - W32[:, g0:g1]
            q_B = Qi32[:, g0:g1].clone()

            h_rest = grad_mean[:, g0:g1] - d_B_old @ H_BB
            r_B = W32[:, g0:g1] @ H_BB - h_rest
            Hq = q_B @ H_BB
            sqq = (q_B * Hq).sum(dim=1)
            sq1 = (q_B * H1.unsqueeze(0)).sum(dim=1)
            tq = (q_B * r_B).sum(dim=1)
            t1 = r_B.sum(dim=1)

            # Fold block stats: Hf_BB [M, g, g]
            Hf_BB = H_folds_p[:, g0:g1, g0:g1]                         # [M, g, g]
            Hf_diag = torch.diagonal(Hf_BB, dim1=1, dim2=2)            # [M, g]
            Hf1 = Hf_BB.sum(dim=2)                                     # [M, g]
            sf11 = Hf1.sum(dim=1)                                      # [M]

            # Per-fold h_rest_f and r_Bf: [M, d_out, g]
            dB_Hf = torch.einsum("ri,mij->mrj", d_B_old, Hf_BB)
            h_rest_f = grad_folds[:, :, g0:g1] - dB_Hf
            r_Bf = torch.einsum("ri,mij->mrj", W32[:, g0:g1], Hf_BB) - h_rest_f

            Hfq = torch.einsum("ri,mij->mrj", q_B, Hf_BB)              # [M, d_out, g]
            sfqq = (q_B.unsqueeze(0) * Hfq).sum(dim=2)                 # [M, d_out]
            sfq1 = (q_B.unsqueeze(0) * Hf1.unsqueeze(1)).sum(dim=2)    # [M, d_out]
            tfq = (q_B.unsqueeze(0) * r_Bf).sum(dim=2)                 # [M, d_out]
            tf1 = r_Bf.sum(dim=2)                                      # [M, d_out]

            alpha_cur = Sc32[:, g_id].clone()
            z_cur = Zp32[:, g_id].clone()

            J_cur = (
                (alpha_cur * alpha_cur) * sqq
                + 2.0 * alpha_cur * z_cur * sq1
                + (z_cur * z_cur) * s11
                - 2.0 * alpha_cur * tq
                - 2.0 * z_cur * t1
            )
            Jf_cur = (
                (alpha_cur * alpha_cur).unsqueeze(0) * sfqq
                + 2.0 * (alpha_cur * z_cur).unsqueeze(0) * sfq1
                + (z_cur * z_cur).unsqueeze(0) * sf11.unsqueeze(1)
                - 2.0 * alpha_cur.unsqueeze(0) * tfq
                - 2.0 * z_cur.unsqueeze(0) * tf1
            )  # [M, d_out]

            for k in range(g):
                delta = q_grid - q_B[:, k : k + 1]  # [d_out, K]
                sqq_n = sqq.unsqueeze(1) + 2.0 * delta * Hq[:, k : k + 1] + (delta * delta) * H_diag[k]
                sq1_n = sq1.unsqueeze(1) + delta * H1[k]
                tq_n = tq.unsqueeze(1) + delta * r_B[:, k : k + 1]

                det = sqq_n * s11 - sq1_n * sq1_n
                ok = det > 1e-10
                det_s = torch.where(ok, det, torch.ones_like(det))
                a_opt = (s11 * tq_n - sq1_n * t1.unsqueeze(1)) / det_s
                z_opt = (-sq1_n * tq_n + sqq_n * t1.unsqueeze(1)) / det_s
                bad = (~ok) | (a_opt < 1e-6)
                if bad.any():
                    a_b = torch.full_like(a_opt, 1e-6)
                    z_b = (t1.unsqueeze(1) - a_b * sq1_n) / max(s11, 1e-10)
                    a_opt = torch.where(bad, a_b, a_opt)
                    z_opt = torch.where(bad, z_b, z_opt)

                J_all = (
                    (a_opt * a_opt) * sqq_n
                    + 2.0 * a_opt * z_opt * sq1_n
                    + (z_opt * z_opt) * s11
                    - 2.0 * a_opt * tq_n
                    - 2.0 * z_opt * t1.unsqueeze(1)
                )
                best_J, best_idx = J_all.min(dim=1)
                cand_imp = best_J < J_cur - 1e-8
                if cand_imp.any():
                    b_idx = best_idx.unsqueeze(1)
                    best_d = q_grid[0, best_idx] - q_B[:, k]       # [d_out]
                    best_a = a_opt.gather(1, b_idx).squeeze(1)     # [d_out]
                    best_z = z_opt.gather(1, b_idx).squeeze(1)     # [d_out]

                    # Exact O(M) scalar fold evaluation for the winning candidate!
                    d_m = best_d.unsqueeze(0)                       # [1, d_out]
                    sfqq_n = sfqq + 2.0 * d_m * Hfq[:, :, k] + (d_m * d_m) * Hf_diag[:, k].unsqueeze(1)
                    sfq1_n = sfq1 + d_m * Hf1[:, k].unsqueeze(1)
                    tfq_n = tfq + d_m * r_Bf[:, :, k]

                    Jf_new = (
                        (best_a * best_a).unsqueeze(0) * sfqq_n
                        + 2.0 * (best_a * best_z).unsqueeze(0) * sfq1_n
                        + (best_z * best_z).unsqueeze(0) * sf11.unsqueeze(1)
                        - 2.0 * best_a.unsqueeze(0) * tfq_n
                        - 2.0 * best_z.unsqueeze(0) * tf1
                    )  # [M, d_out]
                    gains_m = Jf_cur - Jf_new                       # [M, d_out]
                    mean_g = gains_m.mean(dim=0)
                    se_g = gains_m.std(dim=0, unbiased=True) * inv_sqrt_M
                    t_val = mean_g / (se_g + 1e-12)

                    real_change = best_d != 0.0
                    if tau > -1e8:
                        # Gate discrete code flips by t >= tau; allow pure continuous polish if no code changed?
                        # Strictly require gate on ALL moves so noise scale tweaks are also prevented!
                        pass_gate = cand_imp & (mean_g > 1e-9) & (t_val >= tau)
                    else:
                        pass_gate = cand_imp

                    rd_acc += int((pass_gate & real_change).sum().item())
                    rd_rej += int((cand_imp & (~pass_gate) & real_change).sum().item())

                    if pass_gate.any():
                        J_cur = torch.where(pass_gate, best_J, J_cur)
                        alpha_cur = torch.where(pass_gate, best_a, alpha_cur)
                        z_cur = torch.where(pass_gate, best_z, z_cur)
                        sqq = torch.where(pass_gate, sqq_n.gather(1, b_idx).squeeze(1), sqq)
                        sq1 = torch.where(pass_gate, sq1_n.gather(1, b_idx).squeeze(1), sq1)
                        tq = torch.where(pass_gate, tq_n.gather(1, b_idx).squeeze(1), tq)

                        pg_m = pass_gate.unsqueeze(0)
                        Jf_cur = torch.where(pg_m, Jf_new, Jf_cur)
                        sfqq = torch.where(pg_m, sfqq_n, sfqq)
                        sfq1 = torch.where(pg_m, sfq1_n, sfq1)
                        tfq = torch.where(pg_m, tfq_n, tfq)

                        eff_d = torch.where(pass_gate, best_d, torch.zeros_like(best_d))
                        q_B[:, k] += eff_d
                        Hq.add_(eff_d.unsqueeze(1) * H_BB[k : k + 1, :])
                        Hfq += eff_d.view(1, d_out, 1) * Hf_BB[:, k : k + 1, :]

            Q_B_new = z_cur.unsqueeze(1) + alpha_cur.unsqueeze(1) * q_B
            dQ_B = Q_B_new - Q_B_old
            Q32[:, g0:g1] = Q_B_new
            Qi32[:, g0:g1] = q_B
            Sc32[:, g_id] = alpha_cur
            Zp32[:, g_id] = z_cur
            grad_mean.addmm_(dQ_B, H32[g0:g1, :])
            for m_idx in range(M):
                grad_folds[m_idx].addmm_(dQ_B, H_folds_p[m_idx, g0:g1, :])

        Q = Q32.to(torch.float64)
        Qi = Qi32.to(torch.float64)
        Sc_c = Sc32.to(torch.float64)
        Zp_c = Zp32.to(torch.float64)
        total_accepted += rd_acc
        total_rejected_by_gate += rd_rej
        if rd_acc == 0:
            break

    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=True)
    return Q, Qi, Sc_c, Zp_c, {
        "tau": tau,
        "accepted_flips": total_accepted,
        "rejected_by_gate": total_rejected_by_gate,
        "accept_rate": float(total_accepted / max(1, total_accepted + total_rejected_by_gate)),
    }


# ======================== 3. DIRECTIONAL t-GATED GPU 2-OPT ANALYTIC(alpha, z) ========================

@torch.no_grad()
def t_gated_two_opt_analytic(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    H_folds_p: torch.Tensor,  # [M, d_in, d_in] float32 on GPU!
    bits: int = 2,
    group_size: int = 128,
    tau: float = 2.0,
    top_rows: int = 240,
    sub_block_size: int = 12,
    max_iters: int = 4,
    H_val_p: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    GPU Exact 2-opt Pairwise Discrete Search with Exact Analytical (alpha, z) Elimination
    AND Exact M-fold Directional Student-t Gate!
    Accepts a multi-code group update ONLY if its cross-fold directional t-stat >= tau!
    """
    dev = W_p.device
    M = int(H_folds_p.shape[0])
    inv_sqrt_M = 1.0 / math.sqrt(float(M))

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    selected, grad_full = select_top_k_groups(W, Q, H, group_size, top_rows, sub_block_size)
    D32 = (Q - W).to(torch.float32)
    fold_grads = torch.einsum("ri,mij->mrj", D32, H_folds_p).to(torch.float64)  # [M, d_out, d_in]
    val_grad = (D32 @ H_val_p.to(torch.float32)).to(torch.float64) if H_val_p is not None else None

    K_lv = 1 << bits
    lv = torch.arange(K_lv, device=dev, dtype=torch.float64)
    gi, gj = torch.meshgrid(lv, lv, indexing="ij")
    cand_i = gi.reshape(-1)
    cand_j = gj.reshape(-1)

    n_accepted = 0
    n_rejected = 0
    n_codes_accepted = 0
    val_helpful_acc = 0
    val_helpful_rej = 0

    for r, g_id, g0, g1, sub_local_np in selected:
        H_BB = H[g0:g1, g0:g1]
        H1 = H_BB.sum(dim=1)
        s11 = float(H1.sum().item())
        w_old = Q[r, g0:g1].clone()
        d_old = w_old - W[r, g0:g1]
        h_rest = grad_full[r, g0:g1] - H_BB @ d_old
        r_B = H_BB @ W[r, g0:g1] - h_rest

        q_g = Qi[r, g0:g1].clone()
        sub_t = torch.from_numpy(sub_local_np).to(dev, dtype=torch.long)
        s = int(sub_t.numel())
        if s < 2:
            continue

        pi_list, pj_list = [], []
        for a in range(s):
            for b in range(a + 1, s):
                pi_list.append(int(sub_t[a].item()))
                pj_list.append(int(sub_t[b].item()))
        pi = torch.tensor(pi_list, device=dev, dtype=torch.long)
        pj = torch.tensor(pj_list, device=dev, dtype=torch.long)

        H_ii = H_BB[pi, pi].unsqueeze(1)
        H_jj = H_BB[pj, pj].unsqueeze(1)
        H_ij = H_BB[pi, pj].unsqueeze(1)
        h1_i = H1[pi].unsqueeze(1)
        h1_j = H1[pj].unsqueeze(1)
        r_i = r_B[pi].unsqueeze(1)
        r_j = r_B[pj].unsqueeze(1)
        t1 = float(r_B.sum().item())

        a_cur = float(Sc_c[r, g_id].item())
        z_cur = float(Zp_c[r, g_id].item())
        Hq = H_BB @ q_g
        sqq = float((q_g @ Hq).item())
        sq1 = float((q_g @ H1).item())
        tq = float((q_g @ r_B).item())
        J_init = a_cur * a_cur * sqq + 2.0 * a_cur * z_cur * sq1 + z_cur * z_cur * s11 - 2.0 * a_cur * tq - 2.0 * z_cur * t1
        J_cur = J_init
        q_init = q_g.clone()

        for _ in range(max_iters):
            di = cand_i.unsqueeze(0) - q_g[pi].unsqueeze(1)
            dj = cand_j.unsqueeze(0) - q_g[pj].unsqueeze(1)
            hq_i = Hq[pi].unsqueeze(1)
            hq_j = Hq[pj].unsqueeze(1)

            sqq_n = sqq + 2.0 * (di * hq_i + dj * hq_j) + (di * di) * H_ii + (dj * dj) * H_jj + 2.0 * di * dj * H_ij
            sq1_n = sq1 + di * h1_i + dj * h1_j
            tq_n = tq + di * r_i + dj * r_j

            det = sqq_n * s11 - sq1_n * sq1_n
            ok = det > 1e-12
            det_s = torch.where(ok, det, torch.ones_like(det))
            a_opt = (s11 * tq_n - sq1_n * t1) / det_s
            z_opt = (-sq1_n * tq_n + sqq_n * t1) / det_s
            bad = (~ok) | (a_opt < 1e-6)
            if bad.any():
                a_b = torch.full_like(a_opt, 1e-6)
                z_b = (t1 - a_b * sq1_n) / max(s11, 1e-12)
                a_opt = torch.where(bad, a_b, a_opt)
                z_opt = torch.where(bad, z_b, z_opt)

            J_all = (
                (a_opt * a_opt) * sqq_n
                + 2.0 * a_opt * z_opt * sq1_n
                + (z_opt * z_opt) * s11
                - 2.0 * a_opt * tq_n
                - 2.0 * z_opt * t1
            )
            noop = (di == 0.0) & (dj == 0.0)
            J_all = torch.where(noop, torch.full_like(J_all, float("inf")), J_all)

            flat_idx = int(torch.argmin(J_all).item())
            p_best = flat_idx // (K_lv * K_lv)
            c_best = flat_idx % (K_lv * K_lv)
            best_J = float(J_all[p_best, c_best].item())
            if best_J < J_cur - 1e-12:
                idx_i = int(pi[p_best].item())
                idx_j = int(pj[p_best].item())
                d_i = float(di[p_best, c_best].item())
                d_j = float(dj[p_best, c_best].item())
                q_g[idx_i] += d_i
                q_g[idx_j] += d_j
                Hq = Hq + d_i * H_BB[idx_i] + d_j * H_BB[idx_j]
                sqq = float(sqq_n[p_best, c_best].item())
                sq1 = float(sq1_n[p_best, c_best].item())
                tq = float(tq_n[p_best, c_best].item())
                a_cur = float(a_opt[p_best, c_best].item())
                z_cur = float(z_opt[p_best, c_best].item())
                J_cur = best_J
            else:
                break

        changed = int((q_g != q_init).sum().item())
        if changed > 0 and J_cur < J_init - 1e-12:
            w_cand = z_cur + a_cur * q_g
            dw = w_cand - w_old  # [g]

            # Exact M-fold directional t-stat evaluation!
            Hf_BB = H_folds_p[:, g0:g1, g0:g1].to(torch.float64)       # [M, g, g]
            gf_B = fold_grads[:, r, g0:g1]                              # [M, g]
            Hf_dw = torch.einsum("mij,j->mi", Hf_BB, dw)               # [M, g]
            gains_m = -2.0 * (gf_B * dw.unsqueeze(0)).sum(dim=1) - (Hf_dw * dw.unsqueeze(0)).sum(dim=1)  # [M]
            mean_g = float(gains_m.mean().item())
            se_g = float(gains_m.std(unbiased=True).item()) * inv_sqrt_M
            t_val = mean_g / (se_g + 1e-12)

            d_val = None
            if val_grad is not None and H_val_p is not None:
                Hv_BB = H_val_p[g0:g1, g0:g1].to(torch.float64)
                d_val = float((-2.0 * (val_grad[r, g0:g1] @ dw) - (dw @ (Hv_BB @ dw))).item())

            pass_gate = (mean_g > 1e-12) and (t_val >= tau if tau > -1e8 else True)
            if pass_gate:
                Q[r, g0:g1] = w_cand
                Qi[r, g0:g1] = q_g
                Sc_c[r, g_id] = a_cur
                Zp_c[r, g_id] = z_cur
                n_accepted += 1
                n_codes_accepted += changed
                if d_val is not None and d_val > 0.0:
                    val_helpful_acc += 1
            else:
                n_rejected += 1
                if d_val is not None and d_val > 0.0:
                    val_helpful_rej += 1

    # Final global scale polish ONLY if any codes changed
    if n_accepted > 0:
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=True)

    return Q, Qi, Sc_c, Zp_c, {
        "tau": tau,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
        "n_codes_accepted": n_codes_accepted,
        "val_helpful_acc": val_helpful_acc,
        "val_helpful_rej": val_helpful_rej,
    }


# ======================== 4. DIRECTIONAL t-GATED JOINT-MIQP (GUROBI ORACLE) ========================

@torch.no_grad()
def t_gated_joint_miqp(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    H_folds_p: torch.Tensor,  # [M, d_in, d_in] float32 on GPU!
    bits: int = 2,
    group_size: int = 128,
    tau: float = 2.0,
    top_rows: int = 240,
    sub_block_size: int = 12,
    tlim: float = 0.03,
    executor: Optional[ProcessPoolExecutor] = None,
    n_workers: int = 16,
    H_val_p: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Whole-Group Coupled Joint-MIQP (Gurobi) gated by exact M-fold directional Student-t Gate!
    Commits a discrete Gurobi solution ONLY if at least 1 code changed AND t_stat >= tau!
    """
    dev = W_p.device
    M = int(H_folds_p.shape[0])
    inv_sqrt_M = 1.0 / math.sqrt(float(M))

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    selected, grad_full = select_top_k_groups(W, Q, H, group_size, top_rows, sub_block_size)
    D32 = (Q - W).to(torch.float32)
    fold_grads = torch.einsum("ri,mij->mrj", D32, H_folds_p).to(torch.float64)
    val_grad = (D32 @ H_val_p.to(torch.float32)).to(torch.float64) if H_val_p is not None else None

    tasks = []
    H_cpu = H.cpu().numpy()
    W_cpu = W.cpu().numpy()
    Q_cpu = Q.cpu().numpy()
    Qi_cpu = Qi.cpu().numpy()
    G_cpu = grad_full.cpu().numpy()
    Sc_cpu = Sc_c.cpu().numpy()
    Zp_cpu = Zp_c.cpu().numpy()

    for r, g_id, g0, g1, sub_local in selected:
        H_BB = H_cpu[g0:g1, g0:g1]
        d_B = Q_cpu[r, g0:g1] - W_cpu[r, g0:g1]
        h_out_B = G_cpu[r, g0:g1] - H_BB @ d_B
        tasks.append((
            r, g_id, g0, g1, sub_local, H_BB, h_out_B, W_cpu[r, g0:g1],
            Qi_cpu[r, g0:g1], float(Sc_cpu[r, g_id]), float(Zp_cpu[r, g_id]),
            bits, True, tlim, True
        ))

    if executor is not None and len(tasks) > 0:
        bsz = max(1, (len(tasks) + n_workers - 1) // n_workers)
        batches = [tasks[i : i + bsz] for i in range(0, len(tasks), bsz)]
        raw_res = []
        for b_out in executor.map(_solve_joint_miqp_batch, batches):
            raw_res.extend(b_out)
    else:
        raw_res = _solve_joint_miqp_batch(tasks)

    n_accepted = 0
    n_rejected = 0
    n_codes_accepted = 0
    n_optimal = 0
    n_exc = 0
    val_helpful_acc = 0
    val_helpful_rej = 0

    for item in raw_res:
        (
            r, grp_id, g0, g1, best_w, best_q, best_a, best_z,
            gain_loc, status, sol_count, mip_gap, n_ch,
            imp_code, imp_cont, elapsed, exc_msg
        ) = item
        if exc_msg:
            n_exc += 1
        if status == 2:  # GRB.OPTIMAL
            n_optimal += 1
        if imp_code:
            w_old = Q[r, g0:g1]
            w_new = torch.from_numpy(best_w).to(dev, dtype=torch.float64)
            dw = w_new - w_old

            Hf_BB = H_folds_p[:, g0:g1, g0:g1].to(torch.float64)
            gf_B = fold_grads[:, r, g0:g1]
            Hf_dw = torch.einsum("mij,j->mi", Hf_BB, dw)
            gains_m = -2.0 * (gf_B * dw.unsqueeze(0)).sum(dim=1) - (Hf_dw * dw.unsqueeze(0)).sum(dim=1)
            mean_g = float(gains_m.mean().item())
            se_g = float(gains_m.std(unbiased=True).item()) * inv_sqrt_M
            t_val = mean_g / (se_g + 1e-12)

            d_val = None
            if val_grad is not None and H_val_p is not None:
                Hv_BB = H_val_p[g0:g1, g0:g1].to(torch.float64)
                d_val = float((-2.0 * (val_grad[r, g0:g1] @ dw) - (dw @ (Hv_BB @ dw))).item())

            pass_gate = (mean_g > 1e-12) and (t_val >= tau if tau > -1e8 else True)
            if pass_gate:
                Q[r, g0:g1] = w_new
                Qi[r, g0:g1] = torch.from_numpy(best_q).to(dev, dtype=torch.float64)
                Sc_c[r, grp_id] = best_a
                Zp_c[r, grp_id] = best_z
                n_accepted += 1
                n_codes_accepted += n_ch
                if d_val is not None and d_val > 0.0:
                    val_helpful_acc += 1
            else:
                n_rejected += 1
                if d_val is not None and d_val > 0.0:
                    val_helpful_rej += 1

    if n_accepted > 0:
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=True)

    return Q, Qi, Sc_c, Zp_c, {
        "tau": tau,
        "n_subproblems": len(tasks),
        "n_optimal": n_optimal,
        "n_exceptions": n_exc,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
        "n_codes_accepted": n_codes_accepted,
        "val_helpful_acc": val_helpful_acc,
        "val_helpful_rej": val_helpful_rej,
    }


# ======================== 5. PHASE 2 DRIVER (FAST GPU FOLDS + OPTIONAL ASYMMETRIC TEACHER) ========================

@torch.no_grad()
def _collect_stage_hessians_gpu_folds(
    layer: nn.Module,
    hidden_calib: torch.Tensor,
    hidden_val: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin: Tuple[torch.Tensor, torch.Tensor],
    stage_mods: List[Tuple[str, nn.Linear]],
    device: torch.device,
    n_folds: int = 8,
    batch_size: int = 4,
    hidden_fp: Optional[torch.Tensor] = None,  # If provided, also collects X_fp^T X_q for asymmetric teacher!
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Optional[torch.Tensor]]]:
    """
    Collect H_calib (FP64), H_val (FP64), GPU H_folds ([M, d_in, d_in] FP32),
    and optional cross-covariance C_fp_q = (2/T) X_fp^T X_q (FP64) when `hidden_fp` is given!
    """
    H_calib: Dict[str, torch.Tensor] = {}
    H_val: Dict[str, torch.Tensor] = {}
    H_folds: Dict[str, torch.Tensor] = {}
    C_fp_q: Dict[str, Optional[torch.Tensor]] = {}
    cnt_c: Dict[str, int] = {}
    cnt_v: Dict[str, int] = {}
    cnt_f: Dict[str, List[int]] = {}

    for name, mod in stage_mods:
        d_in = mod.in_features
        H_calib[name] = torch.zeros((d_in, d_in), device=device, dtype=torch.float64)
        H_val[name] = torch.zeros((d_in, d_in), device=device, dtype=torch.float64)
        H_folds[name] = torch.zeros((n_folds, d_in, d_in), device=device, dtype=torch.float32)
        C_fp_q[name] = torch.zeros((d_in, d_in), device=device, dtype=torch.float64) if hidden_fp is not None else None
        cnt_c[name] = 0
        cnt_v[name] = 0
        cnt_f[name] = [0] * n_folds

    n_c = hidden_calib.shape[0]
    fold_sz = max(1, n_c // n_folds)
    cur_f = [0]
    fp_inp_cache: Dict[str, torch.Tensor] = {}

    if hidden_fp is not None:
        # Run batch-by-batch paired FP teacher + quantized student pass to capture exact X_fp^T X_q
        def _make_fp_hook(mname: str):
            def _hk(mod, inp, out):
                fp_inp_cache[mname] = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
            return _hk

        def _make_q_hook(mname: str):
            def _hk(mod, inp, out):
                xq = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                xxt = xq.T @ xq
                H_calib[mname].add_(xxt.to(torch.float64))
                cnt_c[mname] += xq.shape[0]
                f_idx = min(cur_f[0], n_folds - 1)
                H_folds[mname][f_idx].add_(xxt)
                cnt_f[mname][f_idx] += xq.shape[0]
                xfp = fp_inp_cache.pop(mname)
                C_fp_q[mname].add_((xfp.T @ xq).to(torch.float64))
            return _hk

        for s in range(0, n_c, batch_size):
            e = min(s + batch_size, n_c)
            cur_f[0] = min(s // fold_sz, n_folds - 1)
            # Capture FP inputs (note: layer weights for THIS stage are still FP16!)
            h_fp_hooks = [mod.register_forward_hook(_make_fp_hook(name)) for name, mod in stage_mods]
            _ = run_decoder_layer(layer, hidden_fp[s:e].to(device), pos_ids, cos_sin)
            for h in h_fp_hooks:
                h.remove()
            # Capture quantized student inputs
            h_q_hooks = [mod.register_forward_hook(_make_q_hook(name)) for name, mod in stage_mods]
            _ = run_decoder_layer(layer, hidden_calib[s:e].to(device), pos_ids, cos_sin)
            for h in h_q_hooks:
                h.remove()
    else:
        def _make_c_hook(mname: str):
            def _hk(mod, inp, out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                xxt = x.T @ x
                H_calib[mname].add_(xxt.to(torch.float64))
                cnt_c[mname] += x.shape[0]
                f_idx = min(cur_f[0], n_folds - 1)
                H_folds[mname][f_idx].add_(xxt)
                cnt_f[mname][f_idx] += x.shape[0]
            return _hk

        hooks = [mod.register_forward_hook(_make_c_hook(name)) for name, mod in stage_mods]
        for s in range(0, n_c, batch_size):
            e = min(s + batch_size, n_c)
            cur_f[0] = min(s // fold_sz, n_folds - 1)
            _ = run_decoder_layer(layer, hidden_calib[s:e].to(device), pos_ids, cos_sin)
        for h in hooks:
            h.remove()

    # Independent held-out validation pass
    n_v = hidden_val.shape[0]
    def _make_v_hook(mname: str):
        def _hk(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
            H_val[mname].add_((x.T @ x).to(torch.float64))
            cnt_v[mname] += x.shape[0]
        return _hk

    hooks_v = [mod.register_forward_hook(_make_v_hook(name)) for name, mod in stage_mods]
    for s in range(0, n_v, batch_size):
        e = min(s + batch_size, n_v)
        _ = run_decoder_layer(layer, hidden_val[s:e].to(device), pos_ids, cos_sin)
    for h in hooks_v:
        h.remove()

    for name, _ in stage_mods:
        H_calib[name] *= (2.0 / max(1, cnt_c[name]))
        H_val[name] *= (2.0 / max(1, cnt_v[name]))
        if C_fp_q[name] is not None:
            C_fp_q[name] *= (2.0 / max(1, cnt_c[name]))
        for f_idx in range(n_folds):
            H_folds[name][f_idx] *= (2.0 / max(1, cnt_f[name][f_idx]))

    return H_calib, H_val, H_folds, C_fp_q


@torch.no_grad()
def quantize_model_phase2(
    model: nn.Module,
    calib_ids: torch.Tensor,
    val_ids: torch.Tensor,
    method: str,
    bits: int = 2,
    group_size: int = 128,
    damping_rel: float = 0.01,
    hadamard_block: int = 0,
    tau: float = 2.0,
    teacher_alpha: float = 0.0,  # 0.0 = symmetric; e.g. 0.25 or 0.5 = asymmetric teacher alignment!
    n_folds: int = 8,
    top_rows: int = 240,
    sub_block_size: int = 12,
    tlim: float = 0.03,
    n_workers: int = 16,
    device: str = "cuda",
    batch_size: int = 4,
    verbose: bool = True,
) -> Dict:
    """
    Phase 2 Directional t-Gated PTQ driver.
    Supported `method` values:
      - "global_scale_qp"    : Strong GPTQ + GlobalScaleQP (exact FP64)
      - "tg_cd"              : Strong GPTQ + t-Gated CD (tau)
      - "tg_jointq"          : Strong GPTQ + t-Gated JointQ-Affine (tau)
      - "tg_jointq_2opt"     : Strong GPTQ + t-Gated JointQ-Affine (tau) + t-Gated GPU 2-opt(alpha,z) (tau)
      - "tg_jointq_miqp"     : Strong GPTQ + t-Gated JointQ-Affine (tau) + t-Gated Joint-MIQP oracle (tau)
      - "gptq_tg_2opt"       : Strong GPTQ + GlobalScaleQP + t-Gated GPU 2-opt(alpha,z) (tau) [skips 1-opt!]
      - "gptq_tg_miqp"       : Strong GPTQ + GlobalScaleQP + t-Gated Joint-MIQP oracle (tau) [skips 1-opt!]
    """
    dev = torch.device(device)
    model.eval()
    t_start = time.perf_counter()

    n_c, seqlen = calib_ids.shape
    n_v = val_ids.shape[0]
    d_model = model.config.hidden_size

    model.model.embed_tokens.to(dev)
    h_calib = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, batch_size):
        e = min(s + batch_size, n_c)
        h_calib[s:e] = model.model.embed_tokens(calib_ids[s:e].to(dev)).cpu()
    h_val = torch.empty((n_v, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_v, batch_size):
        e = min(s + batch_size, n_v)
        h_val[s:e] = model.model.embed_tokens(val_ids[s:e].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")

    h_fp = h_calib.clone() if teacher_alpha > 0.0 else None

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_calib[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    needs_gurobi = method in ("tg_jointq_miqp", "gptq_tg_miqp")
    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=init_gurobi_worker) if needs_gurobi else None

    agg = {
        "method": method,
        "bits": bits,
        "group_size": group_size,
        "damping_rel": damping_rel,
        "hadamard_block": hadamard_block,
        "tau": tau,
        "teacher_alpha": teacher_alpha,
        "n_folds": n_folds,
        "E_calib_gptq": 0.0,
        "E_calib_final_bf16": 0.0,
        "E_heldout_gptq": 0.0,
        "E_heldout_final_bf16": 0.0,
        "weight_l2_drift_sq": 0.0,
        "gate_stats": {
            "accepted_1opt": 0,
            "rejected_1opt": 0,
            "accepted_multi": 0,
            "rejected_multi": 0,
            "codes_multi": 0,
            "val_helpful_acc_multi": 0,
            "val_helpful_rej_multi": 0,
        },
    }

    try:
        for l_idx, layer in enumerate(model.model.layers):
            t_l0 = time.perf_counter()
            layer.to(dev)

            # If using asymmetric teacher alignment, compute next FP teacher activations BEFORE modifying layer!
            h_fp_next = None
            if h_fp is not None:
                h_fp_next = torch.empty_like(h_fp)
                for s in range(0, n_c, batch_size):
                    e = min(s + batch_size, n_c)
                    h_fp_next[s:e] = run_decoder_layer(layer, h_fp[s:e].to(dev), pos_ids, cos_sin).cpu()

            stages = get_sequential_sublayer_groups(layer)
            for stage_mods in stages:
                H_c_dict, H_v_dict, H_f_dict, C_fp_dict = _collect_stage_hessians_gpu_folds(
                    layer, h_calib, h_val, pos_ids, cos_sin, stage_mods, dev,
                    n_folds=n_folds, batch_size=batch_size, hidden_fp=h_fp,
                )

                for name, mod in stage_mods:
                    W0 = mod.weight.data.to(dev, dtype=torch.float64)
                    H_c = H_c_dict[name]
                    H_v = H_v_dict[name]
                    H_f = H_f_dict[name]  # [M, d_in, d_in] on GPU

                    # Optional exact asymmetric teacher target: W_tgt = W0 + alpha_t * W0 (C_fp_q - H_c) (H_c + damp I)^{-1}
                    W_tgt = W0
                    if teacher_alpha > 0.0 and C_fp_dict[name] is not None:
                        d_in = H_c.shape[0]
                        damp_a = damping_rel * float(torch.mean(torch.diag(H_c)).item())
                        H_reg = H_c + max(damp_a, 1e-6) * torch.eye(d_in, device=dev, dtype=torch.float64)
                        L_a = torch.linalg.cholesky(H_reg)
                        # (H_reg^{-1} (C_fp_q - H_c)^T)^T = (C_fp_q - H_c) H_reg^{-1}
                        dC = C_fp_dict[name] - H_c  # (2/T) (X_fp - X_q)^T X_q
                        # W_tgt = W0 + alpha_t * W0 @ dC @ H_reg^{-1}
                        W_dC = W0 @ dC  # [d_out, d_in]
                        delta_W = torch.cholesky_solve(W_dC.T, L_a).T
                        W_tgt = W0 + teacher_alpha * delta_W
                        del H_reg, L_a, dC, W_dC, delta_W

                    if hadamard_block > 0:
                        W_in = apply_block_hadamard_right(W_tgt, hadamard_block)
                        H_c_in = apply_block_hadamard_hessian(H_c, hadamard_block)
                        H_v_in = apply_block_hadamard_hessian(H_v, hadamard_block)
                        H_f_in = torch.stack([apply_block_hadamard_hessian(H_f[m], hadamard_block) for m in range(n_folds)], dim=0)
                    else:
                        W_in, H_c_in, H_v_in, H_f_in = W_tgt, H_c, H_v, H_f

                    # Stage 0: Strong GPTQ
                    st = strong_gptq(
                        W_in, H_c_in, bits=bits, group_size=group_size,
                        damping_rel=damping_rel, actorder=True,
                    )
                    W_p, H_p = st["W_p"], st["H_p"]
                    Q_p, Qi_p = st["Q_p"], st["Qi_p"]
                    Sc, Zp = st["Sc"], st["Zp"]
                    perm, invperm = st["perm"], st["invperm"]

                    H_c_undamped_p = H_c_in[perm][:, perm]
                    H_v_p = H_v_in[perm][:, perm]
                    # Permute all M fold Hessians on GPU + apply matching damping to each fold!
                    damp_f = damping_rel * float(torch.mean(torch.diag(H_c_in)).item())
                    H_f_p = H_f_in[:, perm][:, :, perm].contiguous()
                    if damp_f > 0.0:
                        diag_idx = torch.arange(H_p.shape[0], device=dev)
                        H_f_p[:, diag_idx, diag_idx] += damp_f

                    agg["E_calib_gptq"] += eval_hessian_loss(Q_p, W_p, H_c_undamped_p)
                    agg["E_heldout_gptq"] += eval_hessian_loss(Q_p, W_p, H_v_p)

                    gs = agg["gate_stats"]
                    k_proj = top_rows if ("o_proj" in name or "down_proj" in name) else max(top_rows // 2, 60)

                    if method == "global_scale_qp":
                        Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, use_offset=True)
                    elif method == "tg_cd":
                        Q_p, Qi_p, Sc, Zp, info = t_gated_cd(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=bits, group_size=group_size, tau=tau,
                        )
                        gs["accepted_1opt"] += info["accepted_flips"]
                        gs["rejected_1opt"] += info["rejected_by_gate"]
                    elif method == "tg_jointq":
                        Q_p, Qi_p, Sc, Zp, info = t_gated_jointq_affine(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=bits, group_size=group_size, tau=tau, n_rounds=2,
                        )
                        gs["accepted_1opt"] += info["accepted_flips"]
                        gs["rejected_1opt"] += info["rejected_by_gate"]
                    elif method == "tg_jointq_2opt":
                        Q_p, Qi_p, Sc, Zp, info1 = t_gated_jointq_affine(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=bits, group_size=group_size, tau=tau, n_rounds=2,
                        )
                        gs["accepted_1opt"] += info1["accepted_flips"]
                        gs["rejected_1opt"] += info1["rejected_by_gate"]
                        Q_p, Qi_p, Sc, Zp, info2 = t_gated_two_opt_analytic(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=bits, group_size=group_size,
                            tau=tau, top_rows=k_proj, sub_block_size=sub_block_size, H_val_p=H_v_p,
                        )
                        gs["accepted_multi"] += info2["n_accepted"]
                        gs["rejected_multi"] += info2["n_rejected"]
                        gs["codes_multi"] += info2["n_codes_accepted"]
                        gs["val_helpful_acc_multi"] += info2["val_helpful_acc"]
                        gs["val_helpful_rej_multi"] += info2["val_helpful_rej"]
                    elif method == "tg_jointq_miqp":
                        Q_p, Qi_p, Sc, Zp, info1 = t_gated_jointq_affine(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=bits, group_size=group_size, tau=tau, n_rounds=2,
                        )
                        gs["accepted_1opt"] += info1["accepted_flips"]
                        gs["rejected_1opt"] += info1["rejected_by_gate"]
                        Q_p, Qi_p, Sc, Zp, info2 = t_gated_joint_miqp(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=bits, group_size=group_size,
                            tau=tau, top_rows=k_proj, sub_block_size=sub_block_size, tlim=tlim,
                            executor=executor, n_workers=n_workers, H_val_p=H_v_p,
                        )
                        gs["accepted_multi"] += info2["n_accepted"]
                        gs["rejected_multi"] += info2["n_rejected"]
                        gs["codes_multi"] += info2["n_codes_accepted"]
                        gs["val_helpful_acc_multi"] += info2["val_helpful_acc"]
                        gs["val_helpful_rej_multi"] += info2["val_helpful_rej"]
                    elif method == "gptq_tg_2opt":
                        Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, use_offset=True)
                        Q_p, Qi_p, Sc, Zp, info2 = t_gated_two_opt_analytic(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=bits, group_size=group_size,
                            tau=tau, top_rows=k_proj, sub_block_size=sub_block_size, H_val_p=H_v_p,
                        )
                        gs["accepted_multi"] += info2["n_accepted"]
                        gs["rejected_multi"] += info2["n_rejected"]
                        gs["codes_multi"] += info2["n_codes_accepted"]
                        gs["val_helpful_acc_multi"] += info2["val_helpful_acc"]
                        gs["val_helpful_rej_multi"] += info2["val_helpful_rej"]
                    elif method == "gptq_tg_miqp":
                        Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, use_offset=True)
                        Q_p, Qi_p, Sc, Zp, info2 = t_gated_joint_miqp(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=bits, group_size=group_size,
                            tau=tau, top_rows=k_proj, sub_block_size=sub_block_size, tlim=tlim,
                            executor=executor, n_workers=n_workers, H_val_p=H_v_p,
                        )
                        gs["accepted_multi"] += info2["n_accepted"]
                        gs["rejected_multi"] += info2["n_rejected"]
                        gs["codes_multi"] += info2["n_codes_accepted"]
                        gs["val_helpful_acc_multi"] += info2["val_helpful_acc"]
                        gs["val_helpful_rej_multi"] += info2["val_helpful_rej"]
                    else:
                        raise ValueError(f"Unknown Phase 2 method: {method}")

                    Q_unp = Q_p[:, invperm]
                    Q_final = apply_block_hadamard_right(Q_unp, hadamard_block) if hadamard_block > 0 else Q_unp
                    Q_bf16 = Q_final.to(mod.weight.dtype)

                    agg["E_calib_final_bf16"] += eval_hessian_loss(Q_bf16.to(torch.float64), W0, H_c)
                    agg["E_heldout_final_bf16"] += eval_hessian_loss(Q_bf16.to(torch.float64), W0, H_v)
                    agg["weight_l2_drift_sq"] += float((Q_bf16.to(torch.float64) - W0).pow(2).sum().item())

                    mod.weight.data.copy_(Q_bf16)
                    del W0, W_tgt, W_in, H_c_in, H_v_in, H_f_in, H_f_p, st, W_p, H_p, Q_p, Qi_p, Sc, Zp, Q_unp, Q_final

                del H_c_dict, H_v_dict, H_f_dict, C_fp_dict
                torch.cuda.empty_cache()

            for s in range(0, n_c, batch_size):
                e = min(s + batch_size, n_c)
                h_calib[s:e] = run_decoder_layer(layer, h_calib[s:e].to(dev), pos_ids, cos_sin).cpu()
            for s in range(0, n_v, batch_size):
                e = min(s + batch_size, n_v)
                h_val[s:e] = run_decoder_layer(layer, h_val[s:e].to(dev), pos_ids, cos_sin).cpu()
            if h_fp_next is not None:
                h_fp = h_fp_next

            layer.to("cpu")
            torch.cuda.empty_cache()
            if verbose and ((l_idx + 1) % 9 == 0 or l_idx == len(model.model.layers) - 1):
                gs = agg["gate_stats"]
                print(
                    f"  [{method} tau={tau} ta={teacher_alpha}] layer {l_idx+1:2d}/{len(model.model.layers)} "
                    f"({time.perf_counter()-t_l0:.1f}s) | Ev:{agg['E_heldout_gptq']:.0f}->{agg['E_heldout_final_bf16']:.0f} | "
                    f"1opt={gs['accepted_1opt']}/{gs['accepted_1opt']+gs['rejected_1opt']} | "
                    f"multi={gs['accepted_multi']}/{gs['accepted_multi']+gs['rejected_multi']}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    agg["quant_time_s"] = float(time.perf_counter() - t_start)
    del h_calib, h_val, h_fp, cos_sin
    gc.collect()
    torch.cuda.empty_cache()
    return agg
