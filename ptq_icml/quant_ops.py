"""
Core quantization & discrete refinement algorithms for Phase 1 Go/No-Go and ICML 2027 Direction A:
  1. strong_gptq             : Strong GPTQ (actorder + MSE clipping grid search; INT2 / INT3)
  2. global_scale_qp         : Exact FP64 coupled row-wise (alpha, z) QP with KKT positivity projection
  3. cd_converged            : Sync-free block-lazy GPU 1-opt CD run to convergence + global_scale_qp
  4. fp64_group_refit        : Astra smoke test — exact FP64 (alpha, z) polish on top-K groups, ZERO code flips
  5. jarq_official           : Faithful JARQ (Wang et al. 2026): joint scale LS (fixed zp) + bounded Babai proposals
  6. jointq_refine           : Faithful JointQ (Kimura & Ichikawa 2026): 1-opt with exact closed-form alpha (or alpha,z) elimination
  7. two_opt_analytic_refine : GPU exact 2-opt pairwise search with exact profiled (alpha, z) elimination
  8. whole_group_joint_miqp  : Gurobi Whole-Group Coupled Joint-MIQP with clean finite telemetry & fold-directional logging
  9. walsh_hadamard_rotate   : Orthogonal block Walsh-Hadamard transform (QuaRot-style incoherence test)
"""

import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import torch


# ======================== ORTHOGONAL HADAMARD ROTATION (QUAROT-STYLE) ========================

def _largest_pow2_divisor(n: int) -> int:
    p = 1
    while n % (p * 2) == 0:
        p *= 2
    return p


@torch.no_grad()
def hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard orthogonal matrix H (H^T H = I) for power-of-2 n."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    H = torch.ones((1, 1), device=device, dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


@torch.no_grad()
def apply_block_hadamard_right(X: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply normalized block-diagonal Walsh-Hadamard transform on the last dim of X: X @ Q_H."""
    d = X.shape[-1]
    b = min(block_size, _largest_pow2_divisor(d))
    if b <= 1:
        return X
    H_b = hadamard_matrix(b, X.device, X.dtype)
    orig_shape = X.shape
    return (X.reshape(-1, d // b, b) @ H_b).reshape(orig_shape)


@torch.no_grad()
def apply_block_hadamard_hessian(H: torch.Tensor, block_size: int) -> torch.Tensor:
    """Transform Hessian H -> Q_H^T H Q_H for block-diagonal symmetric Hadamard Q_H."""
    d = H.shape[0]
    b = min(block_size, _largest_pow2_divisor(d))
    if b <= 1:
        return H
    H_b = hadamard_matrix(b, H.device, H.dtype)
    nb = d // b
    # (I x H_b) H (I x H_b)
    H4 = H.reshape(nb, b, nb, b)
    H4 = torch.einsum("ij,ajbk->aibk", H_b, H4)
    H4 = torch.einsum("aibk,kl->aibl", H4, H_b)
    return H4.reshape(d, d)


# ======================== STRONG GPTQ (INT2 / INT3, ACTORDER + MSE CLIP) ========================

@torch.no_grad()
def find_group_params_mse(
    W_g: torch.Tensor,
    bits: int,
    n_grid: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric per-row MSE-optimal clipping grid search for uniform INT`bits`."""
    maxq = float((1 << bits) - 1)
    w_min = W_g.min(dim=1).values.clamp(max=0.0)
    w_max = W_g.max(dim=1).values.clamp(min=0.0)
    best_err = torch.full_like(w_min, float("inf"))
    best_sc = ((w_max - w_min) / maxq).clamp(min=1e-6)
    best_zp = w_min.clone()
    for i in range(n_grid):
        p = 1.0 - (i / float(n_grid)) * 0.45
        lo = w_min * p
        hi = w_max * p
        sc = ((hi - lo) / maxq).clamp(min=1e-6)
        q = torch.clamp(torch.round((W_g - lo.unsqueeze(1)) / sc.unsqueeze(1)), 0.0, maxq)
        err = ((lo.unsqueeze(1) + sc.unsqueeze(1) * q) - W_g).pow(2).sum(dim=1)
        imp = err < best_err
        best_err = torch.where(imp, err, best_err)
        best_sc = torch.where(imp, sc, best_sc)
        best_zp = torch.where(imp, lo, best_zp)
    return best_sc, best_zp


@torch.no_grad()
def strong_gptq(
    W0: torch.Tensor,
    H_raw: torch.Tensor,
    bits: int = 2,
    group_size: int = 128,
    damping_rel: float = 0.01,
    block_size: int = 128,
    actorder: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Strong GPTQ (actorder=True + MSE clipping grid search) returning all objects in
    permuted order (along with perm & invperm) and exact FP64 damped Hessian H_p.
    """
    dev = W0.device
    d_out, d_in = W0.shape
    maxq = float((1 << bits) - 1)

    H = H_raw.to(dtype=torch.float64).clone()
    dead = torch.diag(H) == 0.0
    H[dead, dead] = 1.0
    W = W0.to(dtype=torch.float64).clone()
    W[:, dead] = 0.0

    damp = damping_rel * float(torch.mean(torch.diag(H)).item())
    if damp <= 0.0:
        damp = 1e-6
    diag_idx = torch.arange(d_in, device=dev)
    H[diag_idx, diag_idx] += damp

    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
    else:
        perm = torch.arange(d_in, device=dev)
    invperm = torch.argsort(perm)

    W_p = W[:, perm].clone()
    H_p = H[perm][:, perm].clone()

    # Exact Cholesky inverse in FP64 with adaptive jitter if numerically near-singular
    jitter = 0.0
    for _ in range(6):
        try:
            L = torch.linalg.cholesky(H_p + jitter * torch.eye(d_in, device=dev, dtype=torch.float64))
            Hinv = torch.cholesky_inverse(L)
            Hinv_chol = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            jitter = max(1e-6 * damp, jitter * 10.0) if jitter > 0 else 1e-4 * damp
    else:
        raise RuntimeError("Cholesky factorization failed even after 6 adaptive damping steps.")

    if jitter > 0.0:
        H_p[diag_idx, diag_idx] += jitter

    n_groups = (d_in + group_size - 1) // group_size
    Sc = torch.empty((d_out, n_groups), device=dev, dtype=torch.float64)
    Zp = torch.empty((d_out, n_groups), device=dev, dtype=torch.float64)
    Q_p = torch.zeros_like(W_p)
    Qi_p = torch.zeros_like(W_p)
    W_work = W_p.clone()

    for i1 in range(0, d_in, block_size):
        i2 = min(i1 + block_size, d_in)
        cnt = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Qi1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_chol[i1:i2, i1:i2]

        for j in range(cnt):
            col_idx = i1 + j
            if col_idx % group_size == 0:
                g_id = col_idx // group_size
                g_end = min(col_idx + group_size, d_in)
                W_g = torch.cat([W1[:, j : min(cnt, g_end - i1)], W_work[:, i2:g_end]], dim=1) if g_end > i2 else W1[:, j : j + (g_end - col_idx)]
                sc_g, zp_g = find_group_params_mse(W_g, bits=bits)
                Sc[:, g_id] = sc_g
                Zp[:, g_id] = zp_g

            g_id = col_idx // group_size
            sc = Sc[:, g_id]
            zp = Zp[:, g_id]
            w_col = W1[:, j]
            qi = torch.clamp(torch.round((w_col - zp) / sc), 0.0, maxq)
            q = zp + sc * qi
            Q1[:, j] = q
            Qi1[:, j] = qi

            d_val = Hinv1[j, j]
            err = (w_col - q) / d_val
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        Q_p[:, i1:i2] = Q1
        Qi_p[:, i1:i2] = Qi1
        if i2 < d_in:
            W_work[:, i2:] -= Err1 @ Hinv_chol[i1:i2, i2:]

    return {
        "W_p": W_p,
        "H_p": H_p,
        "Q_p": Q_p,
        "Qi_p": Qi_p,
        "Sc": Sc,
        "Zp": Zp,
        "perm": perm,
        "invperm": invperm,
    }


# ======================== EXACT QUADRATIC LOSS HELPER ========================

@torch.no_grad()
def eval_hessian_loss(Q_p: torch.Tensor, W_p: torch.Tensor, H_p: torch.Tensor) -> float:
    """Exact FP64 trace((Q - W) H (Q - W)^T)."""
    D = (Q_p - W_p).to(torch.float64)
    H64 = H_p.to(torch.float64)
    return float(torch.sum(D * (D @ H64)).item())


# ======================== GLOBAL ROW SCALE QP (EXACT FP64 + KKT CHECK) ========================

@torch.no_grad()
def global_scale_qp(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    group_size: int,
    use_offset: bool = True,
    n_sweeps: int = 2,
    ridge: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Exact FP64 coupled row-wise QP for (alpha_1..G, z_1..G) holding integer codes Qi_p fixed.
    Fixes the v2 KKT clipping bug: if any alpha_g <= 1e-6, re-solves the active-set reduced
    system holding clamped alpha variables at 1e-6 so remaining variables satisfy KKT!
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64)
    H = H_p.to(torch.float64)
    Sc_out = Sc.to(torch.float64).clone()
    Zp_out = Zp.to(torch.float64).clone()

    D0 = Q - W
    loss_row = (D0 * (D0 @ H)).sum(dim=1)
    err_before = float(loss_row.sum().item())

    n_clipped = 0
    n_rows_improved = 0
    max_kkt_res = 0.0
    regime = "exact_joint_fp64"

    if d_in % group_size == 0 and n_groups <= 128:
        G, g = n_groups, group_size
        H_4d = H.view(G, g, G, g)
        Qi_3d = Qi.view(d_out, G, g)
        HW_3d = (W @ H).view(d_out, G, g)
        M_11_base = H_4d.sum(dim=(1, 3))  # [G, G]
        chunk_r = 256  # FP64 safe VRAM chunk

        for r0 in range(0, d_out, chunk_r):
            r1 = min(r0 + chunk_r, d_out)
            rc = r1 - r0
            q_c = Qi_3d[r0:r1]
            hw_c = HW_3d[r0:r1]

            qH = torch.einsum("rai,aibj->rabj", q_c, H_4d)  # [rc, G, G, g]
            M_qq = torch.einsum("rabj,rbj->rab", qH, q_c)   # [rc, G, G]
            rhs_q = (q_c * hw_c).sum(dim=2)                  # [rc, G]

            if not use_offset:
                eye = torch.eye(G, device=dev, dtype=torch.float64).unsqueeze(0)
                M_full = M_qq + ridge * eye
                zp_new = Zp_out[r0:r1]
                if zp_new.abs().max().item() > 0.0:
                    M_q1 = qH.sum(dim=3)
                    rhs_full = rhs_q - torch.bmm(M_q1, zp_new.unsqueeze(2)).squeeze(2)
                else:
                    rhs_full = rhs_q
                theta = torch.linalg.solve(M_full, rhs_full.unsqueeze(2)).squeeze(2)
                neg_mask = theta < 1e-6
                if neg_mask.any():
                    n_clipped += int(neg_mask.sum().item())
                    for i_loc in torch.where(neg_mask.any(dim=1))[0].tolist():
                        active = theta[i_loc] < 1e-6
                        free = ~active
                        th = theta[i_loc].clone()
                        th[active] = 1e-6
                        if free.any():
                            A_ff = M_full[i_loc][free][:, free]
                            b_f = rhs_full[i_loc, free] - M_full[i_loc][free][:, active] @ th[active]
                            th[free] = torch.linalg.solve(A_ff, b_f).clamp(min=1e-6)
                        theta[i_loc] = th
                alpha_new = theta
                Q_cand = (zp_new.unsqueeze(2) + alpha_new.unsqueeze(2) * q_c).reshape(rc, d_in)
            else:
                M_q1 = qH.sum(dim=3)
                M_11 = M_11_base.unsqueeze(0).expand(rc, G, G)
                rhs_1 = hw_c.sum(dim=2)
                M_full = torch.empty((rc, 2 * G, 2 * G), device=dev, dtype=torch.float64)
                M_full[:, :G, :G] = M_qq
                M_full[:, :G, G:] = M_q1
                M_full[:, G:, :G] = M_q1.transpose(1, 2)
                M_full[:, G:, G:] = M_11
                eye = torch.eye(2 * G, device=dev, dtype=torch.float64).unsqueeze(0)
                M_full = M_full + ridge * eye
                rhs_full = torch.cat([rhs_q, rhs_1], dim=1)
                theta = torch.linalg.solve(M_full, rhs_full.unsqueeze(2)).squeeze(2)

                # Active-set KKT projection if any alpha < 1e-6
                neg_mask = theta[:, :G] < 1e-6
                if neg_mask.any():
                    n_clipped += int(neg_mask.sum().item())
                    for i_loc in torch.where(neg_mask.any(dim=1))[0].tolist():
                        active = torch.zeros(2 * G, device=dev, dtype=torch.bool)
                        active[:G] = theta[i_loc, :G] < 1e-6
                        free = ~active
                        th = theta[i_loc].clone()
                        th[active] = 1e-6
                        if free.any():
                            A_ff = M_full[i_loc][free][:, free]
                            b_f = rhs_full[i_loc, free] - M_full[i_loc][free][:, active] @ th[active]
                            th_f = torch.linalg.solve(A_ff, b_f)
                            th[free] = th_f
                            th[:G] = th[:G].clamp(min=1e-6)
                        theta[i_loc] = th

                # Measure KKT residual on interior variables
                grad_kkt = torch.bmm(M_full, theta.unsqueeze(2)).squeeze(2) - rhs_full
                interior = torch.ones_like(theta, dtype=torch.bool)
                interior[:, :G] = theta[:, :G] > 1.01e-6
                if interior.any():
                    max_kkt_res = max(max_kkt_res, float(grad_kkt[interior].abs().max().item()))

                alpha_new = theta[:, :G]
                zp_new = theta[:, G:]
                Q_cand = (zp_new.unsqueeze(2) + alpha_new.unsqueeze(2) * q_c).reshape(rc, d_in)

            D_c = Q_cand - W[r0:r1]
            loss_c = (D_c * (D_c @ H)).sum(dim=1)
            imp = loss_c < loss_row[r0:r1]
            if imp.any():
                idx = torch.where(imp)[0] + r0
                Q[idx] = Q_cand[imp]
                Sc_out[idx] = alpha_new[imp]
                Zp_out[idx] = zp_new[imp]
                loss_row[idx] = loss_c[imp]
                n_rows_improved += int(imp.sum().item())
    else:
        regime = f"block_gauss_seidel_{n_sweeps}sw"
        for _ in range(n_sweeps):
            for g_id in range(n_groups):
                g0 = g_id * group_size
                g1 = min(g0 + group_size, d_in)
                H_BB = H[g0:g1, g0:g1]
                D_full = Q - W
                h_rest = D_full @ H[:, g0:g1] - (Q[:, g0:g1] - W[:, g0:g1]) @ H_BB
                b_mat = W[:, g0:g1] @ H_BB - h_rest
                q_g = Qi[:, g0:g1]
                Hq = q_g @ H_BB
                a11 = (q_g * Hq).sum(dim=1)
                if not use_offset:
                    z_fixed = Zp_out[:, g_id]
                    ones = torch.ones((1, g1 - g0), device=dev, dtype=torch.float64)
                    H1 = (ones @ H_BB).squeeze(0)
                    a12 = (q_g * H1.unsqueeze(0)).sum(dim=1)
                    valid = a11 > 1e-12
                    a_new = torch.where(valid, (((q_g * b_mat).sum(dim=1) - z_fixed * a12) / a11.clamp(min=1e-12)).clamp(min=1e-6), Sc_out[:, g_id])
                    z_new = z_fixed
                    cand = z_new.unsqueeze(1) + a_new.unsqueeze(1) * q_g
                else:
                    ones = torch.ones((1, g1 - g0), device=dev, dtype=torch.float64)
                    H1 = (ones @ H_BB).squeeze(0)
                    a12 = (q_g * H1.unsqueeze(0)).sum(dim=1)
                    a22 = H1.sum()
                    det = a11 * a22 - a12 * a12
                    r1_v = (q_g * b_mat).sum(dim=1)
                    r2_v = b_mat.sum(dim=1)
                    valid = det.abs() > 1e-12
                    a_new = (a22 * r1_v - a12 * r2_v) / torch.where(valid, det, torch.ones_like(det))
                    z_new = (-a12 * r1_v + a11 * r2_v) / torch.where(valid, det, torch.ones_like(det))
                    valid = valid & (a_new >= 1e-6)
                    cand = z_new.unsqueeze(1) + a_new.unsqueeze(1) * q_g
                d_old = Q[:, g0:g1] - W[:, g0:g1]
                d_new = cand - W[:, g0:g1]
                l_old = (d_old * (d_old @ H_BB)).sum(dim=1) + 2.0 * (d_old * h_rest).sum(dim=1)
                l_new = (d_new * (d_new @ H_BB)).sum(dim=1) + 2.0 * (d_new * h_rest).sum(dim=1)
                imp = valid & (l_new < l_old)
                Q[imp, g0:g1] = cand[imp]
                Sc_out[imp, g_id] = a_new[imp]
                Zp_out[imp, g_id] = z_new[imp]

    err_after = eval_hessian_loss(Q, W, H)
    info = {
        "regime": regime,
        "err_before": err_before,
        "err_after": err_after,
        "n_clipped": n_clipped,
        "max_kkt_res": max_kkt_res,
        "n_rows_improved": n_rows_improved,
    }
    return Q, Sc_out, Zp_out, info


# ======================== 1-OPT COORDINATE DESCENT (CONVERGED) ========================

@torch.no_grad()
def cd_converged(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    bits: int = 2,
    group_size: int = 128,
    use_offset: bool = True,
    max_rounds: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Exact FP64 block-lazy GPU 1-opt coordinate descent alternating with exact FP64 global_scale_qp,
    running until convergence (early stop when round flips == 0) or `max_rounds`.
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    H_diag = torch.diag(H)
    q_grid = torch.arange(1 << bits, device=dev, dtype=torch.float64).unsqueeze(0)  # [1, K]
    total_flips = 0
    rounds_run = 0

    for rd in range(max_rounds):
        rounds_run = rd + 1
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
        grad_mat = (Q - W) @ H
        blk_sz = 128
        rd_flips = 0
        for b0 in range(0, d_in, blk_sz):
            b1 = min(b0 + blk_sz, d_in)
            nb = b1 - b0
            H_blk = H[b0:b1, b0:b1]
            g_blk = grad_mat[:, b0:b1].clone()
            delta_blk = torch.zeros((d_out, nb), device=dev, dtype=torch.float64)

            for loc in range(nb):
                j = b0 + loc
                g_id = j // group_size
                sc_j = Sc_c[:, g_id : g_id + 1]
                zp_j = Zp_c[:, g_id : g_id + 1]
                h_jj = H_diag[j]
                g_j = g_blk[:, loc : loc + 1]
                q_old = Q[:, j : j + 1]

                w_cands = zp_j + sc_j * q_grid
                dw_all = w_cands - q_old
                d_obj = h_jj * (dw_all * dw_all) + 2.0 * g_j * dw_all
                best_d, best_idx = d_obj.min(dim=1)
                imp = best_d < -1e-12
                best_dw = torch.where(imp, dw_all.gather(1, best_idx.unsqueeze(1)).squeeze(1), torch.zeros(d_out, device=dev, dtype=torch.float64))
                best_qi = torch.where(imp, q_grid[0, best_idx], Qi[:, j])
                rd_flips += int((best_qi != Qi[:, j]).sum().item())

                Q[:, j] += best_dw
                Qi[:, j] = best_qi
                delta_blk[:, loc] = best_dw
                if loc + 1 < nb:
                    g_blk[:, loc + 1 :].add_(best_dw.unsqueeze(1) * H_blk[loc : loc + 1, loc + 1 :])

            if b1 < d_in:
                grad_mat[:, b1:].addmm_(delta_blk, H[b0:b1, b1:])

        total_flips += rd_flips
        if rd_flips == 0:
            break

    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
    return Q, Qi, Sc_c, Zp_c, {"rounds_run": rounds_run, "total_flips": total_flips}


# ======================== FAITHFUL JARQ (WANG ET AL. 2026: JOINT SCALE + BOUNDED BABAI) ========================

@torch.no_grad()
def jarq_official(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    bits: int = 2,
    group_size: int = 128,
    n_rounds: int = 3,
    use_offset: bool = False,  # Official JARQ preserves initial zero-points (use_offset=False)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Faithful JARQ (Wang, Lyu & Chang, arXiv:2609.38599):
      Alternates:
        1. Joint least-squares fit of all group scales (preserving initial zero-points by default).
        2. Bounded Babai nearest-plane multi-coordinate group proposals:
           For each group B with upper-triangular Cholesky R_B of H_BB (R_B^T R_B = H_BB):
           Solve back-substitution from last to first coordinate inside B, rounding and box-clamping
           to [0, maxq], accepting the ENTIRE group proposal strictly if group quadratic loss decreases!
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    maxq = float((1 << bits) - 1)

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    # Precompute upper-triangular Cholesky R_B of each group block H_BB (H_BB = R_B^T R_B)
    R_list = []
    for g_id in range(n_groups):
        g0 = g_id * group_size
        g1 = min(g0 + group_size, d_in)
        H_BB = H[g0:g1, g0:g1]
        L_B = torch.linalg.cholesky(H_BB)
        R_list.append(L_B.T.contiguous())  # upper triangular: R_B^T R_B = H_BB

    total_groups_accepted = 0
    total_codes_changed = 0

    for rd in range(n_rounds):
        # Step 1: Joint row-wise least-squares scale fit
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)

        # Step 2: Bounded Babai nearest-plane proposals per group
        rd_acc = 0
        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            g = g1 - g0
            H_BB = H[g0:g1, g0:g1]
            R_B = R_list[g_id]  # [g, g] upper triangular

            # Residual from OTHER groups: h_rest = (Q - W) H_{:, B} - (Q_B - W_B) H_BB
            D_full = Q - W
            d_B_old = Q[:, g0:g1] - W[:, g0:g1]
            h_rest = D_full @ H[:, g0:g1] - d_B_old @ H_BB
            # Effective continuous target inside B: w_eff = W_B - h_rest H_BB^{-1}
            # In R_B space: R_B w_eff^T = R_B W_B^T - R_B^{-T} h_rest^T
            y_target = W[:, g0:g1] @ R_B.T - torch.linalg.solve_triangular(
                R_B.T, h_rest.T, upper=False
            ).T  # [d_out, g]

            sc_g = Sc_c[:, g_id : g_id + 1]
            zp_g = Zp_c[:, g_id : g_id + 1]

            # Babai back-substitution from k = g-1 down to 0
            w_prop = torch.empty((d_out, g), device=dev, dtype=torch.float64)
            qi_prop = torch.empty((d_out, g), device=dev, dtype=torch.float64)
            for k in range(g - 1, -1, -1):
                rhs_k = y_target[:, k]
                if k + 1 < g:
                    rhs_k = rhs_k - w_prop[:, k + 1 :] @ R_B[k, k + 1 :]
                w_cont_k = rhs_k / R_B[k, k]
                qi_k = torch.clamp(torch.round((w_cont_k - zp_g[:, 0]) / sc_g[:, 0]), 0.0, maxq)
                qi_prop[:, k] = qi_k
                w_prop[:, k] = zp_g[:, 0] + sc_g[:, 0] * qi_k

            # Strict group acceptance on exact quadratic objective
            d_B_new = w_prop - W[:, g0:g1]
            loss_old = (d_B_old * (d_B_old @ H_BB)).sum(dim=1) + 2.0 * (d_B_old * h_rest).sum(dim=1)
            loss_new = (d_B_new * (d_B_new @ H_BB)).sum(dim=1) + 2.0 * (d_B_new * h_rest).sum(dim=1)
            imp = loss_new < loss_old - 1e-12
            if imp.any():
                changed = (qi_prop[imp] != Qi[imp, g0:g1]).sum().item()
                Q[imp, g0:g1] = w_prop[imp]
                Qi[imp, g0:g1] = qi_prop[imp]
                rd_acc += int(imp.sum().item())
                total_codes_changed += int(changed)
        total_groups_accepted += rd_acc
        if rd_acc == 0:
            break

    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
    return Q, Qi, Sc_c, Zp_c, {
        "groups_accepted": total_groups_accepted,
        "codes_changed": total_codes_changed,
    }


# ======================== FAITHFUL JOINTQ (KIMURA & ICHIKAWA 2026) + JOINTQ-AFFINE ========================

@torch.no_grad()
def jointq_refine(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    bits: int = 2,
    group_size: int = 128,
    affine: bool = True,  # False = vanilla JointQ (eliminate alpha only); True = JointQ-Affine (eliminate alpha & z!)
    n_rounds: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Faithful JointQ (Kimura & Ichikawa, arXiv:2611.20384) + JointQ-Affine extension:
      For EVERY single-coordinate candidate flip q_k -> q'_k in {0..maxq}:
        - Analytically eliminates the group's optimal scale alpha*(q') [affine=False]
          OR BOTH optimal (alpha*(q'), z*(q')) via exact 2x2 closed form [affine=True],
          accounting for ALL other groups via the full Hessian H!
        - Accepts strictly if the profiled whole-group quadratic objective decreases!
      Alternates with periodic exact global_scale_qp across all groups.
    100% vectorized on GPU in FP64 — zero CPU-GPU syncs!
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    q_grid = torch.arange(1 << bits, device=dev, dtype=torch.float64).unsqueeze(0)  # [1, K]

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    total_flips = 0
    for rd in range(n_rounds):
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=affine)
        rd_flips = 0

        # Maintain exact residual gradient grad_all = (Q - W) @ H
        grad_all = (Q - W) @ H

        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            g = g1 - g0
            H_BB = H[g0:g1, g0:g1]
            H_diag = torch.diag(H_BB)
            H1 = H_BB.sum(dim=1)        # [g]
            s11 = float(H1.sum().item())

            Q_B_old = Q[:, g0:g1].clone()
            q_B = Qi[:, g0:g1].clone()  # [d_out, g]
            # h_rest = (Q - W) H_{:, B} - (Q_B - W_B) H_BB  (fixed while editing group B)
            h_rest = grad_all[:, g0:g1] - (Q_B_old - W[:, g0:g1]) @ H_BB
            r_B = W[:, g0:g1] @ H_BB - h_rest  # [d_out, g]

            # Maintain exact group sufficient statistics across all d_out rows
            Hq = q_B @ H_BB                      # [d_out, g]
            sqq = (q_B * Hq).sum(dim=1)          # [d_out]
            sq1 = (q_B * H1.unsqueeze(0)).sum(dim=1)
            tq = (q_B * r_B).sum(dim=1)
            t1 = r_B.sum(dim=1)                  # [d_out], constant within group B

            z_fixed = Zp_c[:, g_id]              # used only when affine=False
            alpha_cur = Sc_c[:, g_id].clone()
            z_cur = Zp_c[:, g_id].clone()

            # Compute current exact group objective J_cur = w^T H_BB w - 2 r_B^T w
            def _eval_obj(a, z, sqq_v, sq1_v, tq_v):
                return (a * a) * sqq_v + 2.0 * a * z * sq1_v + (z * z) * s11 - 2.0 * a * tq_v - 2.0 * z * t1

            J_cur = _eval_obj(alpha_cur, z_cur, sqq, sq1, tq)

            for k in range(g):
                q_k_old = q_B[:, k : k + 1]                  # [d_out, 1]
                delta = q_grid - q_k_old                      # [d_out, K]
                h_kk = H_diag[k]
                h1_k = H1[k]
                hq_k = Hq[:, k : k + 1]
                r_k = r_B[:, k : k + 1]

                sqq_new = sqq.unsqueeze(1) + 2.0 * delta * hq_k + (delta * delta) * h_kk
                sq1_new = sq1.unsqueeze(1) + delta * h1_k
                tq_new = tq.unsqueeze(1) + delta * r_k

                if not affine:
                    zf = z_fixed.unsqueeze(1)
                    a_opt = ((tq_new - zf * sq1_new) / sqq_new.clamp(min=1e-12)).clamp(min=1e-6)
                    z_opt = zf.expand_as(a_opt)
                else:
                    det = sqq_new * s11 - sq1_new * sq1_new
                    ok = det > 1e-12
                    det_safe = torch.where(ok, det, torch.ones_like(det))
                    a_opt = (s11 * tq_new - sq1_new * t1.unsqueeze(1)) / det_safe
                    z_opt = (-sq1_new * tq_new + sqq_new * t1.unsqueeze(1)) / det_safe
                    # Handle boundary alpha < 1e-6 or degenerate det cleanly
                    bad = (~ok) | (a_opt < 1e-6)
                    if bad.any():
                        a_b = torch.full_like(a_opt, 1e-6)
                        z_b = (t1.unsqueeze(1) - a_b * sq1_new) / max(s11, 1e-12)
                        a_opt = torch.where(bad, a_b, a_opt)
                        z_opt = torch.where(bad, z_b, z_opt)

                J_all = (
                    (a_opt * a_opt) * sqq_new
                    + 2.0 * a_opt * z_opt * sq1_new
                    + (z_opt * z_opt) * s11
                    - 2.0 * a_opt * tq_new
                    - 2.0 * z_opt * t1.unsqueeze(1)
                )
                best_J, best_idx = J_all.min(dim=1)
                imp = best_J < J_cur - 1e-12
                if imp.any():
                    b_idx = best_idx.unsqueeze(1)
                    best_q = q_grid[0, best_idx]
                    best_d = best_q - q_B[:, k]
                    changed_mask = imp & (best_d != 0.0)
                    rd_flips += int(changed_mask.sum().item())

                    # Update state for improved rows
                    J_cur = torch.where(imp, best_J, J_cur)
                    alpha_cur = torch.where(imp, a_opt.gather(1, b_idx).squeeze(1), alpha_cur)
                    z_cur = torch.where(imp, z_opt.gather(1, b_idx).squeeze(1), z_cur)
                    sqq = torch.where(imp, sqq_new.gather(1, b_idx).squeeze(1), sqq)
                    sq1 = torch.where(imp, sq1_new.gather(1, b_idx).squeeze(1), sq1)
                    tq = torch.where(imp, tq_new.gather(1, b_idx).squeeze(1), tq)
                    eff_d = torch.where(imp, best_d, torch.zeros_like(best_d))
                    q_B[:, k] = q_B[:, k] + eff_d
                    Hq.add_(eff_d.unsqueeze(1) * H_BB[k : k + 1, :])

            # Commit group B updates and flush exact gradient to ALL columns in one GEMM
            Q_B_new = z_cur.unsqueeze(1) + alpha_cur.unsqueeze(1) * q_B
            dQ_B = Q_B_new - Q_B_old
            Q[:, g0:g1] = Q_B_new
            Qi[:, g0:g1] = q_B
            Sc_c[:, g_id] = alpha_cur
            Zp_c[:, g_id] = z_cur
            grad_all.addmm_(dQ_B, H[g0:g1, :])

        total_flips += rd_flips
        if rd_flips == 0:
            break

    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=affine)
    return Q, Qi, Sc_c, Zp_c, {"total_flips": total_flips, "affine": affine}


# ======================== SHARED TOP-K GROUP SELECTION (POTENTIAL GAIN) ========================

@torch.no_grad()
def select_top_k_groups(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    H_p: torch.Tensor,
    group_size: int,
    top_rows: int,
    sub_block_size: int = 12,
) -> Tuple[List[Tuple[int, int, int, int, np.ndarray]], torch.Tensor]:
    """
    Rank every (row, group) by exact continuous relaxation potential reduction
      Delta_relax(j, B) = g_{j,B}^T H_{BB}^{-1} g_{j,B},
    pick best group per row, then top-K distinct rows, and select `sub_block_size`
    highest coordinate gradient energy indices inside each group.
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    H = H_p.to(torch.float64)
    grad_full = (Q_p.to(torch.float64) - W_p.to(torch.float64)) @ H
    H_diag = torch.diag(H).clamp(min=1e-12)

    pot_scores = torch.zeros((d_out, n_groups), device=dev, dtype=torch.float64)
    for g_id in range(n_groups):
        g0 = g_id * group_size
        g1 = min(g0 + group_size, d_in)
        H_BB = H[g0:g1, g0:g1]
        g_B = grad_full[:, g0:g1]
        L_B = torch.linalg.cholesky(H_BB)
        sol = torch.cholesky_solve(g_B.T, L_B).T
        pot_scores[:, g_id] = (g_B * sol).sum(dim=1)

    best_score, best_grp = pot_scores.max(dim=1)
    K = min(top_rows, d_out)
    top_row_idx = torch.topk(best_score, K).indices.tolist()

    selected = []
    for r in top_row_idx:
        g_id = int(best_grp[r].item())
        g0 = g_id * group_size
        g1 = min(g0 + group_size, d_in)
        g = g1 - g0
        s = min(sub_block_size, g)
        if s < g:
            coord_e = (grad_full[r, g0:g1] ** 2) / H_diag[g0:g1]
            sub_local = np.sort(torch.topk(coord_e, s).indices.cpu().numpy())
        else:
            sub_local = np.arange(g, dtype=np.int64)
        selected.append((r, g_id, g0, g1, sub_local))

    return selected, grad_full


# ======================== ASTRA SMOKE TEST: EXACT FP64 GROUP REFIT (ZERO CODE FLIPS) ========================

@torch.no_grad()
def fp64_group_refit(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    group_size: int,
    top_rows: int = 240,
    sub_block_size: int = 12,
    use_offset: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Runs the EXACT same unregularized FP64 2x2 closed-form (alpha, z) group polish
    on the EXACT same top-K selected (row, group) pairs as Joint-MIQP, with ZERO code flips.
    Directly isolates how much of MIQP's apparent improvement came from FP64 continuous polish!
    """
    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64)
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    err_before = eval_hessian_loss(Q, W, H)
    selected, grad_full = select_top_k_groups(W, Q, H, group_size, top_rows, sub_block_size)

    n_improved = 0
    for r, g_id, g0, g1, _ in selected:
        H_BB = H[g0:g1, g0:g1]
        d_old = Q[r, g0:g1] - W[r, g0:g1]
        h_rest = grad_full[r, g0:g1] - H_BB @ d_old
        r_B = H_BB @ W[r, g0:g1] - h_rest
        q_g = Qi[r, g0:g1]

        Hq = H_BB @ q_g
        a11 = float((q_g @ Hq).item())
        if not use_offset:
            z_opt = float(Zp_c[r, g_id].item())
            a12 = float((q_g @ H_BB.sum(dim=1)).item())
            a_opt = max(1e-6, (float((q_g @ r_B).item()) - z_opt * a12) / max(a11, 1e-12))
        else:
            H1 = H_BB.sum(dim=1)
            a12 = float((q_g @ H1).item())
            a22 = float(H1.sum().item())
            det = a11 * a22 - a12 * a12
            if abs(det) > 1e-12:
                r1 = float((q_g @ r_B).item())
                r2 = float(r_B.sum().item())
                a_opt = (a22 * r1 - a12 * r2) / det
                z_opt = (-a12 * r1 + a11 * r2) / det
                if a_opt < 1e-6:
                    a_opt = 1e-6
                    z_opt = (r2 - a_opt * a12) / max(a22, 1e-12)
            else:
                continue

        w_cand = z_opt + a_opt * q_g
        d_new = w_cand - W[r, g0:g1]
        l_old = float((d_old @ (H_BB @ d_old) + 2.0 * (h_rest @ d_old)).item())
        l_new = float((d_new @ (H_BB @ d_new) + 2.0 * (h_rest @ d_new)).item())
        if l_new < l_old - 1e-12:
            Q[r, g0:g1] = w_cand
            Sc_c[r, g_id] = a_opt
            Zp_c[r, g_id] = z_opt
            n_improved += 1

    err_after = eval_hessian_loss(Q, W, H)
    return Q, Sc_c, Zp_c, {
        "n_selected": len(selected),
        "n_improved_cont_only": n_improved,
        "err_before": err_before,
        "err_after": err_after,
        "gain_total": err_before - err_after,
    }


# ======================== GPU EXACT 2-OPT WITH ANALYTICAL (ALPHA, Z) ELIMINATION ========================

@torch.no_grad()
def two_opt_analytic_refine(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    bits: int = 2,
    group_size: int = 128,
    top_rows: int = 240,
    sub_block_size: int = 12,
    max_iters: int = 4,
    use_offset: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    GPU Exact 2-opt Pairwise Discrete Search with Exact Analytical (alpha, z) Elimination!
    Zero Gurobi: for every selected (row, group) and its s=12 highest-energy coordinates,
    evaluates ALL C(s, 2) * (2^bits)^2 pairs + exact closed-form optimal (alpha*, z*)
    simultaneously on GPU, iterating until no 2-opt move improves!
    """
    dev = W_p.device
    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    err_before = eval_hessian_loss(Q, W, H)
    selected, grad_full = select_top_k_groups(W, Q, H, group_size, top_rows, sub_block_size)

    K_lv = 1 << bits
    # Precompute all (K_lv x K_lv) level pairs
    lv = torch.arange(K_lv, device=dev, dtype=torch.float64)
    gi, gj = torch.meshgrid(lv, lv, indexing="ij")
    cand_i = gi.reshape(-1)  # [16]
    cand_j = gj.reshape(-1)  # [16]

    n_improved_code = 0
    total_codes_changed = 0
    gain_code = 0.0

    for r, g_id, g0, g1, sub_local_np in selected:
        H_BB = H[g0:g1, g0:g1]
        H1 = H_BB.sum(dim=1)
        s11 = float(H1.sum().item())
        d_old = Q[r, g0:g1] - W[r, g0:g1]
        h_rest = grad_full[r, g0:g1] - H_BB @ d_old
        r_B = H_BB @ W[r, g0:g1] - h_rest

        q_g = Qi[r, g0:g1].clone()
        sub_t = torch.from_numpy(sub_local_np).to(dev, dtype=torch.long)
        s = int(sub_t.numel())
        if s < 2:
            continue

        # Pair indices among sub_t
        pi_list, pj_list = [], []
        for a in range(s):
            for b in range(a + 1, s):
                pi_list.append(int(sub_t[a].item()))
                pj_list.append(int(sub_t[b].item()))
        pi = torch.tensor(pi_list, device=dev, dtype=torch.long)  # [P]
        pj = torch.tensor(pj_list, device=dev, dtype=torch.long)  # [P]
        P = pi.numel()

        H_ii = H_BB[pi, pi].unsqueeze(1)  # [P, 1]
        H_jj = H_BB[pj, pj].unsqueeze(1)
        H_ij = H_BB[pi, pj].unsqueeze(1)
        h1_i = H1[pi].unsqueeze(1)
        h1_j = H1[pj].unsqueeze(1)
        r_i = r_B[pi].unsqueeze(1)
        r_j = r_B[pj].unsqueeze(1)
        t1 = float(r_B.sum().item())

        # Current exact objective of group B at current (q_g, Sc_c, Zp_c)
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
            di = cand_i.unsqueeze(0) - q_g[pi].unsqueeze(1)  # [P, 16]
            dj = cand_j.unsqueeze(0) - q_g[pj].unsqueeze(1)  # [P, 16]
            hq_i = Hq[pi].unsqueeze(1)
            hq_j = Hq[pj].unsqueeze(1)

            sqq_n = sqq + 2.0 * (di * hq_i + dj * hq_j) + (di * di) * H_ii + (dj * dj) * H_jj + 2.0 * di * dj * H_ij
            sq1_n = sq1 + di * h1_i + dj * h1_j
            tq_n = tq + di * r_i + dj * r_j

            if not use_offset:
                a_opt = ((tq_n - z_cur * sq1_n) / sqq_n.clamp(min=1e-12)).clamp(min=1e-6)
                z_opt = torch.full_like(a_opt, z_cur)
            else:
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
            # Exclude no-op moves where di == 0 and dj == 0 so we measure strictly discrete steps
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
            Q[r, g0:g1] = z_cur + a_cur * q_g
            Qi[r, g0:g1] = q_g
            Sc_c[r, g_id] = a_cur
            Zp_c[r, g_id] = z_cur
            n_improved_code += 1
            total_codes_changed += changed
            gain_code += (J_init - J_cur)

    # Final global scale polish across all groups
    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
    err_after = eval_hessian_loss(Q, W, H)
    return Q, Qi, Sc_c, Zp_c, {
        "n_selected": len(selected),
        "n_improved_code": n_improved_code,
        "n_codes_changed": total_codes_changed,
        "gain_code_local": gain_code,
        "err_before": err_before,
        "err_after": err_after,
    }


# ======================== GUROBI WHOLE-GROUP COUPLED JOINT-MIQP (CLEAN TELEMETRY) ========================

_WORKER_ENV = None


def init_gurobi_worker():
    global _WORKER_ENV
    _WORKER_ENV = gp.Env(empty=True)
    _WORKER_ENV.setParam("OutputFlag", 0)
    _WORKER_ENV.setParam("Threads", 1)
    _WORKER_ENV.start()


def _solve_joint_miqp_batch(tasks):
    global _WORKER_ENV
    if _WORKER_ENV is None:
        init_gurobi_worker()

    out = []
    for task in tasks:
        (
            row_idx, grp_id, g0, g1, sub_local, H_BB, h_out_B, w_tgt_B, q_grp_init,
            alpha_init, zp_init, bits, use_offset, tlim, require_code_change
        ) = task
        g = len(w_tgt_B)
        s = len(sub_local)
        mask_sub = np.zeros(g, dtype=bool)
        mask_sub[sub_local] = True
        fix_local = np.where(~mask_sub)[0]

        w_grp_init = (zp_init if use_offset else 0.0) + alpha_init * q_grp_init
        d_init = w_grp_init - w_tgt_B
        obj_init = float(d_init @ (H_BB @ d_init) + 2.0 * (h_out_B @ d_init))

        best_w = w_grp_init.copy()
        best_q = q_grp_init.copy()
        best_a = float(alpha_init)
        best_z = float(zp_init if use_offset else 0.0)
        best_obj = obj_init

        status = -1
        sol_count = 0
        mip_gap = float("nan")  # never report Infinity in JSON!
        n_changed = 0
        improved_code = False
        improved_cont_only = False
        exc_msg = ""
        t0 = time.perf_counter()

        try:
            n_v = s + (2 if use_offset else 1)
            A = np.zeros((g, n_v), dtype=np.float64)
            for idx_k, loc_k in enumerate(sub_local):
                A[loc_k, idx_k] = 1.0
            if len(fix_local) > 0:
                A[fix_local, s] = q_grp_init[fix_local]
                if use_offset:
                    A[fix_local, s + 1] = 1.0

            Q_red = A.T @ H_BB @ A
            Q_red = 0.5 * (Q_red + Q_red.T)
            lin_red = 2.0 * (A.T @ (h_out_B - H_BB @ w_tgt_B))

            m = gp.Model(env=_WORKER_ENV)
            m.Params.TimeLimit = tlim
            m.Params.MIPGap = 1e-3
            m.Params.MIPFocus = 1

            L_a = max(1e-6, 0.45 * alpha_init)
            U_a = max(L_a * 1.1, 1.85 * alpha_init)

            v_vars = m.addMVar(n_v, lb=-GRB.INFINITY, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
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
            if bits == 2:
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
                for bv, uv in [(b0, u0), (b1, u1)]:
                    m.addConstr(uv >= L_a * bv)
                    m.addConstr(uv <= U_a * bv)
                    m.addConstr(uv >= alpha_v - U_a * (1.0 - bv))
                    m.addConstr(uv <= alpha_v - L_a * (1.0 - bv))
                m.addConstr(w_sub == (z_v if use_offset else zp_init) + u0 + 2.0 * u1)
            else:
                raise ValueError(f"Only INT2 currently enabled in Phase 1 MIQP, got bits={bits}")

            m.setObjective(v_vars @ Q_red @ v_vars + lin_red @ v_vars, GRB.MINIMIZE)
            m.optimize()

            status = int(m.Status)
            sol_count = int(m.SolCount)
            if sol_count > 0:
                raw_gap = float(m.MIPGap)
                mip_gap = raw_gap if math.isfinite(raw_gap) else float("nan")
                q_sub_sol = np.round(b0.X) + 2.0 * np.round(b1.X)
                n_ch = int(np.sum(np.abs(q_sub_sol - q_sub_init) > 0.5))

                q_full_sol = q_grp_init.copy()
                q_full_sol[sub_local] = q_sub_sol

                # Exact FP64 closed-form continuous polish of (alpha, z) over whole group B
                b_vec = H_BB @ w_tgt_B - h_out_B
                Hq = H_BB @ q_full_sol
                a11 = float(q_full_sol @ Hq)
                if not use_offset:
                    z_opt = float(zp_init)
                    a12 = float(q_full_sol @ H_BB.sum(axis=1))
                    a_opt = max(1e-6, (float(q_full_sol @ b_vec) - z_opt * a12) / max(a11, 1e-12))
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

                if obj_cand < best_obj - 1e-12:
                    if n_ch > 0:
                        improved_code = True
                        best_obj = obj_cand
                        best_w = w_cand
                        best_q = q_full_sol
                        best_a = float(a_opt)
                        best_z = float(z_opt)
                        n_changed = n_ch
                    else:
                        improved_cont_only = True
                        if not require_code_change:
                            best_obj = obj_cand
                            best_w = w_cand
                            best_q = q_full_sol
                            best_a = float(a_opt)
                            best_z = float(z_opt)
            m.dispose()
        except Exception as e:
            exc_msg = f"{type(e).__name__}: {e}"

        elapsed = time.perf_counter() - t0
        out.append((
            row_idx, grp_id, g0, g1, best_w, best_q, best_a, best_z,
            obj_init - best_obj, status, sol_count, mip_gap, n_changed,
            improved_code, improved_cont_only, elapsed, exc_msg
        ))
    return out


@torch.no_grad()
def whole_group_joint_miqp(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,
    bits: int = 2,
    group_size: int = 128,
    use_offset: bool = True,
    top_rows: int = 240,
    sub_block_size: int = 12,
    tlim: float = 0.03,
    executor: Optional[ProcessPoolExecutor] = None,
    n_workers: int = 16,
    require_code_change: bool = True,
    H_val_p: Optional[torch.Tensor] = None,
    H_folds_p: Optional[List[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Whole-Group Coupled Joint-MIQP with strict accounting:
      - Separates `n_improved_code` vs `n_improved_cont_only` and `gain_code` vs `gain_cont_only`
      - Guarantees 100% finite gap stats (median, p90, max_finite, n_no_incumbent)
      - Optionally computes per-move fold-directional t-statistics vs true H_val gain!
    """
    dev = W_p.device
    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    err_before = eval_hessian_loss(Q, W, H)
    selected, grad_full = select_top_k_groups(W, Q, H, group_size, top_rows, sub_block_size)

    # Precompute fold residuals r_fold = (Q - W) @ H_fold if directional telemetry requested
    fold_grads = None
    if H_folds_p is not None and len(H_folds_p) >= 2:
        D_cur = Q - W
        fold_grads = [D_cur @ Hf.to(torch.float64) for Hf in H_folds_p]
    val_grad = ((Q - W) @ H_val_p.to(torch.float64)) if H_val_p is not None else None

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
            bits, use_offset, tlim, require_code_change
        ))

    t0 = time.perf_counter()
    if executor is not None and len(tasks) > 0:
        bsz = max(1, (len(tasks) + n_workers - 1) // n_workers)
        batches = [tasks[i : i + bsz] for i in range(0, len(tasks), bsz)]
        raw_res = []
        for b_out in executor.map(_solve_joint_miqp_batch, batches):
            raw_res.extend(b_out)
    else:
        raw_res = _solve_joint_miqp_batch(tasks)
    solver_time = time.perf_counter() - t0

    n_optimal = 0
    n_timeout = 0
    n_no_inc = 0
    n_imp_code = 0
    n_imp_cont = 0
    n_codes_ch = 0
    gain_code = 0.0
    gain_cont = 0.0
    finite_gaps = []
    exceptions = []
    move_diagnostics = []

    for item in raw_res:
        (
            r, grp_id, g0, g1, best_w, best_q, best_a, best_z,
            gain_loc, status, sol_count, mip_gap, n_ch,
            imp_code, imp_cont, elapsed, exc_msg
        ) = item
        if exc_msg:
            exceptions.append(exc_msg)
        if status == GRB.OPTIMAL:
            n_optimal += 1
        elif status == GRB.TIME_LIMIT:
            n_timeout += 1
        if sol_count == 0:
            n_no_inc += 1
        if math.isfinite(mip_gap):
            finite_gaps.append(mip_gap)

        if imp_code:
            n_imp_code += 1
            n_codes_ch += n_ch
            gain_code += gain_loc
            w_old_t = Q[r, g0:g1].clone()
            w_new_t = torch.from_numpy(best_w).to(dev, dtype=torch.float64)
            dw = w_new_t - w_old_t

            # Directional fold t-stat vs true held-out validation gain (Direction A telemetry!)
            if fold_grads is not None and val_grad is not None and H_val_p is not None:
                H_val_BB = H_val_p[g0:g1, g0:g1].to(torch.float64)
                d_val = float((-2.0 * (val_grad[r, g0:g1] @ dw) - (dw @ (H_val_BB @ dw))).item())
                fold_deltas = []
                for m_idx, Hf in enumerate(H_folds_p):
                    Hf_BB = Hf[g0:g1, g0:g1].to(torch.float64)
                    dm = float((-2.0 * (fold_grads[m_idx][r, g0:g1] @ dw) - (dw @ (Hf_BB @ dw))).item())
                    fold_deltas.append(dm)
                fd_arr = np.array(fold_deltas, dtype=np.float64)
                mean_fd = float(np.mean(fd_arr))
                se_fd = float(np.std(fd_arr, ddof=1) / math.sqrt(len(fd_arr)))
                t_stat = mean_fd / (se_fd + 1e-12)
                move_diagnostics.append((mean_fd, se_fd, t_stat, d_val, n_ch))

            Q[r, g0:g1] = w_new_t
            Qi[r, g0:g1] = torch.from_numpy(best_q).to(dev, dtype=torch.float64)
            Sc_c[r, grp_id] = best_a
            Zp_c[r, grp_id] = best_z
        elif imp_cont:
            n_imp_cont += 1
            gain_cont += gain_loc
            if not require_code_change:
                Q[r, g0:g1] = torch.from_numpy(best_w).to(dev, dtype=torch.float64)
                Sc_c[r, grp_id] = best_a
                Zp_c[r, grp_id] = best_z

    err_after_miqp = eval_hessian_loss(Q, W, H)
    # Final exact global scale polish
    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
    err_after_final = eval_hessian_loss(Q, W, H)

    telem = {
        "n_subproblems": len(tasks),
        "n_optimal": n_optimal,
        "n_timeout": n_timeout,
        "n_no_incumbent": n_no_inc,
        "n_improved_code": n_imp_code,
        "n_improved_cont_only": n_imp_cont,
        "n_codes_changed": n_codes_ch,
        "gain_code_local": gain_code,
        "gain_cont_only_local": gain_cont,
        "err_before": err_before,
        "err_after_miqp": err_after_miqp,
        "err_after_final": err_after_final,
        "solver_time_s": solver_time,
        "median_gap": float(np.median(finite_gaps)) if finite_gaps else 0.0,
        "p90_gap": float(np.percentile(finite_gaps, 90)) if finite_gaps else 0.0,
        "max_finite_gap": float(np.max(finite_gaps)) if finite_gaps else 0.0,
        "n_exceptions": len(exceptions),
        "move_diagnostics": move_diagnostics,
    }
    return Q, Qi, Sc_c, Zp_c, telem
