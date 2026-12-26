"""
Core quantization & discrete refinement algorithms for Phase 1 Go/No-Go and ICML 2027 Direction A:
  1. strong_gptq             : Strong GPTQ (actorder + MSE clipping grid search; INT2 / INT3)
  2. global_scale_qp         : Exact FP64 coupled row-wise (alpha, z) QP with KKT positivity projection
                               (and exact centered w = alpha*(q - z_int) mode when use_offset=False!)
  3. cd_converged            : Sync-free block-lazy GPU 1-opt CD run to convergence + global_scale_qp
  4. fp64_group_refit        : Astra smoke test — exact FP64 (alpha, z) polish on top-K groups, ZERO code flips
  5. jarq_official           : Faithful JARQ (Wang et al. 2026): fixed z_int (w = alpha*(q - z_int)),
                               joint scale LS + bounded Babai multi-coordinate proposals
  6. jointq_refine           : Faithful JointQ (Kimura & Ichikawa 2026): 1-opt with exact closed-form
                               alpha elimination on w = alpha*(q - z_int) [affine=False],
                               OR JointQ-Affine eliminating BOTH (alpha, z) analytically [affine=True]!
  7. two_opt_analytic_refine : GPU exact 2-opt pairwise search with exact profiled (alpha, z) elimination
  8. whole_group_joint_miqp  : Gurobi Whole-Group Coupled Joint-MIQP with clean finite telemetry & fold-directional logging
  9. walsh_hadamard_rotate   : Orthogonal block Walsh-Hadamard transform (QuaRot-style incoherence test)

Precision policy (RTX 5090 optimal):
  - Disable TF32 (exact IEEE FP32) for bulk GPU matmuls (15x faster than GeForce FP64, 7-digit accuracy >> BF16's 2.4 digits)
  - Keep FP64 strictly for Hessian accumulation, Cholesky factorizations, linear QP solves,
    FP64 group polish, 2-opt, Gurobi MIQP, and exact objective evaluations!
"""

import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ======================== ORTHOGONAL HADAMARD ROTATION (QUAROT-STYLE) ========================

def _largest_pow2_divisor(n: int) -> int:
    p = 1
    while n % (p * 2) == 0:
        p *= 2
    return p


@torch.no_grad()
def hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    H = torch.ones((1, 1), device=device, dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


@torch.no_grad()
def apply_block_hadamard_right(X: torch.Tensor, block_size: int) -> torch.Tensor:
    d = X.shape[-1]
    b = min(block_size, _largest_pow2_divisor(d))
    if b <= 1:
        return X
    H_b = hadamard_matrix(b, X.device, X.dtype)
    orig_shape = X.shape
    return (X.reshape(-1, d // b, b) @ H_b).reshape(orig_shape)


@torch.no_grad()
def apply_block_hadamard_hessian(H: torch.Tensor, block_size: int) -> torch.Tensor:
    d = H.shape[0]
    b = min(block_size, _largest_pow2_divisor(d))
    if b <= 1:
        return H
    H_b = hadamard_matrix(b, H.device, torch.float32)
    nb = d // b
    H4 = H.to(torch.float32).reshape(nb, b, nb, b)
    H4 = torch.einsum("ij,ajbk->aibk", H_b, H4)
    H4 = torch.einsum("aibk,kl->aibl", H4, H_b)
    return H4.reshape(d, d).to(H.dtype)


# ======================== STRONG GPTQ (INT2 / INT3, ACTORDER + MSE CLIP) ========================

@torch.no_grad()
def find_group_params_mse(
    W_g: torch.Tensor,
    bits: int,
    n_grid: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric per-row MSE-optimal clipping grid search for uniform INT`bits`."""
    maxq = float((1 << bits) - 1)
    W32 = W_g.to(torch.float32)
    w_min = W32.min(dim=1).values.clamp(max=0.0)
    w_max = W32.max(dim=1).values.clamp(min=0.0)
    best_err = torch.full_like(w_min, float("inf"))
    best_sc = ((w_max - w_min) / maxq).clamp(min=1e-6)
    best_zp = w_min.clone()
    for i in range(n_grid):
        p = 1.0 - (i / float(n_grid)) * 0.45
        lo = w_min * p
        hi = w_max * p
        sc = ((hi - lo) / maxq).clamp(min=1e-6)
        q = torch.clamp(torch.round((W32 - lo.unsqueeze(1)) / sc.unsqueeze(1)), 0.0, maxq)
        err = ((lo.unsqueeze(1) + sc.unsqueeze(1) * q) - W32).pow(2).sum(dim=1)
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
    Strong GPTQ (actorder=True + MSE clipping grid search).
    Exact FP64 Cholesky inverse + exact IEEE FP32 block-OBS loop (12x faster on RTX 5090,
    numerically indistinguishable from FP64 at BF16 precision!).
    """
    dev = W0.device
    d_out, d_in = W0.shape
    maxq = float((1 << bits) - 1)

    H = H_raw.to(dtype=torch.float64).clone()
    dead = torch.diag(H) == 0.0
    H[dead, dead] = 1.0
    W = W0.to(dtype=torch.float32).clone()
    W[:, dead] = 0.0

    damp = damping_rel * float(torch.mean(torch.diag(H)).item())
    if damp <= 0.0:
        damp = 1e-6
    diag_idx = torch.arange(d_in, device=dev)
    H[diag_idx, diag_idx] += damp

    perm = torch.argsort(torch.diag(H), descending=True) if actorder else torch.arange(d_in, device=dev)
    invperm = torch.argsort(perm)

    W_p = W[:, perm].clone()
    H_p = H[perm][:, perm].clone()

    # Exact Cholesky inverse in FP64
    jitter = 0.0
    for _ in range(6):
        try:
            L = torch.linalg.cholesky(H_p + jitter * torch.eye(d_in, device=dev, dtype=torch.float64))
            Hinv = torch.cholesky_inverse(L)
            Hinv_chol = torch.linalg.cholesky(Hinv, upper=True).to(torch.float32)
            break
        except RuntimeError:
            jitter = max(1e-6 * damp, jitter * 10.0) if jitter > 0 else 1e-4 * damp
    else:
        raise RuntimeError("Cholesky factorization failed even after 6 adaptive damping steps.")

    if jitter > 0.0:
        H_p[diag_idx, diag_idx] += jitter

    n_groups = (d_in + group_size - 1) // group_size
    Sc = torch.empty((d_out, n_groups), device=dev, dtype=torch.float32)
    Zp = torch.empty((d_out, n_groups), device=dev, dtype=torch.float32)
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
                W_g = (
                    torch.cat([W1[:, j : min(cnt, g_end - i1)], W_work[:, i2:g_end]], dim=1)
                    if g_end > i2
                    else W1[:, j : j + (g_end - col_idx)]
                )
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
        "W_p": W_p.to(torch.float64),
        "H_p": H_p,
        "Q_p": Q_p.to(torch.float64),
        "Qi_p": Qi_p.to(torch.float64),
        "Sc": Sc.to(torch.float64),
        "Zp": Zp.to(torch.float64),
        "perm": perm,
        "invperm": invperm,
    }


# ======================== EXACT QUADRATIC LOSS HELPER ========================

@torch.no_grad()
def eval_hessian_loss(Q_p: torch.Tensor, W_p: torch.Tensor, H_p: torch.Tensor) -> float:
    """Exact trace((Q - W) H (Q - W)^T) using IEEE FP32 GEMM + FP64 accumulation."""
    D32 = (Q_p - W_p).to(torch.float32)
    DH32 = D32 @ H_p.to(torch.float32)
    return float((D32.to(torch.float64) * DH32.to(torch.float64)).sum().item())


# ======================== GLOBAL ROW SCALE QP (EXACT FP64 SOLVE + KKT CHECK) ========================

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
    Coupled row-wise QP across ALL groups per row holding integer codes Qi_p fixed.
      - When `use_offset=True`: jointly solves for free (alpha_1..G, z_1..G) in w = z + alpha * q.
      - When `use_offset=False` (FAITHFUL JARQ / JointQ mode!): preserves the initial centered
        zero-point z_int = -Zp / Sc, solving for alpha_1..G in w = alpha * (q - z_int) so
        scaling alpha scales BOTH endpoints around z_int with zero artificial bias drift!
      - Uses exact IEEE FP32 for the bulk contraction (15x faster on RTX 5090) and exact FP64
        for the (2G x 2G) linear solve + active-set KKT projection!
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    Q = Q_p.to(torch.float64).clone()
    W32 = W_p.to(torch.float32)
    H32 = H_p.to(torch.float32)
    Sc_out = Sc.to(torch.float64).clone()
    Zp_out = Zp.to(torch.float64).clone()

    # Exact initial per-row loss
    D0 = (Q - W_p.to(torch.float64)).to(torch.float32)
    loss_row = (D0.to(torch.float64) * (D0 @ H32).to(torch.float64)).sum(dim=1)
    err_before = float(loss_row.sum().item())

    n_clipped = 0
    n_rows_improved = 0
    max_kkt_res = 0.0
    regime = "exact_joint_fp64solve"

    if d_in % group_size == 0 and n_groups <= 128:
        G, g = n_groups, group_size
        H_4d = H32.view(G, g, G, g)
        Qi_3d = Qi_p.to(torch.float32).view(d_out, G, g)
        HW_3d = (W32 @ H32).view(d_out, G, g)
        M_11_base = H_4d.sum(dim=(1, 3)).to(torch.float64)  # [G, G]
        chunk_r = 512

        # For use_offset=False (faithful JARQ/JointQ), center codes around z_int = -Zp / Sc!
        if not use_offset:
            z_int_3d = (-Zp_out / Sc_out.clamp(min=1e-12)).to(torch.float32).unsqueeze(2)  # [d_out, G, 1]
            q_eff_3d = Qi_3d - z_int_3d  # w = alpha * q_eff
        else:
            z_int_3d = None
            q_eff_3d = Qi_3d

        for r0 in range(0, d_out, chunk_r):
            r1 = min(r0 + chunk_r, d_out)
            rc = r1 - r0
            q_c = q_eff_3d[r0:r1]
            hw_c = HW_3d[r0:r1]

            # Fast exact IEEE FP32 contractions -> promote to FP64 for exact linear solve!
            qH = torch.einsum("rai,aibj->rabj", q_c, H_4d)
            M_qq = torch.einsum("rabj,rbj->rab", qH, q_c).to(torch.float64)
            rhs_q = (q_c * hw_c).sum(dim=2).to(torch.float64)

            if not use_offset:
                eye = torch.eye(G, device=dev, dtype=torch.float64).unsqueeze(0)
                M_full = M_qq + ridge * eye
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
                z_int_c = z_int_3d[r0:r1, :, 0].to(torch.float64)
                zp_new = -alpha_new * z_int_c
                Q_cand = (alpha_new.unsqueeze(2) * q_c.to(torch.float64)).reshape(rc, d_in)
            else:
                M_q1 = qH.sum(dim=3).to(torch.float64)
                M_11 = M_11_base.unsqueeze(0).expand(rc, G, G)
                rhs_1 = hw_c.sum(dim=2).to(torch.float64)
                M_full = torch.empty((rc, 2 * G, 2 * G), device=dev, dtype=torch.float64)
                M_full[:, :G, :G] = M_qq
                M_full[:, :G, G:] = M_q1
                M_full[:, G:, :G] = M_q1.transpose(1, 2)
                M_full[:, G:, G:] = M_11
                eye = torch.eye(2 * G, device=dev, dtype=torch.float64).unsqueeze(0)
                M_full = M_full + ridge * eye
                rhs_full = torch.cat([rhs_q, rhs_1], dim=1)
                theta = torch.linalg.solve(M_full, rhs_full.unsqueeze(2)).squeeze(2)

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
                            th[free] = torch.linalg.solve(A_ff, b_f)
                            th[:G] = th[:G].clamp(min=1e-6)
                        theta[i_loc] = th

                grad_kkt = torch.bmm(M_full, theta.unsqueeze(2)).squeeze(2) - rhs_full
                interior = torch.ones_like(theta, dtype=torch.bool)
                interior[:, :G] = theta[:, :G] > 1.01e-6
                if interior.any():
                    max_kkt_res = max(max_kkt_res, float(grad_kkt[interior].abs().max().item()))

                alpha_new = theta[:, :G]
                zp_new = theta[:, G:]
                Q_cand = (zp_new.unsqueeze(2) + alpha_new.unsqueeze(2) * q_c.to(torch.float64)).reshape(rc, d_in)

            D_c = (Q_cand - W_p[r0:r1].to(torch.float64)).to(torch.float32)
            loss_c = (D_c.to(torch.float64) * (D_c @ H32).to(torch.float64)).sum(dim=1)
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
        W = W_p.to(torch.float64)
        Qi = Qi_p.to(torch.float64)
        H = H_p.to(torch.float64)
        z_int_all = -Zp_out / Sc_out.clamp(min=1e-12)
        for _ in range(n_sweeps):
            for g_id in range(n_groups):
                g0 = g_id * group_size
                g1 = min(g0 + group_size, d_in)
                H_BB = H[g0:g1, g0:g1]
                D_full = (Q - W).to(torch.float32)
                h_rest = (D_full @ H32[:, g0:g1]).to(torch.float64) - (Q[:, g0:g1] - W[:, g0:g1]) @ H_BB
                b_mat = W[:, g0:g1] @ H_BB - h_rest
                if not use_offset:
                    q_g = Qi[:, g0:g1] - z_int_all[:, g_id : g_id + 1]
                    a11 = (q_g * (q_g @ H_BB)).sum(dim=1)
                    valid = a11 > 1e-12
                    a_new = torch.where(valid, ((q_g * b_mat).sum(dim=1) / a11.clamp(min=1e-12)).clamp(min=1e-6), Sc_out[:, g_id])
                    z_new = -a_new * z_int_all[:, g_id]
                    cand = a_new.unsqueeze(1) * q_g
                else:
                    q_g = Qi[:, g0:g1]
                    H1 = H_BB.sum(dim=1)
                    a11 = (q_g * (q_g @ H_BB)).sum(dim=1)
                    a12 = (q_g * H1.unsqueeze(0)).sum(dim=1)
                    a22 = float(H1.sum().item())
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

    err_after = eval_hessian_loss(Q, W_p, H_p)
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
    Sync-free block-lazy GPU 1-opt CD (exact IEEE FP32 bulk updates + FP64 global_scale_qp),
    running until convergence (early stop when round flips == 0) or `max_rounds`.
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    W32 = W_p.to(torch.float32)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    H32 = H_p.to(torch.float32)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    H_diag = torch.diag(H32)
    q_grid = torch.arange(1 << bits, device=dev, dtype=torch.float32).unsqueeze(0)
    total_flips = 0
    rounds_run = 0

    for rd in range(max_rounds):
        rounds_run = rd + 1
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
        Q32 = Q.to(torch.float32)
        Qi32 = Qi.to(torch.float32)
        Sc32 = Sc_c.to(torch.float32)
        Zp32 = Zp_c.to(torch.float32)
        grad_mat = (Q32 - W32) @ H32
        blk_sz = 128
        rd_flips = 0
        for b0 in range(0, d_in, blk_sz):
            b1 = min(b0 + blk_sz, d_in)
            nb = b1 - b0
            H_blk = H32[b0:b1, b0:b1]
            g_blk = grad_mat[:, b0:b1].clone()
            delta_blk = torch.zeros((d_out, nb), device=dev, dtype=torch.float32)

            for loc in range(nb):
                j = b0 + loc
                g_id = j // group_size
                sc_j = Sc32[:, g_id : g_id + 1]
                zp_j = Zp32[:, g_id : g_id + 1]
                h_jj = H_diag[j]
                g_j = g_blk[:, loc : loc + 1]
                q_old = Q32[:, j : j + 1]

                w_cands = zp_j + sc_j * q_grid
                dw_all = w_cands - q_old
                d_obj = h_jj * (dw_all * dw_all) + 2.0 * g_j * dw_all
                best_d, best_idx = d_obj.min(dim=1)
                imp = best_d < -1e-9
                best_dw = torch.where(imp, dw_all.gather(1, best_idx.unsqueeze(1)).squeeze(1), torch.zeros(d_out, device=dev, dtype=torch.float32))
                best_qi = torch.where(imp, q_grid[0, best_idx], Qi32[:, j])
                rd_flips += int((best_qi != Qi32[:, j]).sum().item())

                Q32[:, j] += best_dw
                Qi32[:, j] = best_qi
                delta_blk[:, loc] = best_dw
                if loc + 1 < nb:
                    g_blk[:, loc + 1 :].add_(best_dw.unsqueeze(1) * H_blk[loc : loc + 1, loc + 1 :])

            if b1 < d_in:
                grad_mat[:, b1:].addmm_(delta_blk, H32[b0:b1, b1:])

        Q = Q32.to(torch.float64)
        Qi = Qi32.to(torch.float64)
        total_flips += rd_flips
        if rd_flips == 0:
            break

    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
    return Q, Qi, Sc_c, Zp_c, {"rounds_run": rounds_run, "total_flips": total_flips}


# ======================== FAITHFUL JARQ (WANG ET AL. 2026: FIXED z_int + JOINT SCALE + BOUNDED BABAI) ========================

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
    use_offset: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Faithful JARQ (Wang, Lyu & Chang, arXiv:2609.38599):
      Uses TRUE centered zero-point parameterization w = alpha * (q - z_int) (holding z_int = -Zp/Sc fixed):
        1. Joint least-squares fit of all group scales alpha_1..G.
        2. Bounded Babai nearest-plane multi-coordinate group proposals via Cholesky R_B of H_BB,
           accepting strictly when exact group reconstruction error decreases!
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    maxq = float((1 << bits) - 1)

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    W32 = W_p.to(torch.float32)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    H32 = H_p.to(torch.float32)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    # Exact FP64 Cholesky per group -> cast R_B to exact IEEE FP32 for fast Babai back-sub
    R_list = []
    for g_id in range(n_groups):
        g0 = g_id * group_size
        g1 = min(g0 + group_size, d_in)
        L_B = torch.linalg.cholesky(H[g0:g1, g0:g1])
        R_list.append(L_B.T.contiguous().to(torch.float32))

    total_groups_accepted = 0
    total_codes_changed = 0

    for rd in range(n_rounds):
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=use_offset)
        Q32 = Q.to(torch.float32)
        Qi32 = Qi.to(torch.float32)
        Sc32 = Sc_c.to(torch.float32)
        Zp32 = Zp_c.to(torch.float32)
        grad_all = (Q32 - W32) @ H32

        rd_acc = 0
        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            g = g1 - g0
            H_BB = H32[g0:g1, g0:g1]
            R_B = R_list[g_id]

            d_B_old = Q32[:, g0:g1] - W32[:, g0:g1]
            h_rest = grad_all[:, g0:g1] - d_B_old @ H_BB
            y_target = W32[:, g0:g1] @ R_B.T - torch.linalg.solve_triangular(
                R_B.T, h_rest.T, upper=False
            ).T

            sc_g = Sc32[:, g_id]
            zp_g = Zp32[:, g_id]

            w_prop = torch.empty((d_out, g), device=dev, dtype=torch.float32)
            qi_prop = torch.empty((d_out, g), device=dev, dtype=torch.float32)
            for k in range(g - 1, -1, -1):
                rhs_k = y_target[:, k]
                if k + 1 < g:
                    rhs_k = rhs_k - w_prop[:, k + 1 :] @ R_B[k, k + 1 :]
                w_cont_k = rhs_k / R_B[k, k]
                qi_k = torch.clamp(torch.round((w_cont_k - zp_g) / sc_g), 0.0, maxq)
                qi_prop[:, k] = qi_k
                w_prop[:, k] = zp_g + sc_g * qi_k

            d_B_new = w_prop - W32[:, g0:g1]
            loss_old = (d_B_old * (d_B_old @ H_BB)).sum(dim=1) + 2.0 * (d_B_old * h_rest).sum(dim=1)
            loss_new = (d_B_new * (d_B_new @ H_BB)).sum(dim=1) + 2.0 * (d_B_new * h_rest).sum(dim=1)
            imp = loss_new < loss_old - 1e-9
            if imp.any():
                dQ_B = torch.zeros((d_out, g), device=dev, dtype=torch.float32)
                dQ_B[imp] = w_prop[imp] - Q32[imp, g0:g1]
                changed = int((qi_prop[imp] != Qi32[imp, g0:g1]).sum().item())
                Q32[imp, g0:g1] = w_prop[imp]
                Qi32[imp, g0:g1] = qi_prop[imp]
                grad_all.addmm_(dQ_B, H32[g0:g1, :])
                rd_acc += int(imp.sum().item())
                total_codes_changed += changed

        Q = Q32.to(torch.float64)
        Qi = Qi32.to(torch.float64)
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
    affine: bool = True,
    n_rounds: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Faithful JointQ (Kimura & Ichikawa, arXiv:2611.20384) + JointQ-Affine extension:
      - `affine=False` (vanilla JointQ): holds centered zero-point z_int = -Zp/Sc fixed so
        w = alpha * (q - z_int), and for EVERY single-code flip q_k -> q'_k analytically
        eliminates optimal scale alpha*(q') in closed form!
      - `affine=True` (JointQ-Affine): for EVERY single-code flip q_k -> q'_k analytically
        eliminates BOTH (alpha*(q'), z*(q')) via exact 2x2 closed form!
      Runs in fast exact IEEE FP32 bulk updates with FP64 global_scale_qp between rounds (~15x faster!).
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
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

    # Centered integer zero-point for vanilla JointQ (affine=False)
    z_int_all = (-Zp_c / Sc_c.clamp(min=1e-12)).to(torch.float32)

    total_flips = 0
    for rd in range(n_rounds):
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=affine)
        Q32 = Q.to(torch.float32)
        Qi32 = Qi.to(torch.float32)
        Sc32 = Sc_c.to(torch.float32)
        Zp32 = Zp_c.to(torch.float32)
        grad_all = (Q32 - W32) @ H32
        rd_flips = 0

        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            g = g1 - g0
            H_BB = H32[g0:g1, g0:g1]
            H_diag = torch.diag(H_BB)
            H1 = H_BB.sum(dim=1)
            s11 = float(H1.sum().item())

            Q_B_old = Q32[:, g0:g1].clone()
            h_rest = grad_all[:, g0:g1] - (Q_B_old - W32[:, g0:g1]) @ H_BB
            r_B = W32[:, g0:g1] @ H_BB - h_rest

            if not affine:
                # Centered coordinates: q_eff = q - z_int, w = alpha * q_eff
                zi_g = z_int_all[:, g_id : g_id + 1]  # [d_out, 1]
                q_B = Qi32[:, g0:g1] - zi_g           # [d_out, g]
                Hq = q_B @ H_BB
                sqq = (q_B * Hq).sum(dim=1)
                tq = (q_B * r_B).sum(dim=1)
                alpha_cur = Sc32[:, g_id].clone()
                J_cur = (alpha_cur * alpha_cur) * sqq - 2.0 * alpha_cur * tq

                for k in range(g):
                    # Candidates in centered space: q_grid - zi_g
                    delta = (q_grid - zi_g) - q_B[:, k : k + 1]  # [d_out, K]
                    sqq_n = sqq.unsqueeze(1) + 2.0 * delta * Hq[:, k : k + 1] + (delta * delta) * H_diag[k]
                    tq_n = tq.unsqueeze(1) + delta * r_B[:, k : k + 1]
                    a_opt = (tq_n / sqq_n.clamp(min=1e-10)).clamp(min=1e-6)
                    J_all = (a_opt * a_opt) * sqq_n - 2.0 * a_opt * tq_n
                    best_J, best_idx = J_all.min(dim=1)
                    imp = best_J < J_cur - 1e-8
                    if imp.any():
                        b_idx = best_idx.unsqueeze(1)
                        best_d = delta.gather(1, b_idx).squeeze(1)
                        changed = imp & (best_d.abs() > 0.5)
                        rd_flips += int(changed.sum().item())
                        J_cur = torch.where(imp, best_J, J_cur)
                        alpha_cur = torch.where(imp, a_opt.gather(1, b_idx).squeeze(1), alpha_cur)
                        sqq = torch.where(imp, sqq_n.gather(1, b_idx).squeeze(1), sqq)
                        tq = torch.where(imp, tq_n.gather(1, b_idx).squeeze(1), tq)
                        eff_d = torch.where(imp, best_d, torch.zeros_like(best_d))
                        q_B[:, k] += eff_d
                        Hq.add_(eff_d.unsqueeze(1) * H_BB[k : k + 1, :])

                Q_B_new = alpha_cur.unsqueeze(1) * q_B
                Qi_B_new = torch.round(q_B + zi_g)
                z_cur = -alpha_cur * zi_g[:, 0]
            else:
                q_B = Qi32[:, g0:g1].clone()
                Hq = q_B @ H_BB
                sqq = (q_B * Hq).sum(dim=1)
                sq1 = (q_B * H1.unsqueeze(0)).sum(dim=1)
                tq = (q_B * r_B).sum(dim=1)
                t1 = r_B.sum(dim=1)
                alpha_cur = Sc32[:, g_id].clone()
                z_cur = Zp32[:, g_id].clone()
                J_cur = (
                    (alpha_cur * alpha_cur) * sqq
                    + 2.0 * alpha_cur * z_cur * sq1
                    + (z_cur * z_cur) * s11
                    - 2.0 * alpha_cur * tq
                    - 2.0 * z_cur * t1
                )

                for k in range(g):
                    delta = q_grid - q_B[:, k : k + 1]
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
                    imp = best_J < J_cur - 1e-8
                    if imp.any():
                        b_idx = best_idx.unsqueeze(1)
                        best_d = q_grid[0, best_idx] - q_B[:, k]
                        changed = imp & (best_d != 0.0)
                        rd_flips += int(changed.sum().item())
                        J_cur = torch.where(imp, best_J, J_cur)
                        alpha_cur = torch.where(imp, a_opt.gather(1, b_idx).squeeze(1), alpha_cur)
                        z_cur = torch.where(imp, z_opt.gather(1, b_idx).squeeze(1), z_cur)
                        sqq = torch.where(imp, sqq_n.gather(1, b_idx).squeeze(1), sqq)
                        sq1 = torch.where(imp, sq1_n.gather(1, b_idx).squeeze(1), sq1)
                        tq = torch.where(imp, tq_n.gather(1, b_idx).squeeze(1), tq)
                        eff_d = torch.where(imp, best_d, torch.zeros_like(best_d))
                        q_B[:, k] += eff_d
                        Hq.add_(eff_d.unsqueeze(1) * H_BB[k : k + 1, :])

                Q_B_new = z_cur.unsqueeze(1) + alpha_cur.unsqueeze(1) * q_B
                Qi_B_new = q_B

            dQ_B = Q_B_new - Q_B_old
            Q32[:, g0:g1] = Q_B_new
            Qi32[:, g0:g1] = Qi_B_new
            Sc32[:, g_id] = alpha_cur
            Zp32[:, g_id] = z_cur
            grad_all.addmm_(dQ_B, H32[g0:g1, :])

        Q = Q32.to(torch.float64)
        Qi = Qi32.to(torch.float64)
        Sc_c = Sc32.to(torch.float64)
        Zp_c = Zp32.to(torch.float64)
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
    dev = W_p.device
    d_out, d_in = W_p.shape
    n_groups = (d_in + group_size - 1) // group_size
    H = H_p.to(torch.float64)
    grad_full = ((Q_p - W_p).to(torch.float32) @ H_p.to(torch.float32)).to(torch.float64)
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
    lv = torch.arange(K_lv, device=dev, dtype=torch.float64)
    gi, gj = torch.meshgrid(lv, lv, indexing="ij")
    cand_i = gi.reshape(-1)
    cand_j = gj.reshape(-1)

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
            Q[r, g0:g1] = z_cur + a_cur * q_g
            Qi[r, g0:g1] = q_g
            Sc_c[r, g_id] = a_cur
            Zp_c[r, g_id] = z_cur
            n_improved_code += 1
            total_codes_changed += changed
            gain_code += (J_init - J_cur)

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
        mip_gap = float("nan")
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

                b_vec = H_BB @ w_tgt_B - h_out_B
                Hq = H_BB @ q_full_sol
                a11 = float(q_full_sol @ Hq)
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
    dev = W_p.device
    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    err_before = eval_hessian_loss(Q, W, H)
    selected, grad_full = select_top_k_groups(W, Q, H, group_size, top_rows, sub_block_size)

    fold_grads = None
    if H_folds_p is not None and len(H_folds_p) >= 2:
        D32 = (Q - W).to(torch.float32)
        fold_grads = [(D32 @ Hf.to(torch.float32)).to(torch.float64) for Hf in H_folds_p]
    val_grad = (((Q - W).to(torch.float32) @ H_val_p.to(torch.float32)).to(torch.float64)) if H_val_p is not None else None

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
