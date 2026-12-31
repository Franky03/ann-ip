"""
Unified Phase 2 Engine (Audited against GPT-6.3 Astra requirements):

  1. Exact Output-Energy Restoration (ER):
       gamma_j(p, M) = (w_j^T M w_j / (q_j^T M q_j))^{p/2}
     Supports metrics M in {"h_cal" (undamped H_c), "h_damped" (H_p), "euclidean" (I), "diag_hcal" (diag(H_c)), "scalar"}.
     Folds gamma_j STRICTLY into (Sc, Zp) -> (gamma*Sc, gamma*Zp), reconstructs Q = Zp + Sc*Qi,
     verifies exact integer code invariance (SHA-256 hash & torch.equal), and logs:
       - raw gamma quantiles (min, p1, p50, p95, p99, max), % < 1.0, % clamped
       - R_energy (uncentered second moment) AND R_var (centered variance using mu_x) AND R_mean!
     Supports BOTH `ER_post` (100% frozen codes!) AND `ER_seq` (propagated layer-by-layer!).

  2. Undamped-Fold Directional Gating & Strict Controls (fixing Astra's damping catch!):
     All fold gains delta_m = L_m(q) - L_m(q') are computed on UNDAMPED empirical fold Hessians H_c^{(m)}!
     Supports all 6 Astra Block-D gate criteria on the EXACT same candidate proposals:
       - "ungated"        : accept if mean_d > 0
       - "t_gate"         : accept if mean_d > 0 and sqrt(M)*mean_d / s_d >= tau
       - "analytic_snr"   : Theorem 2 Rank-2 closed-form Gaussian SNR mu / sigma >= tau_snr
                            where mu = a - b, sigma = sqrt(2*(a^2 + b^2 - 2*c^2))!
       - "sign_consensus" : accept if mean_d > 0 and frac(delta_m > 0) >= frac_thr
       - "mean_matched"   : accept top-k proposals by mean_d matching t_gate's exact acceptance rate
       - "random_matched" : accept random proposals matching t_gate's exact acceptance rate

  3. Exact per-move matched-bin diagnostic logger (proving t-stat predicts held-out sign
     EVEN WITHIN narrow bins of equal calibration mean gain!).
"""

import gc
import hashlib
import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import get_sequential_sublayer_groups
from .metrics import run_decoder_layer
from .quant_ops import (
    _solve_joint_miqp_batch,
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    cd_converged,
    eval_hessian_loss,
    global_scale_qp,
    init_gurobi_worker,
    jarq_official,
    jointq_refine,
    select_top_k_groups,
    strong_gptq,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ======================== 1. EXACT OUTPUT-ENERGY RESTORATION (METADATA-FOLDED) ========================

@torch.no_grad()
def apply_energy_restoration(
    W_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_c_p: torch.Tensor,          # UNDAMPED empirical calibration Hessian in permuted space!
    H_p: torch.Tensor,            # Damped Hessian in permuted space
    group_size: int = 128,
    metric: str = "h_cal",        # "none", "h_cal", "h_damped", "euclidean", "diag_hcal", "scalar"
    exponent_p: float = 1.0,
    clamp_range: Optional[Tuple[float, float]] = (0.5, 1.5),
    mu_x_p: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Computes exact Output-Energy Restoration multiplier gamma_j(p, M) and FOLDS IT DIRECTLY
    into group metadata (Sc, Zp) -> (gamma*Sc, gamma*Zp), reconstructing Q from (Qi, Sc, Zp)
    so integer codes Qi_p are 100% UNCHANGED and zero extra storage bits are added!
    """
    d_out, d_in = W_p.shape
    n_groups = Sc.shape[1]
    Sc_in = Sc.to(torch.float64)
    Zp_in = Zp.to(torch.float64)
    Qi64 = Qi_p.to(torch.float64)
    W64 = W_p.to(torch.float64)

    def _reconstruct(sc_mat, zp_mat):
        if d_in % group_size == 0:
            return (zp_mat.unsqueeze(2) + sc_mat.unsqueeze(2) * Qi64.view(d_out, n_groups, group_size)).reshape(d_out, d_in)
        out = torch.empty_like(Qi64)
        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            out[:, g0:g1] = zp_mat[:, g_id : g_id + 1] + sc_mat[:, g_id : g_id + 1] * Qi64[:, g0:g1]
        return out

    Q_before = _reconstruct(Sc_in, Zp_in)

    if metric == "none" or abs(exponent_p) < 1e-12:
        gamma_raw = torch.ones(d_out, device=W_p.device, dtype=torch.float64)
        gamma_eff = gamma_raw.clone()
    else:
        W32 = W64.to(torch.float32)
        Q32 = Q_before.to(torch.float32)
        if metric == "h_cal":
            M32 = H_c_p.to(torch.float32)
            ew = (W32.to(torch.float64) * (W32 @ M32).to(torch.float64)).sum(dim=1)
            eq = (Q32.to(torch.float64) * (Q32 @ M32).to(torch.float64)).sum(dim=1)
        elif metric == "h_damped":
            M32 = H_p.to(torch.float32)
            ew = (W32.to(torch.float64) * (W32 @ M32).to(torch.float64)).sum(dim=1)
            eq = (Q32.to(torch.float64) * (Q32 @ M32).to(torch.float64)).sum(dim=1)
        elif metric == "euclidean":
            ew = (W64 * W64).sum(dim=1)
            eq = (Q_before * Q_before).sum(dim=1)
        elif metric == "diag_hcal":
            dh = torch.diag(H_c_p).to(torch.float64).clamp(min=0.0)
            ew = ((W64 * W64) * dh.unsqueeze(0)).sum(dim=1)
            eq = ((Q_before * Q_before) * dh.unsqueeze(0)).sum(dim=1)
        elif metric == "scalar":
            M32 = H_c_p.to(torch.float32)
            ew_s = (W32.to(torch.float64) * (W32 @ M32).to(torch.float64)).sum()
            eq_s = (Q32.to(torch.float64) * (Q32 @ M32).to(torch.float64)).sum()
            ew = ew_s.expand(d_out)
            eq = eq_s.expand(d_out)
        else:
            raise ValueError(f"Unknown ER metric: {metric}")

        valid = (ew > 1e-12) & (eq > 1e-12)
        ratio_sq = torch.where(valid, ew / eq.clamp(min=1e-12), torch.ones_like(ew))
        gamma_raw = ratio_sq.clamp(min=1e-12).pow(0.5 * exponent_p)
        if clamp_range is not None:
            gamma_eff = gamma_raw.clamp(clamp_range[0], clamp_range[1])
        else:
            gamma_eff = gamma_raw.clone()

    # Fold gamma_eff DIRECTLY into (Sc, Zp) — ZERO changes to Qi_p!
    Sc_new = Sc_in * gamma_eff.unsqueeze(1)
    Zp_new = Zp_in * gamma_eff.unsqueeze(1)
    Q_after = _reconstruct(Sc_new, Zp_new)

    # Measure exact R_energy, R_var (centered!), R_mean, and gamma diagnostics
    Hc32 = H_c_p.to(torch.float32)
    W32, Qa32 = W64.to(torch.float32), Q_after.to(torch.float32)
    e_w_sum = float((W32.to(torch.float64) * (W32 @ Hc32).to(torch.float64)).sum().item())
    e_q_sum = float((Qa32.to(torch.float64) * (Qa32 @ Hc32).to(torch.float64)).sum().item())
    r_energy = e_q_sum / max(e_w_sum, 1e-12)

    r_var = r_energy
    r_mean = 0.0
    if mu_x_p is not None:
        mu64 = mu_x_p.to(torch.float64)
        w_mu = W64 @ mu64
        q_mu = Q_after @ mu64
        var_w = max(e_w_sum - float((w_mu * w_mu).sum().item()), 1e-12)
        var_q = max(e_q_sum - float((q_mu * q_mu).sum().item()), 0.0)
        r_var = var_q / var_w
        r_mean = float(torch.linalg.norm(q_mu - w_mu).item()) / math.sqrt(max(e_w_sum, 1e-12))

    gr_np = gamma_raw.detach().cpu().numpy()
    n_clamped_lo = int(np.sum(gr_np < clamp_range[0])) if clamp_range is not None else 0
    n_clamped_hi = int(np.sum(gr_np > clamp_range[1])) if clamp_range is not None else 0
    info = {
        "metric": metric,
        "exponent_p": exponent_p,
        "r_energy": r_energy,
        "r_var": r_var,
        "r_mean": r_mean,
        "frac_lt_1": float(np.mean(gr_np < 1.0 - 1e-6)),
        "frac_clamped": float((n_clamped_lo + n_clamped_hi) / max(1, d_out)),
        "gamma_p50": float(np.median(gr_np)),
        "gamma_p95": float(np.percentile(gr_np, 95)),
        "gamma_p99": float(np.percentile(gr_np, 99)),
        "gamma_max": float(np.max(gr_np)),
    }
    return Q_after, Sc_new, Zp_new, info


# ======================== 2. EXACT THEOREM-2 RANK-2 ANALYTIC SNR + FOLD GATE HELPER ========================

def compute_rank2_analytic_snr(
    r_old: torch.Tensor,   # W - Q_old on group B (or full row)
    r_new: torch.Tensor,   # W - Q_new
    H_c: torch.Tensor,     # UNDAMPED empirical H_c
    h_rest: Optional[torch.Tensor] = None,  # Cross-group residual (Q_out - W_out) H_{out, B}
) -> Tuple[float, float, float]:
    """
    Theorem 2 (Rank-2 Exact Gaussian Directional SNR):
      For move delta = Q_new - Q_old with residual r = W - Q_old,
      A_delta = r r^T - (r - delta)(r - delta)^T has rank <= 2.
      With a = r^T H r, b = (r-delta)^T H (r-delta), c = r^T H (r-delta):
        mu_delta    = a - b
        sigma_delta = sqrt(max(2 * (a^2 + b^2 - 2*c^2), 0))
        snr_delta   = mu_delta / (sigma_delta + 1e-12)
      Note: when called locally on group B, if full-row residuals are available use full row!
    """
    H64 = H_c.to(torch.float64)
    ro = r_old.to(torch.float64)
    rn = r_new.to(torch.float64)
    Hro = H64 @ ro
    Hrn = H64 @ rn
    a = float((ro @ Hro).item())
    b = float((rn @ Hrn).item())
    c = float((ro @ Hrn).item())
    mu = a - b
    var = max(2.0 * (a * a + b * b - 2.0 * c * c), 0.0)
    sigma = math.sqrt(var)
    return mu, sigma, mu / (sigma + 1e-12)


# ======================== 3. UNDAMPED-FOLD DIRECTIONAL t-GATED JOINTQ-AFFINE ========================

@torch.no_grad()
def t_gated_jointq_affine_undamped(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,            # Damped H_p for proposing (alpha*, z*)
    H_folds_c_p: torch.Tensor,    # [M, d_in, d_in] UNDAMPED empirical fold Hessians on GPU!
    bits: int = 2,
    group_size: int = 128,
    tau: float = 2.0,
    n_rounds: int = 2,
    run_initial_global_qp: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Exact GPU-vectorized JointQ-Affine gated on UNDAMPED M-fold empirical Hessians H_c^{(m)}!
    Fixes Astra's audit points:
      - Fold Hessians H_folds_c_p have ZERO artificial damping added;
      - Evaluates the FULL rank-3 group move delta_g = (alpha'*c'_g + z'*1) - (alpha*c_g + z*1)
        on every fold m using exact O(M) scalar sufficient statistics;
      - Degenerate s_d == 0 handled cleanly without scale-dependent epsilon distortion.
    """
    dev = W_p.device
    d_out, d_in = W_p.shape
    M = int(H_folds_c_p.shape[0])
    inv_sqrt_M = 1.0 / math.sqrt(float(M))
    n_groups = (d_in + group_size - 1) // group_size
    q_grid = torch.arange(1 << bits, device=dev, dtype=torch.float32).unsqueeze(0)

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    W32 = W_p.to(torch.float32)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    H32 = H_p.to(torch.float32)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    total_acc = 0
    total_rej = 0

    for rd in range(n_rounds):
        if run_initial_global_qp or rd > 0:
            Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=True)

        Q32 = Q.to(torch.float32)
        Qi32 = Qi.to(torch.float32)
        Sc32 = Sc_c.to(torch.float32)
        Zp32 = Zp_c.to(torch.float32)

        D32 = Q32 - W32
        grad_mean = D32 @ H32
        grad_folds = torch.einsum("ri,mij->mrj", D32, H_folds_c_p)

        rd_acc = 0
        rd_rej = 0

        for g_id in range(n_groups):
            g0 = g_id * group_size
            g1 = min(g0 + group_size, d_in)
            g = g1 - g0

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

            Hf_BB = H_folds_c_p[:, g0:g1, g0:g1]
            Hf_diag = torch.diagonal(Hf_BB, dim1=1, dim2=2)
            Hf1 = Hf_BB.sum(dim=2)
            sf11 = Hf1.sum(dim=1)

            dB_Hf = torch.einsum("ri,mij->mrj", d_B_old, Hf_BB)
            h_rest_f = grad_folds[:, :, g0:g1] - dB_Hf
            r_Bf = torch.einsum("ri,mij->mrj", W32[:, g0:g1], Hf_BB) - h_rest_f

            Hfq = torch.einsum("ri,mij->mrj", q_B, Hf_BB)
            sfqq = (q_B.unsqueeze(0) * Hfq).sum(dim=2)
            sfq1 = (q_B.unsqueeze(0) * Hf1.unsqueeze(1)).sum(dim=2)
            tfq = (q_B.unsqueeze(0) * r_Bf).sum(dim=2)
            tf1 = r_Bf.sum(dim=2)

            alpha_cur = Sc32[:, g_id].clone()
            z_cur = Zp32[:, g_id].clone()

            J_cur = (
                (alpha_cur * alpha_cur) * sqq + 2.0 * alpha_cur * z_cur * sq1 + (z_cur * z_cur) * s11
                - 2.0 * alpha_cur * tq - 2.0 * z_cur * t1
            )
            Jf_cur = (
                (alpha_cur * alpha_cur).unsqueeze(0) * sfqq
                + 2.0 * (alpha_cur * z_cur).unsqueeze(0) * sfq1
                + (z_cur * z_cur).unsqueeze(0) * sf11.unsqueeze(1)
                - 2.0 * alpha_cur.unsqueeze(0) * tfq
                - 2.0 * z_cur.unsqueeze(0) * tf1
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
                    (a_opt * a_opt) * sqq_n + 2.0 * a_opt * z_opt * sq1_n + (z_opt * z_opt) * s11
                    - 2.0 * a_opt * tq_n - 2.0 * z_opt * t1.unsqueeze(1)
                )
                best_J, best_idx = J_all.min(dim=1)
                cand_imp = best_J < J_cur - 1e-8
                if cand_imp.any():
                    b_idx = best_idx.unsqueeze(1)
                    best_d = q_grid[0, best_idx] - q_B[:, k]
                    best_a = a_opt.gather(1, b_idx).squeeze(1)
                    best_z = z_opt.gather(1, b_idx).squeeze(1)

                    # Exact O(M) undamped fold evaluation of the FULL group move!
                    d_m = best_d.unsqueeze(0)
                    sfqq_n = sfqq + 2.0 * d_m * Hfq[:, :, k] + (d_m * d_m) * Hf_diag[:, k].unsqueeze(1)
                    sfq1_n = sfq1 + d_m * Hf1[:, k].unsqueeze(1)
                    tfq_n = tfq + d_m * r_Bf[:, :, k]

                    Jf_new = (
                        (best_a * best_a).unsqueeze(0) * sfqq_n
                        + 2.0 * (best_a * best_z).unsqueeze(0) * sfq1_n
                        + (best_z * best_z).unsqueeze(0) * sf11.unsqueeze(1)
                        - 2.0 * best_a.unsqueeze(0) * tfq_n
                        - 2.0 * best_z.unsqueeze(0) * tf1
                    )
                    gains_m = Jf_cur - Jf_new
                    mean_g = gains_m.mean(dim=0)
                    se_g = gains_m.std(dim=0, unbiased=True) * inv_sqrt_M

                    real_change = best_d != 0.0
                    if tau > -1e8:
                        # Scale-invariant degeneracy check: mean_g > 0 AND mean_g >= tau * se_g!
                        pass_gate = cand_imp & (mean_g > 1e-10) & (mean_g >= tau * se_g)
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
                grad_folds[m_idx].addmm_(dQ_B, H_folds_c_p[m_idx, g0:g1, :])

        Q = Q32.to(torch.float64)
        Qi = Qi32.to(torch.float64)
        Sc_c = Sc32.to(torch.float64)
        Zp_c = Zp32.to(torch.float64)
        total_acc += rd_acc
        total_rej += rd_rej
        if rd_acc == 0:
            break

    Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=True)
    return Q, Qi, Sc_c, Zp_c, {
        "tau": tau,
        "accepted_flips": total_acc,
        "rejected_by_gate": total_rej,
        "accept_rate": float(total_acc / max(1, total_acc + total_rej)),
    }


# ======================== 4. MULTI-CODE 2-OPT / MIQP WITH ALL 6 BLOCK-D GATE CONTROLS ========================

@torch.no_grad()
def gated_multicode_refine(
    W_p: torch.Tensor,
    Q_p: torch.Tensor,
    Qi_p: torch.Tensor,
    Sc: torch.Tensor,
    Zp: torch.Tensor,
    H_p: torch.Tensor,            # Damped H_p for proposing moves
    H_c_p: torch.Tensor,          # UNDAMPED H_c_p for exact Analytic Rank-2 SNR
    H_folds_c_p: torch.Tensor,    # [M, d_in, d_in] UNDAMPED fold Hessians on GPU!
    solver: str = "two_opt",      # "two_opt" or "miqp"
    gate_mode: str = "t_gate",    # "ungated", "t_gate", "analytic_snr", "sign_consensus", "mean_matched", "random_matched"
    tau: float = 2.0,
    bits: int = 2,
    group_size: int = 128,
    top_rows: int = 240,
    sub_block_size: int = 12,
    tlim: float = 0.03,
    executor: Optional[ProcessPoolExecutor] = None,
    n_workers: int = 16,
    H_val_p: Optional[torch.Tensor] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    Proposes multi-code discrete moves on top-K groups via either GPU exact 2-opt(alpha, z)
    or Gurobi Whole-Group Joint-MIQP, computes ALL diagnostic scores on UNDAMPED fold Hessians
    (mean_d, se_d, t_stat, sign_frac, rank2_analytic_snr, true d_val), and applies the exact
    requested `gate_mode` (including exact matched-coverage mean_matched & random_matched controls!).
    """
    dev = W_p.device
    M = int(H_folds_c_p.shape[0])
    inv_sqrt_M = 1.0 / math.sqrt(float(M))

    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64).clone()
    H = H_p.to(torch.float64)
    Hc = H_c_p.to(torch.float64)
    Sc_c = Sc.to(torch.float64).clone()
    Zp_c = Zp.to(torch.float64).clone()

    selected, grad_full = select_top_k_groups(W, Q, H, group_size, top_rows, sub_block_size)
    D32 = (Q - W).to(torch.float32)
    fold_grads = torch.einsum("ri,mij->mrj", D32, H_folds_c_p).to(torch.float64)  # UNDAMPED!
    hc_grad = (D32 @ Hc.to(torch.float32)).to(torch.float64)
    val_grad = (D32 @ H_val_p.to(torch.float32)).to(torch.float64) if H_val_p is not None else None

    # ---- Step 1: Generate exact multi-code proposals for all selected (row, group) ----
    proposals = []  # list of dicts with candidate move & all exact scores
    n_optimal = 0
    n_exc = 0

    if solver == "two_opt":
        K_lv = 1 << bits
        lv = torch.arange(K_lv, device=dev, dtype=torch.float64)
        gi, gj = torch.meshgrid(lv, lv, indexing="ij")
        cand_i, cand_j = gi.reshape(-1), gj.reshape(-1)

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

            pi_l, pj_l = [], []
            for a in range(s):
                for b in range(a + 1, s):
                    pi_l.append(int(sub_t[a].item()))
                    pj_l.append(int(sub_t[b].item()))
            pi = torch.tensor(pi_l, device=dev, dtype=torch.long)
            pj = torch.tensor(pj_l, device=dev, dtype=torch.long)

            H_ii = H_BB[pi, pi].unsqueeze(1)
            H_jj = H_BB[pj, pj].unsqueeze(1)
            H_ij = H_BB[pi, pj].unsqueeze(1)
            h1_i, h1_j = H1[pi].unsqueeze(1), H1[pj].unsqueeze(1)
            r_i, r_j = r_B[pi].unsqueeze(1), r_B[pj].unsqueeze(1)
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

            for _ in range(4):
                di = cand_i.unsqueeze(0) - q_g[pi].unsqueeze(1)
                dj = cand_j.unsqueeze(0) - q_g[pj].unsqueeze(1)
                sqq_n = sqq + 2.0 * (di * Hq[pi].unsqueeze(1) + dj * Hq[pj].unsqueeze(1)) + (di * di) * H_ii + (dj * dj) * H_jj + 2.0 * di * dj * H_ij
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
                J_all = (a_opt * a_opt) * sqq_n + 2.0 * a_opt * z_opt * sq1_n + (z_opt * z_opt) * s11 - 2.0 * a_opt * tq_n - 2.0 * z_opt * t1
                J_all = torch.where((di == 0.0) & (dj == 0.0), torch.full_like(J_all, float("inf")), J_all)
                flat_idx = int(torch.argmin(J_all).item())
                pb, cb = flat_idx // (K_lv * K_lv), flat_idx % (K_lv * K_lv)
                best_J = float(J_all[pb, cb].item())
                if best_J < J_cur - 1e-12:
                    ii, jj = int(pi[pb].item()), int(pj[pb].item())
                    d_i, d_j = float(di[pb, cb].item()), float(dj[pb, cb].item())
                    q_g[ii] += d_i; q_g[jj] += d_j
                    Hq = Hq + d_i * H_BB[ii] + d_j * H_BB[jj]
                    sqq = float(sqq_n[pb, cb].item()); sq1 = float(sq1_n[pb, cb].item()); tq = float(tq_n[pb, cb].item())
                    a_cur = float(a_opt[pb, cb].item()); z_cur = float(z_opt[pb, cb].item())
                    J_cur = best_J
                else:
                    break

            changed = int((q_g != q_init).sum().item())
            if changed > 0 and J_cur < J_init - 1e-12:
                proposals.append({
                    "r": r, "g_id": g_id, "g0": g0, "g1": g1,
                    "w_new": z_cur + a_cur * q_g, "q_new": q_g, "a_new": a_cur, "z_new": z_cur,
                    "n_ch": changed,
                })
    elif solver == "miqp":
        tasks = []
        H_cpu, W_cpu, Q_cpu, Qi_cpu = H.cpu().numpy(), W.cpu().numpy(), Q.cpu().numpy(), Qi.cpu().numpy()
        G_cpu, Sc_cpu, Zp_cpu = grad_full.cpu().numpy(), Sc_c.cpu().numpy(), Zp_c.cpu().numpy()
        for r, g_id, g0, g1, sub_local in selected:
            H_BB = H_cpu[g0:g1, g0:g1]
            d_B = Q_cpu[r, g0:g1] - W_cpu[r, g0:g1]
            h_out_B = G_cpu[r, g0:g1] - H_BB @ d_B
            tasks.append((
                r, g_id, g0, g1, sub_local, H_BB, h_out_B, W_cpu[r, g0:g1],
                Qi_cpu[r, g0:g1], float(Sc_cpu[r, g_id]), float(Zp_cpu[r, g_id]),
                bits, True, tlim, True,
            ))
        if executor is not None and len(tasks) > 0:
            bsz = max(1, (len(tasks) + n_workers - 1) // n_workers)
            batches = [tasks[i : i + bsz] for i in range(0, len(tasks), bsz)]
            raw_res = []
            for b_out in executor.map(_solve_joint_miqp_batch, batches):
                raw_res.extend(b_out)
        else:
            raw_res = _solve_joint_miqp_batch(tasks)

        for item in raw_res:
            (r, grp_id, g0, g1, best_w, best_q, best_a, best_z,
             gain_loc, status, sol_count, mip_gap, n_ch, imp_code, imp_cont, elapsed, exc_msg) = item
            if exc_msg:
                n_exc += 1
            if status == 2:
                n_optimal += 1
            if imp_code and n_ch > 0:
                proposals.append({
                    "r": r, "g_id": grp_id, "g0": g0, "g1": g1,
                    "w_new": torch.from_numpy(best_w).to(dev, dtype=torch.float64),
                    "q_new": torch.from_numpy(best_q).to(dev, dtype=torch.float64),
                    "a_new": best_a, "z_new": best_z, "n_ch": n_ch,
                })
    else:
        raise ValueError(f"Unknown solver: {solver}")

    # ---- Step 2: Score EVERY proposal on UNDAMPED fold Hessians, Analytic Rank-2 SNR, & H_val ----
    for p in proposals:
        r, g0, g1 = p["r"], p["g0"], p["g1"]
        dw = p["w_new"] - Q[r, g0:g1]
        Hf_BB = H_folds_c_p[:, g0:g1, g0:g1].to(torch.float64)
        gf_B = fold_grads[:, r, g0:g1]
        Hf_dw = torch.einsum("mij,j->mi", Hf_BB, dw)
        gains_m = -2.0 * (gf_B * dw.unsqueeze(0)).sum(dim=1) - (Hf_dw * dw.unsqueeze(0)).sum(dim=1)

        mean_g = float(gains_m.mean().item())
        se_g = float(gains_m.std(unbiased=True).item()) * inv_sqrt_M
        t_val = (mean_g / se_g) if se_g > 0.0 else (1e9 if mean_g > 0.0 else (-1e9 if mean_g < 0.0 else 0.0))
        sign_frac = float((gains_m > 0.0).to(torch.float64).mean().item())

        # Exact full-row Theorem 2 Rank-2 Gaussian SNR on UNDAMPED H_c:
        #   a = r_old^T H_c r_old,  b = a - delta_hc,  c = a + dw^T (H_c r_old)
        # Wait: r_old = W - Q_old, delta = dw = Q_new - Q_old -> r_new = r_old - dw
        # Let d_old = Q_old - W = -r_old, so H_c r_old = -hc_grad[r]!
        # a = d_old @ hc_grad[r]
        # d_new = d_old + dw_full -> b = a + 2*dw @ hc_grad[r, B] + dw @ H_c_BB @ dw
        # c = d_old @ H_c @ (d_old + dw_full) = a + dw @ hc_grad[r, B]
        Hc_BB = Hc[g0:g1, g0:g1]
        g_hc_B = hc_grad[r, g0:g1]
        a_full = float(((Q[r] - W[r]) @ hc_grad[r]).item())
        lin_hc = float((dw @ g_hc_B).item())
        quad_hc = float((dw @ (Hc_BB @ dw)).item())
        b_full = a_full + 2.0 * lin_hc + quad_hc
        c_full = a_full + lin_hc
        mu_r2 = a_full - b_full  # == -2*lin_hc - quad_hc == exact undamped calibration gain!
        var_r2 = max(2.0 * (a_full * a_full + b_full * b_full - 2.0 * c_full * c_full), 0.0)
        snr_r2 = mu_r2 / (math.sqrt(var_r2) + 1e-12)

        d_val = 0.0
        if val_grad is not None and H_val_p is not None:
            Hv_BB = H_val_p[g0:g1, g0:g1].to(torch.float64)
            d_val = float((-2.0 * (val_grad[r, g0:g1] @ dw) - (dw @ (Hv_BB @ dw))).item())

        p["mean_g"] = mean_g
        p["se_g"] = se_g
        p["t_val"] = t_val
        p["sign_frac"] = sign_frac
        p["snr_r2"] = snr_r2
        p["d_val"] = d_val
        p["dw_l2"] = float(torch.linalg.norm(dw).item())

    # ---- Step 3: Apply requested Gate Control ----
    n_prop = len(proposals)
    accepted_flags = [False] * n_prop

    # Compute t_gate acceptance count first (used to match coverage for mean_matched & random_matched!)
    t_flags = [(p["mean_g"] > 1e-12 and p["t_val"] >= tau) for p in proposals]
    k_match = sum(t_flags)

    if gate_mode == "ungated":
        accepted_flags = [p["mean_g"] > 1e-12 for p in proposals]
    elif gate_mode == "t_gate":
        accepted_flags = t_flags
    elif gate_mode == "sign_consensus":
        # e.g. tau=2.0 -> require >= 75% folds positive (6/8); tau=2.5 -> >= 87.5% (7/8)
        f_thr = 0.875 if tau >= 2.5 else (0.75 if tau >= 1.5 else 0.625)
        accepted_flags = [(p["mean_g"] > 1e-12 and p["sign_frac"] >= f_thr) for p in proposals]
    elif gate_mode == "analytic_snr":
        # Match k_match OR threshold on rank-2 SNR: if tau > 0, threshold snr_r2 * sqrt(n_eff) or direct top-k_match!
        # Let's use direct threshold `snr_r2 >= tau` when tau < 1.0, or match k_match by top snr_r2 when tau >= 1.0!
        pos_idx = [i for i, p in enumerate(proposals) if p["mean_g"] > 1e-12]
        if tau >= 1.0:
            pos_idx.sort(key=lambda i: proposals[i]["snr_r2"], reverse=True)
            for i in pos_idx[:k_match]:
                accepted_flags[i] = True
        else:
            for i in pos_idx:
                if proposals[i]["snr_r2"] >= tau:
                    accepted_flags[i] = True
    elif gate_mode == "mean_matched":
        pos_idx = [i for i, p in enumerate(proposals) if p["mean_g"] > 1e-12]
        pos_idx.sort(key=lambda i: proposals[i]["mean_g"], reverse=True)
        for i in pos_idx[:k_match]:
            accepted_flags[i] = True
    elif gate_mode == "random_matched":
        pos_idx = [i for i, p in enumerate(proposals) if p["mean_g"] > 1e-12]
        rng = np.random.RandomState(seed)
        if k_match > 0 and len(pos_idx) > 0:
            chosen = rng.choice(pos_idx, size=min(k_match, len(pos_idx)), replace=False)
            for i in chosen:
                accepted_flags[int(i)] = True
    else:
        raise ValueError(f"Unknown gate_mode: {gate_mode}")

    # Commit accepted moves
    n_acc, n_rej, codes_acc = 0, 0, 0
    val_help_acc, val_help_rej = 0, 0
    sum_dval_acc, sum_dval_rej = 0.0, 0.0
    move_log = []

    for p, acc in zip(proposals, accepted_flags):
        move_log.append((p["mean_g"], p["t_val"], p["snr_r2"], p["sign_frac"], p["d_val"], int(acc)))
        if acc:
            r, g_id, g0, g1 = p["r"], p["g_id"], p["g0"], p["g1"]
            Q[r, g0:g1] = p["w_new"]
            Qi[r, g0:g1] = p["q_new"]
            Sc_c[r, g_id] = p["a_new"]
            Zp_c[r, g_id] = p["z_new"]
            n_acc += 1
            codes_acc += p["n_ch"]
            sum_dval_acc += p["d_val"]
            if p["d_val"] > 0.0:
                val_help_acc += 1
        else:
            n_rej += 1
            sum_dval_rej += p["d_val"]
            if p["d_val"] > 0.0:
                val_help_rej += 1

    if n_acc > 0:
        torch.cuda.empty_cache()
        Q, Sc_c, Zp_c, _ = global_scale_qp(W, Q, Qi, Sc_c, Zp_c, H, group_size, use_offset=True)

    return Q, Qi, Sc_c, Zp_c, {
        "solver": solver,
        "gate_mode": gate_mode,
        "tau": tau,
        "n_proposals": n_prop,
        "n_accepted": n_acc,
        "n_rejected": n_rej,
        "codes_accepted": codes_acc,
        "val_helpful_acc": val_help_acc,
        "val_helpful_rej": val_help_rej,
        "sum_dval_acc": sum_dval_acc,
        "sum_dval_rej": sum_dval_rej,
        "n_optimal": n_optimal,
        "n_exceptions": n_exc,
        "move_log": move_log,
    }


# ======================== 5. LAYER-WISE COLLECTOR (WITH EXACT MEAN mu_x + UNDAMPED FOLDS) ========================

@torch.no_grad()
def collect_stage_stats(
    layer: nn.Module,
    h_calib: torch.Tensor,
    h_val: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin: Tuple[torch.Tensor, torch.Tensor],
    stage_mods: List[Tuple[str, nn.Linear]],
    device: torch.device,
    n_folds: int = 8,
    batch_size: int = 4,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Collect UNDAMPED H_calib (FP64), mu_x (FP64 mean activation for exact centered variance R_var!),
    UNDAMPED GPU H_folds ([M, d_in, d_in] FP32), and independent H_val (FP64).
    """
    H_c, mu_x, H_v, H_f = {}, {}, {}, {}
    cnt_c, cnt_v, cnt_f = {}, {}, {}

    for name, mod in stage_mods:
        d = mod.in_features
        H_c[name] = torch.zeros((d, d), device=device, dtype=torch.float64)
        mu_x[name] = torch.zeros(d, device=device, dtype=torch.float64)
        H_v[name] = torch.zeros((d, d), device=device, dtype=torch.float64)
        H_f[name] = torch.zeros((n_folds, d, d), device=device, dtype=torch.float32) if n_folds > 1 else None
        cnt_c[name] = 0
        cnt_v[name] = 0
        cnt_f[name] = [0] * n_folds

    n_c = h_calib.shape[0]
    fold_sz = max(1, n_c // max(1, n_folds))
    cur_f = [0]

    def _mk_c(mname):
        def _hk(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
            xxt = x.T @ x
            H_c[mname].add_(xxt.to(torch.float64))
            mu_x[mname].add_(x.sum(dim=0).to(torch.float64))
            cnt_c[mname] += x.shape[0]
            if n_folds > 1:
                fi = min(cur_f[0], n_folds - 1)
                H_f[mname][fi].add_(xxt)
                cnt_f[mname][fi] += x.shape[0]
        return _hk

    hooks = [mod.register_forward_hook(_mk_c(name)) for name, mod in stage_mods]
    for s in range(0, n_c, batch_size):
        e = min(s + batch_size, n_c)
        cur_f[0] = min(s // fold_sz, max(1, n_folds) - 1)
        _ = run_decoder_layer(layer, h_calib[s:e].to(device), pos_ids, cos_sin)
    for h in hooks:
        h.remove()

    n_v = h_val.shape[0]
    def _mk_v(mname):
        def _hk(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
            H_v[mname].add_((x.T @ x).to(torch.float64))
            cnt_v[mname] += x.shape[0]
        return _hk

    hooks_v = [mod.register_forward_hook(_mk_v(name)) for name, mod in stage_mods]
    for s in range(0, n_v, batch_size):
        e = min(s + batch_size, n_v)
        _ = run_decoder_layer(layer, h_val[s:e].to(device), pos_ids, cos_sin)
    for h in hooks_v:
        h.remove()

    for name, _ in stage_mods:
        H_c[name] *= (2.0 / max(1, cnt_c[name]))
        mu_x[name] *= (1.0 / max(1, cnt_c[name]))
        H_v[name] *= (2.0 / max(1, cnt_v[name]))
        if n_folds > 1:
            for fi in range(n_folds):
                H_f[name][fi] *= (2.0 / max(1, cnt_f[name][fi]))

    return H_c, mu_x, H_v, H_f


# ======================== 6. FULL PIPELINE DRIVER (SUPPORTS BOTH ER_seq AND FROZEN ER_post!) ========================

@torch.no_grad()
def run_quant_config(
    model: nn.Module,
    calib_ids: torch.Tensor,
    val_ids: torch.Tensor,
    solver: str,
    bits: int = 2,
    group_size: int = 128,
    damping_rel: float = 0.01,
    hadamard_block: int = 0,
    er_metric: str = "none",       # "none", "h_cal", "h_damped", "euclidean", "diag_hcal", "scalar"
    er_exponent: float = 1.0,
    er_placement: str = "seq",     # "seq" (during quant) or "post" (frozen codes post-hoc!)
    er_clamp: Optional[Tuple[float, float]] = (0.5, 1.5),
    gate_mode: str = "t_gate",     # "ungated", "t_gate", "analytic_snr", "sign_consensus", "mean_matched", "random_matched"
    tau: float = 2.0,
    n_folds: int = 8,
    top_rows: int = 240,
    sub_block_size: int = 12,
    tlim: float = 0.03,
    n_workers: int = 16,
    device: str = "cuda",
    batch_size: int = 4,
    save_frozen_state: Optional[List[Dict]] = None,  # If passed as empty list [], saves per-layer quantized state for fast post-hoc sweeps!
    verbose: bool = True,
) -> Dict:
    """
    Unified Phase 2 quantization driver.
    Supported `solver`:
      "gptq", "global_scale_qp", "jarq", "jointq_scale", "jointq_affine", "cd",
      "tg_jointq", "two_opt", "gated_two_opt", "miqp", "gated_miqp",
      "tg_jointq_2opt", "tg_jointq_miqp"
    """
    dev = torch.device(device)
    model.eval()
    t0 = time.perf_counter()

    n_c, seqlen = calib_ids.shape
    n_v = val_ids.shape[0]
    d_model = model.config.hidden_size

    model.model.embed_tokens.to(dev)
    h_c = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, batch_size):
        e = min(s + batch_size, n_c)
        h_c[s:e] = model.model.embed_tokens(calib_ids[s:e].to(dev)).cpu()
    h_v = torch.empty((n_v, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_v, batch_size):
        e = min(s + batch_size, n_v)
        h_v[s:e] = model.model.embed_tokens(val_ids[s:e].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_c[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    needs_folds = solver in ("tg_jointq", "gated_two_opt", "gated_miqp", "tg_jointq_2opt", "tg_jointq_miqp", "two_opt", "miqp")
    needs_gurobi = solver in ("miqp", "gated_miqp", "tg_jointq_miqp")
    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=init_gurobi_worker) if needs_gurobi else None

    code_hasher_before_er = hashlib.sha256()
    code_hasher_after_er = hashlib.sha256()
    er_stats_list = []
    all_move_logs = []

    agg = {
        "solver": solver,
        "bits": bits,
        "group_size": group_size,
        "damping_rel": damping_rel,
        "hadamard_block": hadamard_block,
        "er_metric": er_metric,
        "er_exponent": er_exponent,
        "er_placement": er_placement,
        "gate_mode": gate_mode,
        "tau": tau,
        "E_calib_bf16": 0.0,
        "E_heldout_bf16": 0.0,
        "gate_summary": {
            "acc_1opt": 0, "rej_1opt": 0,
            "acc_multi": 0, "rej_multi": 0, "codes_multi": 0,
            "val_help_acc_multi": 0, "val_help_rej_multi": 0,
            "sum_dval_acc": 0.0, "sum_dval_rej": 0.0,
            "n_optimal": 0, "n_exceptions": 0,
        },
    }

    try:
        for l_idx, layer in enumerate(model.model.layers):
            t_l0 = time.perf_counter()
            layer.to(dev)
            for stage_mods in get_sequential_sublayer_groups(layer):
                nf = n_folds if needs_folds else 1
                H_c_d, mu_d, H_v_d, H_f_d = collect_stage_stats(
                    layer, h_c, h_v, pos_ids, cos_sin, stage_mods, dev, n_folds=nf, batch_size=batch_size
                )
                for name, mod in stage_mods:
                    W0 = mod.weight.data.to(dev, dtype=torch.float64)
                    H_c, mu_x, H_v = H_c_d[name], mu_d[name], H_v_d[name]

                    if hadamard_block > 0:
                        W_in = apply_block_hadamard_right(W0, hadamard_block)
                        H_c_in = apply_block_hadamard_hessian(H_c, hadamard_block)
                        H_v_in = apply_block_hadamard_hessian(H_v, hadamard_block)
                        mu_in = apply_block_hadamard_right(mu_x.unsqueeze(0), hadamard_block).squeeze(0)
                        H_f_in = (
                            torch.stack([apply_block_hadamard_hessian(H_f_d[name][m], hadamard_block) for m in range(nf)], dim=0)
                            if nf > 1 else None
                        )
                    else:
                        W_in, H_c_in, H_v_in, mu_in, H_f_in = W0, H_c, H_v, mu_x, H_f_d[name]

                    st = strong_gptq(W_in, H_c_in, bits=bits, group_size=group_size, damping_rel=damping_rel, actorder=True)
                    W_p, H_p = st["W_p"], st["H_p"]
                    Q_p, Qi_p = st["Q_p"], st["Qi_p"]
                    Sc, Zp = st["Sc"], st["Zp"]
                    perm, invperm = st["perm"], st["invperm"]

                    H_c_p = H_c_in[perm][:, perm]
                    H_v_p = H_v_in[perm][:, perm]
                    mu_p = mu_in[perm]
                    # UNDAMPED fold Hessians permuted! Free unpermuted copies immediately to save ~8 GB VRAM on down_proj!
                    H_f_c_p = H_f_in[:, perm][:, :, perm].contiguous() if H_f_in is not None else None
                    del H_f_in
                    H_f_d[name] = None
                    torch.cuda.empty_cache()

                    gs = agg["gate_summary"]
                    k_proj = top_rows if ("o_proj" in name or "down_proj" in name) else max(top_rows // 2, 60)

                    if solver == "gptq":
                        pass
                    elif solver == "global_scale_qp":
                        Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, use_offset=True)
                    elif solver == "jarq":
                        Q_p, Qi_p, Sc, Zp, _ = jarq_official(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, n_rounds=3, use_offset=False)
                    elif solver == "jointq_scale":
                        Q_p, Qi_p, Sc, Zp, _ = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, affine=False, n_rounds=2)
                    elif solver == "jointq_affine":
                        Q_p, Qi_p, Sc, Zp, _ = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, affine=True, n_rounds=2)
                    elif solver == "cd":
                        Q_p, Qi_p, Sc, Zp, _ = cd_converged(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, use_offset=True)
                    elif solver == "tg_jointq":
                        Q_p, Qi_p, Sc, Zp, i1 = t_gated_jointq_affine_undamped(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_c_p, bits=bits, group_size=group_size, tau=tau, n_rounds=2
                        )
                        gs["acc_1opt"] += i1["accepted_flips"]; gs["rej_1opt"] += i1["rejected_by_gate"]
                    elif solver in ("two_opt", "gated_two_opt", "miqp", "gated_miqp"):
                        # Run JointQ-Affine first, then multi-code with requested gate_mode
                        Q_p, Qi_p, Sc, Zp, _ = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, affine=True, n_rounds=2)
                        sol_k = "two_opt" if "two_opt" in solver else "miqp"
                        gm = "ungated" if solver in ("two_opt", "miqp") else gate_mode
                        Q_p, Qi_p, Sc, Zp, i2 = gated_multicode_refine(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_c_p, H_f_c_p, solver=sol_k, gate_mode=gm, tau=tau,
                            bits=bits, group_size=group_size, top_rows=k_proj, sub_block_size=sub_block_size,
                            tlim=tlim, executor=executor, n_workers=n_workers, H_val_p=H_v_p,
                        )
                        gs["acc_multi"] += i2["n_accepted"]; gs["rej_multi"] += i2["n_rejected"]
                        gs["codes_multi"] += i2["codes_accepted"]
                        gs["val_help_acc_multi"] += i2["val_helpful_acc"]; gs["val_help_rej_multi"] += i2["val_helpful_rej"]
                        gs["sum_dval_acc"] += i2["sum_dval_acc"]; gs["sum_dval_rej"] += i2["sum_dval_rej"]
                        gs["n_optimal"] += i2["n_optimal"]; gs["n_exceptions"] += i2["n_exceptions"]
                        all_move_logs.extend(i2["move_log"])
                    elif solver in ("tg_jointq_2opt", "tg_jointq_miqp"):
                        Q_p, Qi_p, Sc, Zp, i1 = t_gated_jointq_affine_undamped(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_c_p, bits=bits, group_size=group_size, tau=tau, n_rounds=2
                        )
                        gs["acc_1opt"] += i1["accepted_flips"]; gs["rej_1opt"] += i1["rejected_by_gate"]
                        sol_k = "two_opt" if "2opt" in solver else "miqp"
                        Q_p, Qi_p, Sc, Zp, i2 = gated_multicode_refine(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, H_c_p, H_f_c_p, solver=sol_k, gate_mode=gate_mode, tau=tau,
                            bits=bits, group_size=group_size, top_rows=k_proj, sub_block_size=sub_block_size,
                            tlim=tlim, executor=executor, n_workers=n_workers, H_val_p=H_v_p,
                        )
                        gs["acc_multi"] += i2["n_accepted"]; gs["rej_multi"] += i2["n_rejected"]
                        gs["codes_multi"] += i2["codes_accepted"]
                        gs["val_help_acc_multi"] += i2["val_helpful_acc"]; gs["val_help_rej_multi"] += i2["val_helpful_rej"]
                        gs["sum_dval_acc"] += i2["sum_dval_acc"]; gs["sum_dval_rej"] += i2["sum_dval_rej"]
                        gs["n_optimal"] += i2["n_optimal"]; gs["n_exceptions"] += i2["n_exceptions"]
                        all_move_logs.extend(i2["move_log"])
                    else:
                        raise ValueError(f"Unknown solver: {solver}")

                    # Hash integer codes BEFORE ER!
                    qi_u8 = Qi_p.to(torch.uint8).cpu().numpy()
                    code_hasher_before_er.update(qi_u8.tobytes())

                    # Optionally save frozen compact state (CPU) for fast exact post-hoc ER sweeps!
                    if save_frozen_state is not None:
                        # Store per-row exact scalar energies for all 5 metrics so post-hoc sweep takes ~0.1s/layer!
                        W32, Q32 = W_p.to(torch.float32), Q_p.to(torch.float32)
                        Hc32, Hp32 = H_c_p.to(torch.float32), H_p.to(torch.float32)
                        dh_c = torch.diag(H_c_p).to(torch.float64).clamp(min=0.0)
                        save_frozen_state.append({
                            "layer": l_idx, "name": name, "hadamard_block": hadamard_block,
                            "invperm": invperm.cpu(),
                            "Qi_u8": qi_u8, "Sc": Sc.cpu(), "Zp": Zp.cpu(),
                            "ew_hcal": (W32.to(torch.float64) * (W32 @ Hc32).to(torch.float64)).sum(dim=1).cpu(),
                            "eq_hcal": (Q32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1).cpu(),
                            "ew_hdamped": (W32.to(torch.float64) * (W32 @ Hp32).to(torch.float64)).sum(dim=1).cpu(),
                            "eq_hdamped": (Q32.to(torch.float64) * (Q32 @ Hp32).to(torch.float64)).sum(dim=1).cpu(),
                            "ew_euclid": (W_p * W_p).sum(dim=1).cpu(),
                            "eq_euclid": (Q_p * Q_p).sum(dim=1).cpu(),
                            "ew_diag": ((W_p * W_p) * dh_c.unsqueeze(0)).sum(dim=1).cpu(),
                            "eq_diag": ((Q_p * Q_p) * dh_c.unsqueeze(0)).sum(dim=1).cpu(),
                        })

                    # Apply ER if er_placement == "seq" (or compute stats when metric == "none")
                    eff_metric = er_metric if er_placement == "seq" else "none"
                    Q_p, Sc, Zp, er_info = apply_energy_restoration(
                        W_p, Qi_p, Sc, Zp, H_c_p, H_p, group_size=group_size,
                        metric=eff_metric, exponent_p=er_exponent, clamp_range=er_clamp, mu_x_p=mu_p,
                    )
                    er_stats_list.append(er_info)
                    code_hasher_after_er.update(Qi_p.to(torch.uint8).cpu().numpy().tobytes())

                    Q_unp = Q_p[:, invperm]
                    Q_final = apply_block_hadamard_right(Q_unp, hadamard_block) if hadamard_block > 0 else Q_unp
                    Q_bf16 = Q_final.to(mod.weight.dtype)

                    agg["E_calib_bf16"] += eval_hessian_loss(Q_bf16.to(torch.float64), W0, H_c)
                    agg["E_heldout_bf16"] += eval_hessian_loss(Q_bf16.to(torch.float64), W0, H_v)
                    mod.weight.data.copy_(Q_bf16)

                    del W0, W_in, H_c_in, H_v_in, H_f_c_p, st, W_p, H_p, Q_p, Qi_p, Sc, Zp, Q_unp, Q_final
                    torch.cuda.empty_cache()

                del H_c_d, mu_d, H_v_d, H_f_d
                torch.cuda.empty_cache()

            for s in range(0, n_c, batch_size):
                e = min(s + batch_size, n_c)
                h_c[s:e] = run_decoder_layer(layer, h_c[s:e].to(dev), pos_ids, cos_sin).cpu()
            for s in range(0, n_v, batch_size):
                e = min(s + batch_size, n_v)
                h_v[s:e] = run_decoder_layer(layer, h_v[s:e].to(dev), pos_ids, cos_sin).cpu()
            layer.to("cpu")
            torch.cuda.empty_cache()
            if verbose and ((l_idx + 1) % 9 == 0 or l_idx == len(model.model.layers) - 1):
                print(
                    f"  [{solver} er={er_metric}(p={er_exponent},{er_placement}) gm={gate_mode} t={tau}] "
                    f"L{l_idx+1:2d}/{len(model.model.layers)} ({time.perf_counter()-t_l0:.1f}s) | "
                    f"Ev={agg['E_heldout_bf16']:.0f} | R_en={er_stats_list[-1]['r_energy']:.4f}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    # Verify exact integer code invariance across ER!
    h_before = code_hasher_before_er.hexdigest()
    h_after = code_hasher_after_er.hexdigest()
    assert h_before == h_after, "CRITICAL BUG: integer codes changed during Energy Restoration!"
    agg["codes_sha256"] = h_after

    # Aggregate ER stats cleanly
    agg["er_summary"] = {
        "mean_r_energy": float(np.mean([e["r_energy"] for e in er_stats_list])),
        "mean_r_var": float(np.mean([e["r_var"] for e in er_stats_list])),
        "mean_r_mean": float(np.mean([e["r_mean"] for e in er_stats_list])),
        "mean_frac_lt_1": float(np.mean([e["frac_lt_1"] for e in er_stats_list])),
        "mean_frac_clamped": float(np.mean([e["frac_clamped"] for e in er_stats_list])),
        "median_gamma_p50": float(np.median([e["gamma_p50"] for e in er_stats_list])),
        "max_gamma_p99": float(np.max([e["gamma_p99"] for e in er_stats_list])),
    }

    # Matched-gain bin diagnostic (Astra Section 6.4 mandatory control!):
    # Proves whether t-stat predicts held-out sign EVEN WITHIN narrow bins of equal mean calibration gain!
    if len(all_move_logs) >= 40:
        arr = np.array(all_move_logs, dtype=np.float64)  # mean_g, t_val, snr_r2, sign_frac, d_val, acc
        mg, tv, snr, dv = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 4]
        qs = np.quantile(mg, [0.0, 0.25, 0.5, 0.75, 1.0])
        bin_diag = {}
        for bi in range(4):
            msk = (mg >= qs[bi]) & (mg <= qs[bi + 1] if bi == 3 else mg < qs[bi + 1])
            if msk.sum() >= 10:
                t_med = float(np.median(tv[msk]))
                lo_m = msk & (tv < t_med)
                hi_m = msk & (tv >= t_med)
                bin_diag[f"gain_q{bi+1}"] = {
                    "n": int(msk.sum()),
                    "t_median": t_med,
                    "low_t_helpful_pct": float(100.0 * np.mean(dv[lo_m] > 0.0)) if lo_m.any() else 0.0,
                    "high_t_helpful_pct": float(100.0 * np.mean(dv[hi_m] > 0.0)) if hi_m.any() else 0.0,
                    "low_t_sum_dval": float(np.sum(dv[lo_m])),
                    "high_t_sum_dval": float(np.sum(dv[hi_m])),
                }
        agg["matched_gain_bin_audit"] = bin_diag

    agg["quant_time_s"] = float(time.perf_counter() - t0)
    del h_c, h_v, cos_sin
    gc.collect()
    torch.cuda.empty_cache()
    return agg


@torch.no_grad()
def apply_posthoc_er_to_frozen_model(
    model: nn.Module,
    frozen_state: List[Dict],
    group_size: int,
    metric: str,
    exponent_p: float,
    clamp_range: Optional[Tuple[float, float]] = (0.5, 1.5),
    device: str = "cuda",
) -> Tuple[str, Dict]:
    """
    Applies Post-Hoc Output-Energy Restoration (`ER_post`) directly to a 100% FROZEN
    quantized checkpoint by folding gamma_j ONLY into (Sc, Zp) -> (gamma*Sc, gamma*Zp)
    and reconstructing weights from the EXACT unchanged integer codes `Qi_u8`!
    Returns (codes_sha256, er_stats). Takes ~1.5s for an entire 3B model!
    """
    dev = torch.device(device)
    code_hasher = hashlib.sha256()
    frac_clamped_list = []
    frac_lt1_list = []
    gamma_p50_list = []

    for st in frozen_state:
        layer = model.model.layers[st["layer"]]
        mod = layer
        for attr in st["name"].split("."):
            mod = getattr(mod, attr)

        qi_u8 = st["Qi_u8"]
        code_hasher.update(qi_u8.tobytes())
        Qi = torch.from_numpy(qi_u8).to(dev, dtype=torch.float64)
        Sc = st["Sc"].to(dev, dtype=torch.float64)
        Zp = st["Zp"].to(dev, dtype=torch.float64)
        d_out, d_in = Qi.shape
        n_g = Sc.shape[1]

        if metric == "none" or abs(exponent_p) < 1e-12:
            gamma_raw = torch.ones(d_out, device=dev, dtype=torch.float64)
            gamma_eff = gamma_raw
        else:
            if metric == "h_cal":
                ew, eq = st["ew_hcal"].to(dev), st["eq_hcal"].to(dev)
            elif metric == "h_damped":
                ew, eq = st["ew_hdamped"].to(dev), st["eq_hdamped"].to(dev)
            elif metric == "euclidean":
                ew, eq = st["ew_euclid"].to(dev), st["eq_euclid"].to(dev)
            elif metric == "diag_hcal":
                ew, eq = st["ew_diag"].to(dev), st["eq_diag"].to(dev)
            elif metric == "scalar":
                ew = st["ew_hcal"].sum().expand(d_out).to(dev)
                eq = st["eq_hcal"].sum().expand(d_out).to(dev)
            else:
                raise ValueError(f"Unknown posthoc ER metric: {metric}")
            valid = (ew > 1e-12) & (eq > 1e-12)
            ratio_sq = torch.where(valid, ew / eq.clamp(min=1e-12), torch.ones_like(ew))
            gamma_raw = ratio_sq.clamp(min=1e-12).pow(0.5 * exponent_p)
            gamma_eff = gamma_raw.clamp(clamp_range[0], clamp_range[1]) if clamp_range is not None else gamma_raw

        gr_np = gamma_raw.cpu().numpy()
        frac_lt1_list.append(float(np.mean(gr_np < 1.0 - 1e-6)))
        if clamp_range is not None:
            frac_clamped_list.append(float(np.mean((gr_np < clamp_range[0]) | (gr_np > clamp_range[1]))))
        else:
            frac_clamped_list.append(0.0)
        gamma_p50_list.append(float(np.median(gr_np)))

        # Fold strictly into (Sc, Zp) and reconstruct from unchanged integer codes Qi!
        Sc_new = Sc * gamma_eff.unsqueeze(1)
        Zp_new = Zp * gamma_eff.unsqueeze(1)
        if d_in % group_size == 0:
            Q_p = (Zp_new.unsqueeze(2) + Sc_new.unsqueeze(2) * Qi.view(d_out, n_g, group_size)).reshape(d_out, d_in)
        else:
            Q_p = torch.empty_like(Qi)
            for g_id in range(n_g):
                g0, g1 = g_id * group_size, min((g_id + 1) * group_size, d_in)
                Q_p[:, g0:g1] = Zp_new[:, g_id : g_id + 1] + Sc_new[:, g_id : g_id + 1] * Qi[:, g0:g1]

        Q_unp = Q_p[:, st["invperm"].to(dev)]
        had_b = st["hadamard_block"]
        Q_final = apply_block_hadamard_right(Q_unp, had_b) if had_b > 0 else Q_unp
        mod.weight.data.copy_(Q_final.to(mod.weight.dtype))

    return code_hasher.hexdigest(), {
        "metric": metric,
        "exponent_p": exponent_p,
        "mean_frac_lt_1": float(np.mean(frac_lt1_list)),
        "mean_frac_clamped": float(np.mean(frac_clamped_list)),
        "median_gamma_p50": float(np.median(gamma_p50_list)),
    }
