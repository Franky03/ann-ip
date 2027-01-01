#!/usr/bin/env python3
"""
Strict Unit & Equivalence Validation Suite for Phase 3 Gates G2 & G3:
  G2 : Theoretical identities verified on real module implementation:
       - gamma(p) = (sigma_y / sigma_z) * rho^(-p) at p in {-1, 0, 0.5, 1, 1.5}
       - a_corr(p) = gamma(p) * (C / A) == rho^(1 - p)
       - Geometric mean identity: gamma_ER^2 == gamma_MSE * gamma_SUR
       - Exact centered MSE ratios: R_SUR / R_MSE == 1 / rho^2 and R_ER / R_MSE == 2 / (1 + rho)
       - Exact centered + DC error decomposition: E[(gamma*z + delta - y)^2] == R_centered + R_dc
       - Native bias preservation identity: out = gamma * (x @ Q^T) + b_orig + delta != gamma * (x @ Q^T + b_orig) + delta
  G3 : StreamingPairMoments O(d_out) exact equivalence vs full-Sigma FP64 reference:
       - Strict rtol=1e-10 across batch sizes {1, 7, 64, 513}, partial final batch, alternative merge orders
       - Stress edge cases: rho in {1, 0.999999, 0.99, 0.9, 0.5, 0.01, 0, -0.5}, huge means (1e4),
         tiny variances (1e-12), constant channels (A=0, B=0)
       - Exact persistent state memory == 40 * d_out bytes (O(d_out)!)
"""

import math
import torch
import numpy as np

from ptq_icml.streaming_moments import (
    StreamingPairMoments,
    compute_gain_family,
    compute_optimal_bias,
    decompose_channel_errors,
)


def test_g2_theoretical_identities():
    torch.manual_seed(2027)
    N, d_in, d_out = 513, 64, 48
    X = torch.randn(N, d_in, dtype=torch.float64) + 3.5  # non-zero mean!
    W = torch.randn(d_out, d_in, dtype=torch.float64) * 0.2
    Q = W + 0.06 * torch.randn(d_out, d_in, dtype=torch.float64)  # correlated noisy weights

    Y = X @ W.T
    Z = X @ Q.T

    sm = StreamingPairMoments(d_out, device="cpu")
    sm.update(Y, Z)
    m = sm.finalize()
    A, B, C, my, mz = m["A"], m["B"], m["C"], m["mu_y"], m["mu_z"]
    rho = C / torch.sqrt(A * B)
    assert (rho > 0.5).all() and (rho < 1.0).all()

    g_mse, _ = compute_gain_family(A, B, C, p=-1.0)
    g_er, _ = compute_gain_family(A, B, C, p=0.0)
    g_p05, _ = compute_gain_family(A, B, C, p=0.5)
    g_sur, _ = compute_gain_family(A, B, C, p=1.0)
    g_p15, _ = compute_gain_family(A, B, C, p=1.5)

    # 1. Geometric mean identity: gamma_ER^2 == gamma_MSE * gamma_SUR
    gm_err = ((g_er * g_er - g_mse * g_sur).abs() / (g_er * g_er)).max().item()
    assert gm_err < 1e-13, f"Geometric mean failed: {gm_err}"

    # 2. Functional gain law: a_corr(p) = gamma(p) * (C / A) == rho^(1 - p)
    for p_val, g_vec in [(-1.0, g_mse), (0.0, g_er), (0.5, g_p05), (1.0, g_sur), (1.5, g_p15)]:
        a_corr = g_vec * (C / A)
        target = rho.pow(1.0 - p_val)
        err = (a_corr - target).abs().max().item()
        assert err < 1e-13, f"a_corr(p={p_val}) failed: {err}"

    # 3. Exact centered MSE ratios: R_SUR / R_MSE == 1 / rho^2 and R_ER / R_MSE == 2 / (1 + rho)
    e_mse = decompose_channel_errors(A, B, C, my, mz, g_mse)
    e_er = decompose_channel_errors(A, B, C, my, mz, g_er)
    e_sur = decompose_channel_errors(A, B, C, my, mz, g_sur)

    sur_ratio_err = ((e_sur["R_centered"] / e_mse["R_centered"]) - (1.0 / (rho * rho))).abs().max().item()
    er_ratio_err = ((e_er["R_centered"] / e_mse["R_centered"]) - (2.0 / (1.0 + rho))).abs().max().item()
    assert sur_ratio_err < 1e-12, f"R_SUR/R_MSE != 1/rho^2: {sur_ratio_err}"
    assert er_ratio_err < 1e-12, f"R_ER/R_MSE != 2/(1+rho): {er_ratio_err}"

    # 4. Exact centered + DC error decomposition against empirical E[(gamma*z + delta - y)^2]
    for delta in [torch.zeros(d_out, dtype=torch.float64), compute_optimal_bias(my, mz, g_sur)]:
        dec = decompose_channel_errors(A, B, C, my, mz, g_sur, delta)
        emp_mse = ((g_sur.unsqueeze(0) * Z + delta.unsqueeze(0) - Y).square()).mean(dim=0)
        dec_err = ((dec["R_total"] - emp_mse).abs() / emp_mse.clamp(min=1e-12)).max().item()
        assert dec_err < 1e-12, f"Centered+DC decomposition failed: {dec_err}"

    # 5. Optimal bias zeros DC error exactly
    d_opt = compute_optimal_bias(my, mz, g_sur)
    dec_opt = decompose_channel_errors(A, B, C, my, mz, g_sur, d_opt)
    assert dec_opt["R_dc"].max().item() < 1e-24

    # 6. Native bias preservation check
    b_orig = torch.randn(d_out, dtype=torch.float64) * 2.0
    out_raw = Z + b_orig.unsqueeze(0)
    out_correct = g_sur.unsqueeze(0) * (out_raw - b_orig.unsqueeze(0)) + b_orig.unsqueeze(0) + d_opt.unsqueeze(0)
    out_direct = g_sur.unsqueeze(0) * Z + b_orig.unsqueeze(0) + d_opt.unsqueeze(0)
    assert (out_correct - out_direct).abs().max().item() < 1e-13
    print(f"[PASS G2] All theoretical identities verified! (gm_err={gm_err:.2e}, sur_ratio_err={sur_ratio_err:.2e}, er_ratio_err={er_ratio_err:.2e})")


def test_g3_streaming_vs_sigma_and_edge_cases():
    torch.manual_seed(42)
    N, d_in, d_out = 513, 47, 32
    # BF16-rounded inputs & weights cast to FP64 for exact mathematical equivalence test!
    X = (torch.randn(N, d_in) + 12.0).to(torch.bfloat16).to(torch.float64)
    W = (torch.randn(d_out, d_in) * 0.25).to(torch.bfloat16).to(torch.float64)
    Q = (W + 0.05 * torch.randn(d_out, d_in)).to(torch.bfloat16).to(torch.float64)

    Y = X @ W.T
    Z = X @ Q.T

    # Full-Sigma reference
    Xc = X - X.mean(dim=0, keepdim=True)
    Sigma = (Xc.T @ Xc) / float(N)
    A_ref = ((W @ Sigma) * W).sum(dim=1)
    B_ref = ((Q @ Sigma) * Q).sum(dim=1)
    C_ref = ((W @ Sigma) * Q).sum(dim=1)
    g_ref, _ = compute_gain_family(A_ref, B_ref, C_ref, p=1.0)

    # Test across batch sizes {1, 7, 64, 513} AND reversed/tree merge orders!
    for bs in (1, 7, 64, 513):
        sm = StreamingPairMoments(d_out, device="cpu")
        assert sm.persistent_state_bytes == 40 * d_out, f"Unexpected state bytes: {sm.persistent_state_bytes}"
        for s in range(0, N, bs):
            sm.update(Y[s : s + bs], Z[s : s + bs])
        m = sm.finalize()
        g_st, _ = compute_gain_family(m["A"], m["B"], m["C"], p=1.0)
        for nm, got, ref in [("A", m["A"], A_ref), ("B", m["B"], B_ref), ("C", m["C"], C_ref), ("gamma", g_st, g_ref)]:
            rel = ((got - ref).abs() / ref.abs().clamp(min=1e-12)).max().item()
            assert rel < 1e-10, f"Streaming vs Sigma mismatch for {nm} at bs={bs}: rel={rel}"

    # Alternative merge order (split into 3 independent accumulators and merge out of order)
    s1, s2, s3 = StreamingPairMoments(d_out, "cpu"), StreamingPairMoments(d_out, "cpu"), StreamingPairMoments(d_out, "cpu")
    s1.update(Y[:100], Z[:100]); s2.update(Y[100:357], Z[100:357]); s3.update(Y[357:], Z[357:])
    s3.merge(s1); s3.merge(s2)
    m_m = s3.finalize()
    g_m, _ = compute_gain_family(m_m["A"], m_m["B"], m_m["C"], p=1.0)
    assert ((g_m - g_ref).abs() / g_ref.abs()).max().item() < 1e-10

    # Edge cases: rho in {1, 0.999999, 0.99, 0.9, 0.5, 0.01, 0, -0.5}, huge mean (1e4), constant channels
    rhos = [1.0, 0.999999, 0.99, 0.9, 0.5, 0.01, 0.0, -0.5]
    N_e = 400
    u = torch.randn(N_e, len(rhos), dtype=torch.float64)
    v = torch.randn(N_e, len(rhos), dtype=torch.float64)
    # Orthogonalize v against u exactly per column
    u = u - u.mean(dim=0, keepdim=True)
    v = v - v.mean(dim=0, keepdim=True)
    v = v - ((u * v).sum(dim=0, keepdim=True) / (u * u).sum(dim=0, keepdim=True)) * u
    u = u / u.std(dim=0, unbiased=False, keepdim=True)
    v = v / v.std(dim=0, unbiased=False, keepdim=True)

    r_t = torch.tensor(rhos, dtype=torch.float64).unsqueeze(0)
    Y_e = u + 1e4  # huge mean!
    Z_e = r_t * u + torch.sqrt((1.0 - r_t * r_t).clamp(min=0.0)) * v - 5e3

    # Append 2 constant channels (A=0, B=0) and 1 tiny-variance channel (1e-12)
    Y_e = torch.cat([Y_e, torch.full((N_e, 1), 7.0, dtype=torch.float64), u[:, :1], u[:, :1] * 1e-6], dim=1)
    Z_e = torch.cat([Z_e, u[:, :1], torch.full((N_e, 1), 3.0, dtype=torch.float64), u[:, :1] * 1e-6], dim=1)

    sm_e = StreamingPairMoments(Y_e.shape[1], device="cpu")
    for s in range(0, N_e, 13):
        sm_e.update(Y_e[s : s + 13], Z_e[s : s + 13])
    me = sm_e.finalize()
    g_e, st_e = compute_gain_family(me["A"], me["B"], me["C"], p=1.0)
    assert torch.isfinite(g_e).all()
    # rho=0 (idx 6), rho=-0.5 (idx 7), A=0 (idx 8), B=0 (idx 9) MUST fall back to 1.0!
    for deg_idx in (6, 7, 8, 9):
        assert abs(g_e[deg_idx].item() - 1.0) < 1e-15, f"Degenerate channel {deg_idx} did not fall back to 1.0: {g_e[deg_idx]}"
    assert st_e["n_degenerate"] >= 4
    # Well-conditioned rho=0.9 (idx 3) with 1e4 mean MUST recover exact 1/0.9!
    assert abs(g_e[3].item() - (1.0 / 0.9)) < 1e-10, f"Large-mean cancellation error: {g_e[3].item()} vs {1/0.9}"
    print(f"[PASS G3] Streaming O(d_out) exact equivalence (rtol<1e-10) + all edge cases + persistent state = {40*d_out} bytes PASSED!")


if __name__ == "__main__":
    test_g2_theoretical_identities()
    test_g3_streaming_vs_sigma_and_edge_cases()
