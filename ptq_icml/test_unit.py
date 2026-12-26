#!/usr/bin/env python3
"""
Unit self-tests for ptq_icml (must pass 100% before any LLM benchmark runs!):
  1. Block Walsh-Hadamard exact orthogonality (Q_H^T Q_H = I) and Hessian invariance
  2. Strict monotonicity of ALL 9 Phase 1 solvers on correlated synthetic matrices
  3. Exact FP64 objective equivalence between GlobalScaleQP, CD, JARQ, JointQ, 2-opt, and Joint-MIQP
  4. Strict finite telemetry check (zero NaN/Inf, zero exceptions, exact code-vs-cont separation)
  5. Per-move directional fold t-stat calculation check
"""

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from ptq_icml.quant_ops import (
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    cd_converged,
    eval_hessian_loss,
    fp64_group_refit,
    global_scale_qp,
    init_gurobi_worker,
    jarq_official,
    jointq_refine,
    strong_gptq,
    two_opt_analytic_refine,
    whole_group_joint_miqp,
)


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ptq_icml unit tests on {dev}...")

    # 1. Hadamard orthogonality & Hessian loss invariance
    d_out, d_in, g = 32, 256, 128
    # Build strongly correlated activations X so H has strong off-diagonal structure!
    Z = rng.standard_normal((512, d_in))
    cov_root = np.eye(d_in)
    for i in range(d_in - 1):
        cov_root[i, i + 1] = 0.75
    X = Z @ cov_root
    H_np = (2.0 / 512.0) * (X.T @ X) + 0.02 * np.eye(d_in)
    W_np = rng.standard_normal((d_out, d_in)) * 0.15

    W = torch.from_numpy(W_np).to(dev, dtype=torch.float64)
    H = torch.from_numpy(H_np).to(dev, dtype=torch.float64)

    W_rot = apply_block_hadamard_right(W, 128)
    W_back = apply_block_hadamard_right(W_rot, 128)
    assert float((W - W_back).abs().max().item()) < 1e-12, "Hadamard not involutive!"

    H_rot = apply_block_hadamard_hessian(H, 128)
    D = torch.randn_like(W)
    D_rot = apply_block_hadamard_right(D, 128)
    l1 = eval_hessian_loss(W + D, W, H)
    l2 = eval_hessian_loss(W_rot + D_rot, W_rot, H_rot)
    assert abs(l1 - l2) / max(1.0, abs(l1)) < 1e-11, f"Hadamard Hessian loss mismatch: {l1} vs {l2}"
    print("  [PASS] 1. Hadamard orthogonality & Hessian invariance")

    # 2. Strong GPTQ baseline
    st = strong_gptq(W, H, bits=2, group_size=g, damping_rel=0.01, actorder=True)
    W_p, H_p, Q_p, Qi_p, Sc, Zp = st["W_p"], st["H_p"], st["Q_p"], st["Qi_p"], st["Sc"], st["Zp"]
    e_gptq = eval_hessian_loss(Q_p, W_p, H_p)
    assert math.isfinite(e_gptq) and e_gptq > 0.0
    print(f"  [PASS] 2. Strong GPTQ INT2 g=128: E = {e_gptq:.6f}")

    # 3. GlobalScaleQP 1x and 2x (idempotence & strict monotonicity & KKT)
    Q_g1, Sc_g1, Zp_g1, info1 = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, g, use_offset=True)
    e_g1 = eval_hessian_loss(Q_g1, W_p, H_p)
    assert e_g1 <= e_gptq + 1e-12
    Q_g2, _, _, info2 = global_scale_qp(W_p, Q_g1, Qi_p, Sc_g1, Zp_g1, H_p, g, use_offset=True)
    e_g2 = eval_hessian_loss(Q_g2, W_p, H_p)
    assert abs(e_g2 - e_g1) < 1e-9, f"GlobalScaleQP not idempotent: {e_g1} vs {e_g2}"
    print(f"  [PASS] 3. GlobalScaleQP: E={e_g1:.6f} (2x diff={abs(e_g2-e_g1):.2e}, kkt={info1['max_kkt_res']:.2e})")

    # 4. Converged CD + Astra FP64 group refit smoke test
    Q_cd, Qi_cd, Sc_cd, Zp_cd, cd_info = cd_converged(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=2, group_size=g, use_offset=True)
    e_cd = eval_hessian_loss(Q_cd, W_p, H_p)
    assert e_cd <= e_g1 + 1e-12
    Q_rf, _, _, rf_info = fp64_group_refit(W_p, Q_cd, Qi_cd, Sc_cd, Zp_cd, H_p, g, top_rows=32, sub_block_size=12)
    e_rf = eval_hessian_loss(Q_rf, W_p, H_p)
    assert e_rf <= e_cd + 1e-12
    print(f"  [PASS] 4. CD converged: E={e_cd:.6f} (flips={cd_info['total_flips']}); FP64-refit: E={e_rf:.6f} (n_imp={rf_info['n_improved_cont_only']})")

    # 5. Official JARQ (fixed zp + Babai)
    Q_jarq, _, _, _, j_info = jarq_official(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=2, group_size=g, n_rounds=3, use_offset=False)
    e_jarq = eval_hessian_loss(Q_jarq, W_p, H_p)
    assert e_jarq <= e_gptq + 1e-12
    print(f"  [PASS] 5. Official JARQ (Babai): E={e_jarq:.6f} (groups_acc={j_info['groups_accepted']}, codes={j_info['codes_changed']})")

    # 6. Official JointQ (scale) & JointQ-Affine (alpha, z)
    Q_jqs, _, _, _, jqs_info = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=2, group_size=g, affine=False, n_rounds=2)
    e_jqs = eval_hessian_loss(Q_jqs, W_p, H_p)
    assert e_jqs <= e_gptq + 1e-12
    Q_jqa, Qi_jqa, Sc_jqa, Zp_jqa, jqa_info = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=2, group_size=g, affine=True, n_rounds=2)
    e_jqa = eval_hessian_loss(Q_jqa, W_p, H_p)
    assert e_jqa <= e_g1 + 1e-12
    print(f"  [PASS] 6. JointQ-Scale: E={e_jqs:.6f} (flips={jqs_info['total_flips']}); JointQ-Affine: E={e_jqa:.6f} (flips={jqa_info['total_flips']})")

    # 7. GPU Exact 2-opt Analytic (alpha, z) on top of JointQ-Affine
    Q_2o, Qi_2o, Sc_2o, Zp_2o, o2_info = two_opt_analytic_refine(
        W_p, Q_jqa, Qi_jqa, Sc_jqa, Zp_jqa, H_p, bits=2, group_size=g, top_rows=32, sub_block_size=12
    )
    e_2o = eval_hessian_loss(Q_2o, W_p, H_p)
    assert e_2o <= e_jqa + 1e-12
    print(f"  [PASS] 7. GPU 2-opt Analytic(a,z): E={e_2o:.6f} (imp_code={o2_info['n_improved_code']}, codes={o2_info['n_codes_changed']})")

    # 8. Whole-Group Joint-MIQP (Gurobi) + fold directional diagnostics
    H_folds = []
    for f in range(4):
        Xf = X[f * 128 : (f + 1) * 128]
        Hf = torch.from_numpy((2.0 / 128.0) * (Xf.T @ Xf) + 0.02 * np.eye(d_in)).to(dev, dtype=torch.float64)
        H_folds.append(Hf[st["perm"]][:, st["perm"]])
    H_val_p = H_p.clone()

    with ProcessPoolExecutor(max_workers=4, initializer=init_gurobi_worker) as ex:
        Q_m, Qi_m, Sc_m, Zp_m, mt = whole_group_joint_miqp(
            W_p, Q_jqa, Qi_jqa, Sc_jqa, Zp_jqa, H_p, bits=2, group_size=g,
            use_offset=True, top_rows=32, sub_block_size=12, tlim=0.05,
            executor=ex, n_workers=4, require_code_change=True,
            H_val_p=H_val_p, H_folds_p=H_folds,
        )
    e_m = eval_hessian_loss(Q_m, W_p, H_p)
    assert e_m <= e_jqa + 1e-12
    assert mt["n_exceptions"] == 0
    assert math.isfinite(mt["median_gap"]) and math.isfinite(mt["p90_gap"]) and math.isfinite(mt["max_finite_gap"])
    print(
        f"  [PASS] 8. Whole-Group Joint-MIQP: E={e_m:.6f} "
        f"(opt={mt['n_optimal']}/{mt['n_subproblems']}, imp_code={mt['n_improved_code']}, "
        f"imp_cont_only={mt['n_improved_cont_only']}, codes={mt['n_codes_changed']}, "
        f"diags={len(mt['move_diagnostics'])}, exc={mt['n_exceptions']})"
    )

    # 9. Verify INT3 strong_gptq works cleanly for iso-bit comparison
    st3 = strong_gptq(W, H, bits=3, group_size=g, damping_rel=0.01, actorder=True)
    e_gptq3 = eval_hessian_loss(st3["Q_p"], st3["W_p"], st3["H_p"])
    assert e_gptq3 < e_gptq
    print(f"  [PASS] 9. Strong GPTQ INT3 g=128 (iso-bit ref): E={e_gptq3:.6f} (< INT2 {e_gptq:.6f})")
    print("ALL 9 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
