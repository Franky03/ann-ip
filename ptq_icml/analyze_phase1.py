#!/usr/bin/env python3
"""
Automated Phase 1 Go/No-Go Analyzer & Report Generator (reads strictly from JSONs — zero hand-copied numbers!).
"""

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np

from ptq_icml.metrics import paired_nll_significance

RESULTS_DIR = Path("/home/kaiky/ann-ip/ptq_icml/results")


def summarize_phase1a(path: Path):
    if not path.exists():
        print(f"No Phase 1A JSON yet at {path}")
        return
    with open(path) as f:
        data = json.load(f)

    runs = data.get("runs", {})
    models = sorted({k.split("__")[0] for k in runs})
    order = [
        "dense", "gptq_int3", "gptq", "global_scale_qp", "global_scale_qp2",
        "jarq_official", "jointq_scale", "jointq_affine",
        "cd_converged", "cd_fp64_refit", "two_opt_analytic",
        "cd_joint_miqp", "jointq_miqp",
        "had128_gptq", "had128_jointq_affine", "had128_two_opt", "had128_jointq_miqp",
    ]

    for m in models:
        print(f"\n{'='*138}")
        print(f" PHASE 1A GO/NO-GO MATRIX — {m} (C4 calib 128x512, g=128, true_sequential=True)")
        print(f"{'='*138}")
        print(
            f"{'Tag':<22} {'Bits(L/F)':>10} {'WT2↓':>8} {'C4↓':>8} {'KL↓':>7} "
            f"{'E_cal(64)':>10} {'E_val(64)':>10} {'E_val(BF)':>10} {'Time':>7} {'Codes/Opt%':>18}"
        )
        print("-" * 138)
        for tag in order:
            key = f"{m}__{tag}"
            if key not in runs:
                continue
            r = runs[key]
            bb = r.get("bit_budget", {})
            b_str = f"{bb.get('bits_linear_theory', 16.0):.2f}/{bb.get('bits_full_model', 16.0):.2f}"
            qi = r.get("quant_info", {})
            ec = qi.get("E_calib_final_fp64", 0.0)
            ev64 = qi.get("E_heldout_final_fp64", 0.0)
            evbf = qi.get("E_heldout_final_bf16", 0.0)
            mt = qi.get("miqp_telemetry", {})
            rs = qi.get("refiner_stats", {})
            if mt.get("n_subproblems", 0) > 0:
                extra = f"c={mt['n_codes_changed']}({100*mt.get('opt_rate',0):.0f}%)"
            elif "n_codes_changed" in rs:
                extra = f"c={rs['n_codes_changed']}"
            elif "total_flips" in rs:
                extra = f"fl={rs['total_flips']}"
            elif "n_improved_cont_only" in rs:
                extra = f"cont={rs['n_improved_cont_only']}"
            elif "codes_changed" in rs:
                extra = f"c={rs['codes_changed']}"
            else:
                extra = "-"
            print(
                f"{tag:<22} {b_str:>10} {r['wt2_ppl']:>8.3f} {r['c4_ppl']:>8.3f} {r['kl_teacher']:>7.4f} "
                f"{ec:>10.1f} {ev64:>10.1f} {evbf:>10.1f} {r['total_time_s']:>6.1f}s {extra:>18}"
            )

        # Paired MBB summary for key Go/No-Go questions
        pairs = [
            ("cd_fp64_refit", "cd_converged", "Astra FP64-refit vs CD"),
            ("jointq_affine", "jarq_official", "JointQ-Affine vs JARQ-Official"),
            ("jointq_affine", "cd_converged", "JointQ-Affine vs CD"),
            ("two_opt_analytic", "jointq_affine", "GPU 2-opt(a,z) vs JointQ-Affine"),
            ("cd_joint_miqp", "cd_converged", "CD+MIQP vs CD"),
            ("jointq_miqp", "jointq_affine", "JointQ+MIQP vs JointQ-Affine"),
            ("jointq_miqp", "two_opt_analytic", "JointQ+MIQP vs GPU 2-opt"),
            ("had128_two_opt", "had128_jointq_affine", "Had128: 2-opt vs JointQ-Affine"),
            ("had128_jointq_miqp", "had128_jointq_affine", "Had128: MIQP vs JointQ-Affine"),
        ]
        print(f"\n  Key Paired MBB Comparisons ({m}):")
        for a, b, desc in pairs:
            ka, kb = f"{m}__{a}", f"{m}__{b}"
            if ka in runs and kb in runs:
                cw = paired_nll_significance(a, runs[ka]["wt2_nlls"], b, runs[kb]["wt2_nlls"])
                cc = paired_nll_significance(a, runs[ka]["c4_nlls"], b, runs[kb]["c4_nlls"])
                print(
                    f"    {desc:<34} | WT2: {cw['ppl_a']:.3f} vs {cw['ppl_b']:.3f} "
                    f"(ΔNLL={cw['nll_gain']:+.4f}, p={cw['p_mbb']:.4f} {cw['sig']:<3}) | "
                    f"C4: {cc['ppl_a']:.3f} vs {cc['ppl_b']:.3f} "
                    f"(ΔNLL={cc['nll_gain']:+.4f}, p={cc['p_mbb']:.4f} {cc['sig']:<3})"
                )

        # Directional fold t-stat diagnostics!
        for tag in ("cd_joint_miqp", "jointq_miqp", "had128_jointq_miqp"):
            key = f"{m}__{tag}"
            if key in runs:
                md = runs[key].get("quant_info", {}).get("move_diagnostics_summary", {})
                if md:
                    print(
                        f"\n  Direction-A Fold t-stat Audit ({key}): "
                        f"n={md['n_moves_logged']}, frac_helpful_val={100*md['frac_moves_helpful_on_heldout']:.1f}%, "
                        f"corr(t, d_val)={md['corr_tstat_vs_dval']:+.3f}"
                    )
                    for bkt, st in md.get("by_tstat_bucket", {}).items():
                        print(
                            f"    t in {bkt:<8}: n={st['count']:>5d} | helpful_val={100*st['frac_helpful']:>5.1f}% "
                            f"| mean_d_cal={st['mean_d_calib']:+.3e} | mean_d_val={st['mean_d_heldout']:+.3e}"
                        )


def summarize_phase1b(path: Path):
    if not path.exists():
        return
    with open(path) as f:
        data = json.load(f)
    runs = data.get("runs", {})
    if not runs:
        return
    models = sorted({k.split("__")[0] for k in runs})
    for m in models:
        print(f"\n{'='*130}")
        print(f" PHASE 1B CAUSAL OVERFITTING DIAGNOSTICS — {m}")
        print(f"{'='*130}")
        dtags = sorted({k.split("__")[1] for k in runs if k.startswith(m + "__")})
        for dt in dtags:
            row_str = f"  {dt:<22}"
            for meth in ("jointq_affine", "two_opt_analytic", "jointq_miqp"):
                k = f"{m}__{dt}__{meth}"
                if k in runs:
                    r = runs[k]
                    qi = r["quant_info"]
                    row_str += (
                        f" | {meth[:6]}: WT2={r['wt2_ppl']:.2f} C4={r['c4_ppl']:.2f} "
                        f"KL={r['kl_teacher']:.3f} Ev={qi['E_heldout_final_bf16']:.0f}"
                    )
            print(row_str)


if __name__ == "__main__":
    summarize_phase1a(RESULTS_DIR / "phase1a_gonogo.json")
    summarize_phase1b(RESULTS_DIR / "phase1b_diagnostics.json")
