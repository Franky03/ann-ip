#!/usr/bin/env python3
"""Run Astra Ablation #6 (10 paired seeds): RTN+LP vs MIP+LP and Layer-Matched MagPrune+FT+LP vs Mode 4."""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, "/home/kaiky/ann-ip/cpp_version")
from benchmark_stats import run_cmd, exact_wilcoxon_signed_rank, holm_bonferroni, cohens_d_paired

seeds = list(range(100, 110))
out_all = {}

# 1. Ternary PTQ (1.58-bit): RTN vs RTN+LP (8k) vs Ours MIP+LP (8k) vs QAT-STE
for name, data, task, layers, metric, lower in [
    ("student_ternary", "../../data/student_processed.csv", "reg", "5,32,32,1", "test_mae", True),
    ("churn_ternary", "../../data/churn_processed.csv", "cls", "11,32,32,1", "test_f1", False),
]:
    rows = {"torch_dense": [], "torch_ptq": [], "torch_ptq_lp": [], "annip": [], "torch_ste": []}
    for s in seeds:
        r = run_cmd([0, 5, 0.25, 0.0, 1, 1.0, "--data", data, "--task", task, "--layers", layers,
                     "--batch", 96, "--target-step", 0.0, "--seed", s, "--threads", 16, "--quiet"])
        for k in rows:
            rows[k].append(r[k])
    out_all[name] = rows
    print(f"\n=== {name} ({metric}, N=10) ===")
    for k, vals in rows.items():
        arr = [v[metric] for v in vals]
        extra = f" | acc={statistics.mean(v['test_acc'] for v in vals):.2f}%" if task == "cls" else ""
        print(f"  {k:<18}: {statistics.mean(arr):.4f} ± {statistics.stdev(arr):.4f}{extra}")
    a = [v[metric] for v in rows["annip"]]
    for bname in ["torch_ptq", "torch_ptq_lp", "torch_ste"]:
        b = [v[metric] for v in rows[bname]]
        _, p2, _ = exact_wilcoxon_signed_rank(a, b, lower)
        d = cohens_d_paired(a, b, lower)
        w = sum(1 for ai, bi in zip(a, b) if ((bi - ai) if lower else (ai - bi)) > 1e-9)
        print(f"  Ours vs {bname:<14}: W/L={w}/{10-w} | d={d:+.2f} | p_exact={p2:.4f}")

# 2. Extreme Sparsity (~81.8%) on Student 5-64-64-1: Global MagP+FT, Global MagP+FT+LP, Layer-Matched MagP+FT+LP vs Ours Mode 4
rows_ex = {"torch_dense": [], "torch_mp": [], "torch_mp_ft": [], "torch_mp_ft_lp": [], "torch_mp_layer_ft_lp": [], "annip": []}
for s in seeds:
    r = run_cmd([0, 4, 0.35, 0.018, 2, 1.0, "--data", "../../data/student_processed.csv", "--task", "reg",
                 "--layers", "5,64,64,1", "--batch", 128, "--target-step", 0.01, "--seed", s, "--threads", 16, "--quiet"])
    for k in rows_ex:
        rows_ex[k].append(r[k])
out_all["student_extreme_82"] = rows_ex
print("\n=== student_extreme_82 (test_mae, N=10) ===")
for k, vals in rows_ex.items():
    arr = [v["test_mae"] for v in vals]
    sp = statistics.mean(v["sparsity"] for v in vals)
    print(f"  {k:<22}: MAE={statistics.mean(arr):.4f} ± {statistics.stdev(arr):.4f} | spars={sp:.1f}%")
a = [v["test_mae"] for v in rows_ex["annip"]]
for bname in ["torch_mp", "torch_mp_ft", "torch_mp_ft_lp", "torch_mp_layer_ft_lp", "torch_dense"]:
    b = [v["test_mae"] for v in rows_ex[bname]]
    _, p2, _ = exact_wilcoxon_signed_rank(a, b, True)
    d = cohens_d_paired(a, b, True)
    w = sum(1 for ai, bi in zip(a, b) if bi - ai > 1e-9)
    print(f"  Ours vs {bname:<20}: W/L={w}/{10-w} | d={d:+.2f} | p_exact={p2:.4f}")

Path("/home/kaiky/ann-ip/cpp_version/results_tabular_v2.json").write_text(json.dumps(out_all, indent=2))
print("\nSaved cpp_version/results_tabular_v2.json")
