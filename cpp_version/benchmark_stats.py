#!/usr/bin/env python3
"""
Statistical Significance & Ablation Benchmark Suite for ann-ip vs PyTorch.
Implements exact paired non-parametric & parametric tests (LOG-UFPB / OR best practices):
  - Exact Paired Wilcoxon Signed-Rank Test (enumerating all 2^N sign flips for N <= 20)
  - Exact Paired Permutation Test (all 2^N sign flips)
  - Paired Student's t-test + Cohen's d effect size + 95% Bootstrap CI
  - Holm-Bonferroni correction for multiple comparisons
Pure Python stdlib (zero external dependencies).
"""

import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path

BIN = Path(__file__).resolve().parent / "build" / "ann-ip"
BUILD_DIR = BIN.parent


# ======================== EXACT STATISTICAL TESTS ========================

def _rank_abs(values):
    """Assign average ranks (1-indexed) to absolute values, handling ties."""
    indexed = sorted(enumerate(values), key=lambda x: abs(x[1]))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def exact_wilcoxon_signed_rank(a, b, lower_is_better=True):
    """
    Exact paired Wilcoxon signed-rank test comparing method A vs baseline B.
    Diff d_i = (b_i - a_i) if lower_is_better else (a_i - b_i), so d_i > 0 means A beats B.
    Returns (W_plus, p_two_sided, p_one_sided_A_better).
    """
    diffs = [(bi - ai) if lower_is_better else (ai - bi) for ai, bi in zip(a, b)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 0.0, 1.0, 1.0
    ranks = _rank_abs(nz)
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0)
    w_total = sum(ranks)
    w_minus = w_total - w_plus

    if n <= 20:
        # Exact enumeration over all 2^n sign assignments
        total = 1 << n
        ge_plus = 0
        extreme_two = 0
        target_min = min(w_plus, w_minus)
        for mask in range(total):
            s = 0.0
            for bit in range(n):
                if (mask >> bit) & 1:
                    s += ranks[bit]
            if s >= w_plus - 1e-12:
                ge_plus += 1
            if min(s, w_total - s) <= target_min + 1e-12:
                extreme_two += 1
        p_one = ge_plus / total
        p_two = min(1.0, extreme_two / total)
        return w_plus, p_two, p_one
    else:
        # Normal approximation with continuity correction for n > 20
        mu = w_total / 2.0
        sigma = math.sqrt(sum(r * r for r in ranks) / 4.0)
        z = (w_plus - mu) / (sigma + 1e-12)
        p_one = 0.5 * math.erfc(z / math.sqrt(2.0))
        p_two = min(1.0, 2.0 * min(p_one, 1.0 - p_one))
        return w_plus, p_two, p_one


def exact_paired_permutation(a, b, lower_is_better=True):
    """Exact paired permutation test across all 2^N sign flips (N <= 20)."""
    diffs = [(bi - ai) if lower_is_better else (ai - bi) for ai, bi in zip(a, b)]
    n = len(diffs)
    obs = sum(diffs) / n
    if n <= 20:
        total = 1 << n
        ge_one = 0
        ge_two = 0
        for mask in range(total):
            s = 0.0
            for bit in range(n):
                s += diffs[bit] if ((mask >> bit) & 1) else -diffs[bit]
            m = s / n
            if m >= obs - 1e-12:
                ge_one += 1
            if abs(m) >= abs(obs) - 1e-12:
                ge_two += 1
        return ge_two / total, ge_one / total
    else:
        rng = random.Random(12345)
        reps = 10000
        ge_one = 0
        ge_two = 0
        for _ in range(reps):
            m = sum(d if rng.random() < 0.5 else -d for d in diffs) / n
            if m >= obs - 1e-12:
                ge_one += 1
            if abs(m) >= abs(obs) - 1e-12:
                ge_two += 1
        return (ge_two + 1) / (reps + 1), (ge_one + 1) / (reps + 1)


def bootstrap_ci_diff(a, b, lower_is_better=True, reps=5000):
    """95% bootstrap confidence interval of mean improvement (A over B)."""
    diffs = [(bi - ai) if lower_is_better else (ai - bi) for ai, bi in zip(a, b)]
    n = len(diffs)
    rng = random.Random(42)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def cohens_d_paired(a, b, lower_is_better=True):
    diffs = [(bi - ai) if lower_is_better else (ai - bi) for ai, bi in zip(a, b)]
    if len(diffs) < 2:
        return 0.0
    sd = statistics.stdev(diffs)
    return (statistics.mean(diffs) / sd) if sd > 1e-12 else 0.0


def holm_bonferroni(p_values):
    """Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def run_cmd(args):
    proc = subprocess.run(
        [str(BIN)] + [str(x) for x in args],
        cwd=str(BUILD_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("JSON_RESULT:"):
            return json.loads(line[len("JSON_RESULT:"):])
    raise RuntimeError(f"Missing JSON_RESULT in output:\n{proc.stdout}\n{proc.stderr}")


def summarize_and_test(title, results_by_method, metric_key, lower_is_better, primary_method, baselines, extra_metrics=None):
    print(f"\n{'=' * 102}")
    print(f" {title}  |  Primary Metric: {metric_key} ({'lower is better' if lower_is_better else 'higher is better'})  |  N={len(results_by_method[primary_method])} paired seeds")
    print(f"{'=' * 102}")

    # Summary table
    hdr = f"{'Method':<34} {'Mean ± Std':>18} {'Median':>10}"
    extra_metrics = extra_metrics or []
    for em in extra_metrics:
        hdr += f" {em:>13}"
    print(hdr)
    print("-" * len(hdr))
    for name, rows in results_by_method.items():
        vals = [r[metric_key] for r in rows]
        mu = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        med = statistics.median(vals)
        line = f"{name:<34} {mu:>8.4f} ± {sd:<7.4f} {med:>10.4f}"
        for em in extra_metrics:
            em_mu = statistics.mean(r[em] for r in rows)
            line += f" {em_mu:>13.3f}"
        print(line)

    # Pairwise statistical significance tests: primary_method vs each baseline
    print(f"\nPaired Significance Tests ({primary_method} vs baselines):")
    a_vals = [r[metric_key] for r in results_by_method[primary_method]]

    raw_rows = []
    for base in baselines:
        b_vals = [r[metric_key] for r in results_by_method[base]]
        diffs = [(bi - ai) if lower_is_better else (ai - bi) for ai, bi in zip(a_vals, b_vals)]
        wins = sum(1 for d in diffs if d > 1e-9)
        ties = sum(1 for d in diffs if abs(d) <= 1e-9)
        losses = sum(1 for d in diffs if d < -1e-9)
        w_stat, p_wilc_2, p_wilc_1 = exact_wilcoxon_signed_rank(a_vals, b_vals, lower_is_better)
        p_perm_2, p_perm_1 = exact_paired_permutation(a_vals, b_vals, lower_is_better)
        ci_lo, ci_hi = bootstrap_ci_diff(a_vals, b_vals, lower_is_better)
        d_eff = cohens_d_paired(a_vals, b_vals, lower_is_better)
        raw_rows.append((base, statistics.mean(diffs), ci_lo, ci_hi, d_eff, f"{wins}/{ties}/{losses}", p_wilc_2, p_wilc_1, p_perm_2))

    adj_p = holm_bonferroni([r[6] for r in raw_rows])

    print(f"{'Baseline':<28} {'MeanGain':>10} {'95% CI':>21} {'Cohen d':>8} {'W/T/L':>8} {'p(Wilc2)':>9} {'p(Holm)':>9} {'p(Perm2)':>9} {'Sig':>5}")
    print("-" * 112)
    for idx, (base, gain, lo, hi, d_eff, wtl, pw2, pw1, pp2) in enumerate(raw_rows):
        ph = adj_p[idx]
        sig = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else "ns"))
        print(f"{base:<28} {gain:>+10.4f} [{lo:>+8.4f}, {hi:>+8.4f}] {d_eff:>+8.2f} {wtl:>8} {pw2:>9.4f} {ph:>9.4f} {pp2:>9.4f} {sig:>5}")


def run_exp_ternary(seeds):
    """Experiment 1: 1.58-bit Ternary Neural Networks (PTQ + QAT-STE vs ann-ip Ternary MIP + STE-Refined MIP)."""
    configs = [
        ("Student_Performance (n=10k, 5-32-32-1, REG)", "../../data/student_processed.csv", "reg", "5,32,32,1", 96, 1.0, "test_mae", True, ["test_r2", "sparsity", "time"]),
        ("Churn_Modelling (n=10k, 11-32-32-1, CLS)", "../../data/churn_processed.csv", "cls", "11,32,32,1", 96, 1.0, "test_acc", False, ["test_f1", "test_logloss", "time"]),
    ]
    for title, data, task, layers, batch, tlim, metric, lower_better, extras in configs:
        res = {
            "PyTorch FP32 (Dense ref)": [],
            "PyTorch Ternary PTQ (1.58b)": [],
            "ann-ip PTQ-MIP (no QAT)": [],
            "PyTorch Ternary QAT-STE (1.58b)": [],
            "ann-ip STE + Ternary MIP (1.58b)": [],
        }
        for s in seeds:
            out_ptq = run_cmd([0, 5, 0.25, 0.0, 1, tlim, "--data", data, "--task", task, "--layers", layers,
                               "--batch", batch, "--target-step", 0.0, "--seed", s, "--threads", 16, "--quiet"])
            out_ste_mip = run_cmd([0, 5, 0.25, 0.0, 1, tlim, "--data", data, "--task", task, "--layers", layers,
                                   "--batch", batch, "--target-step", 0.02, "--refine-ste", "--seed", s, "--threads", 16, "--quiet"])
            res["PyTorch FP32 (Dense ref)"].append(out_ptq["torch_dense"])
            res["PyTorch Ternary PTQ (1.58b)"].append(out_ptq["torch_ptq"])
            res["ann-ip PTQ-MIP (no QAT)"].append(out_ptq["annip"])
            res["PyTorch Ternary QAT-STE (1.58b)"].append(out_ptq["torch_ste"])
            res["ann-ip STE + Ternary MIP (1.58b)"].append(out_ste_mip["annip"])

        summarize_and_test(
            f"EXP 1A (PTQ 1.58-bit, ZERO RETRAINING): {title}",
            res, metric, lower_better,
            primary_method="ann-ip PTQ-MIP (no QAT)",
            baselines=["PyTorch Ternary PTQ (1.58b)"],
            extra_metrics=extras,
        )
        summarize_and_test(
            f"EXP 1B (QAT 1.58-bit, STE vs STE+MIP): {title}",
            res, metric, lower_better,
            primary_method="ann-ip STE + Ternary MIP (1.58b)",
            baselines=["PyTorch Ternary QAT-STE (1.58b)", "PyTorch Ternary PTQ (1.58b)"],
            extra_metrics=extras,
        )


def run_exp_compression(seeds):
    """Experiment 2: Extreme Compression (~75-85% Sparsity) + Full Ablation Study (Regression & Classification)."""
    configs = [
        ("Student_Performance (n=10k, 5-64-64-1, REG ~76% Sparse)", "../../data/student_processed.csv", "reg", "5,64,64,1", 0.35, 0.008, 128, 1.0, "test_mae", True, ["test_r2", "sparsity", "l1"]),
        ("Churn_Modelling (n=10k, 11-64-64-1, CLS ~70% Sparse)", "../../data/churn_processed.csv", "cls", "11,64,64,1", 0.35, 0.012, 128, 1.0, "test_acc", False, ["test_f1", "test_logloss", "sparsity"]),
    ]
    for title, data, task, layers, delta, lam, batch, tlim, metric, lower_better, extras in configs:
        res = {
            "PyTorch AdamW (Dense ref)": [],
            "PyTorch + MagPrune (no FT)": [],
            "PyTorch + MagPrune + FT": [],
            "Ablation 1: ann-ip (NoFT, pure MIP)": [],
            "Ablation 2: ann-ip (NoSens + FT)": [],
            "ann-ip Mode 4 (SensMIP + FT + LP)": [],
        }
        for s in seeds:
            out_full = run_cmd([0, 4, delta, lam, 2, tlim, "--data", data, "--task", task, "--layers", layers,
                                "--batch", batch, "--target-step", 0.01, "--seed", s, "--threads", 16, "--quiet"])
            out_noft = run_cmd([0, 4, delta, lam, 2, tlim, "--data", data, "--task", task, "--layers", layers,
                                "--batch", batch, "--target-step", 0.01, "--seed", s, "--threads", 16, "--no-finetune", "--quiet"])
            out_nosens = run_cmd([0, 4, delta, lam, 2, tlim, "--data", data, "--task", task, "--layers", layers,
                                  "--batch", batch, "--target-step", 0.01, "--seed", s, "--threads", 16, "--no-sensitivity", "--quiet"])

            res["PyTorch AdamW (Dense ref)"].append(out_full["torch_dense"])
            res["PyTorch + MagPrune (no FT)"].append(out_full["torch_mp"])
            res["PyTorch + MagPrune + FT"].append(out_full["torch_mp_ft"])
            res["Ablation 1: ann-ip (NoFT, pure MIP)"].append(out_noft["annip"])
            res["Ablation 2: ann-ip (NoSens + FT)"].append(out_nosens["annip"])
            res["ann-ip Mode 4 (SensMIP + FT + LP)"].append(out_full["annip"])

        summarize_and_test(
            f"EXP 2 (EXTREME COMPRESSION & ABLATIONS): {title}",
            res, metric, lower_better,
            primary_method="ann-ip Mode 4 (SensMIP + FT + LP)",
            baselines=["PyTorch + MagPrune (no FT)", "PyTorch + MagPrune + FT", "Ablation 1: ann-ip (NoFT, pure MIP)", "Ablation 2: ann-ip (NoSens + FT)"],
            extra_metrics=extras,
        )


def run_exp_constraints(seeds):
    """Experiment 3: Hard Demographic Parity Fairness Constraint on Churn_Modelling (10k rows)."""
    res_fair = {
        "PyTorch AdamW (Unconstrained)": [],
        "PyTorch + Soft Fairness Penalty": [],
        "ann-ip Hard-Fair Convex BCE LP": [],
    }
    for s in seeds:
        out = run_cmd([0, 3, 0.10, 0.0002, 1, 0.5, "--data", "../../data/churn_processed.csv", "--task", "cls",
                       "--layers", "11,32,32,1", "--batch", 96, "--target-step", 0.0,
                       "--fair-col", 3, "--fair-eps", 0.0, "--fair-penalty", 2.0, "--seed", s, "--threads", 16, "--quiet"])
        res_fair["PyTorch AdamW (Unconstrained)"].append(out["torch_dense"])
        res_fair["PyTorch + Soft Fairness Penalty"].append(out["torch_fair_soft"])
        res_fair["ann-ip Hard-Fair Convex BCE LP"].append(out["annip"])

    summarize_and_test(
        "EXP 3 (HARD FAIRNESS — Churn Gender Disparity %, lower=fairer)",
        res_fair, "fair_pred_disp", True,
        primary_method="ann-ip Hard-Fair Convex BCE LP",
        baselines=["PyTorch AdamW (Unconstrained)", "PyTorch + Soft Fairness Penalty"],
        extra_metrics=["fair_prob_disp", "test_acc", "test_f1", "test_logloss"],
    )
    summarize_and_test(
        "EXP 3 (HARD FAIRNESS — Churn Test Accuracy %, higher=better)",
        res_fair, "test_acc", False,
        primary_method="ann-ip Hard-Fair Convex BCE LP",
        baselines=["PyTorch AdamW (Unconstrained)", "PyTorch + Soft Fairness Penalty"],
        extra_metrics=["test_f1", "fair_pred_disp", "fair_prob_disp"],
    )


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    seeds = list(range(100, 100 + n_seeds))

    if which in ("all", "ternary"):
        run_exp_ternary(seeds)
    if which in ("all", "compression"):
        run_exp_compression(seeds)
    if which in ("all", "constraints"):
        run_exp_constraints(seeds)
