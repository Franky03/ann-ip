#!/usr/bin/env python3
"""
Official lm-evaluation-harness runner with sample-level logging (`log_samples=True`),
exact paired McNemar test per task, and stratified paired bootstrap on macro-average accuracy.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest


STANDARD_TASKS = [
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "winogrande",
    "boolq",
    "piqa",
]


def evaluate_model_lmeval(
    model,
    tokenizer,
    tasks: List[str] = STANDARD_TASKS,
    batch_size: str = "auto",
    device: str = "cuda",
    limit=None,
) -> Dict:
    """
    Evaluate an in-memory HuggingFace CausalLM using the official lm-evaluation-harness
    returning both official task metrics AND exact per-example binary correctness arrays
    (for exact paired McNemar tests and stratified paired bootstrap!).
    """
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    model.to(device)
    model.eval()
    hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, device=device)
    out = lm_eval.simple_evaluate(
        model=hflm,
        tasks=tasks,
        num_fewshot=0,
        batch_size=batch_size,
        limit=limit,
        log_samples=True,
    )
    model.to("cpu")

    task_metrics = {}
    sample_correctness = {}
    acc_list = []

    for t in tasks:
        res_t = out["results"][t]
        # Prefer acc_norm where officially defined (ARC-C, HellaSwag, PIQA), else acc
        if "acc_norm,none" in res_t and t in ("arc_challenge", "hellaswag", "piqa"):
            metric_key = "acc_norm"
            val = float(res_t["acc_norm,none"])
        else:
            metric_key = "acc"
            val = float(res_t["acc,none"])
        task_metrics[t] = {"metric": metric_key, "value": val, "raw": {k: v for k, v in res_t.items() if isinstance(v, (int, float))}}
        acc_list.append(val)

        # Extract per-example binary correctness in doc_id order for exact paired McNemar!
        samples = sorted(out["samples"][t], key=lambda s: s["doc_id"])
        sample_correctness[t] = [int(round(float(s[metric_key]))) for s in samples]

    return {
        "lm_eval_version": getattr(lm_eval, "__version__", "unknown"),
        "tasks": tasks,
        "macro_avg": float(np.mean(acc_list)),
        "task_metrics": task_metrics,
        "sample_correctness": sample_correctness,
    }


def paired_zeroshot_significance(
    eval_a: Dict,
    eval_b: Dict,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict:
    """
    Exact paired McNemar test per task + stratified paired bootstrap on macro-average accuracy.
    Positive delta means eval_a > eval_b.
    """
    per_task = {}
    tasks = eval_a["tasks"]
    arr_a = []
    arr_b = []

    for t in tasks:
        ca = np.asarray(eval_a["sample_correctness"][t], dtype=np.int32)
        cb = np.asarray(eval_b["sample_correctness"][t], dtype=np.int32)
        assert len(ca) == len(cb), f"Task {t} sample count mismatch: {len(ca)} vs {len(cb)}"
        n10 = int(np.sum((ca == 1) & (cb == 0)))  # A right, B wrong
        n01 = int(np.sum((ca == 0) & (cb == 1)))  # A wrong, B right
        n_disc = n10 + n01
        p_mcnemar = float(binomtest(n10, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
        diff = float(np.mean(ca) - np.mean(cb))
        per_task[t] = {
            "n": int(len(ca)),
            "acc_a": float(np.mean(ca)),
            "acc_b": float(np.mean(cb)),
            "delta_pp": 100.0 * diff,
            "n10": n10,
            "n01": n01,
            "p_mcnemar": p_mcnemar,
        }
        arr_a.append(ca)
        arr_b.append(cb)

    # Stratified paired bootstrap for macro-average accuracy
    rng = np.random.RandomState(seed)
    obs_macro = float(np.mean([per_task[t]["delta_pp"] for t in tasks]))
    boot_deltas = np.zeros(n_boot, dtype=np.float64)
    for t_idx in range(len(tasks)):
        da = (arr_a[t_idx] - arr_b[t_idx]).astype(np.float64)
        n = len(da)
        idx = rng.randint(0, n, size=(n_boot, n))
        boot_deltas += 100.0 * da[idx].mean(axis=1)
    boot_deltas /= float(len(tasks))
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    centered = boot_deltas - obs_macro
    p_macro = float((np.sum(np.abs(centered) >= abs(obs_macro)) + 1) / (n_boot + 1))

    return {
        "macro_delta_pp": obs_macro,
        "macro_ci95_pp": [float(ci_lo), float(ci_hi)],
        "macro_p_boot": p_macro,
        "per_task": per_task,
    }
