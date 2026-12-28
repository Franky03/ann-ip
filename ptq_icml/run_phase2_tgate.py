#!/usr/bin/env python3
"""
Persistent, resumable Phase 2A Runner — Directional t-Gated Joint Refinement (ICML 2027, Direction A).

Tests whether Directional t-Gating (tau sweep + Asymmetric Teacher Alignment) solves BOTH:
  Part A (Hadamard-128): Eliminates the monotonic degradation of 2026 discrete refiners under Hadamard
                         and strictly beats had128_gptq on WT2, C4, AND Teacher KL!
  Part B (Unrotated):    Eliminates the In-Domain vs OOD double crossover and beats JARQ-Official,
                         JointQ, CD, and un-gated 2-opt/MIQP simultaneously on WT2, C4, and KL!

Uses the EXACT SAME C4-128 calibration, disjoint C4-64 val, and frozen WT2/C4 test splits as Phase 1A.
Selection of frozen tau* will be done STRICTLY on held-out `val_nll` / `kl_teacher` (zero test leakage!),
followed by zero-tuning out-of-box transfer to Qwen2.5-7B in Phase 2B.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch

from ptq_icml.data import (
    compute_model_bit_budget,
    load_c4_splits,
    load_model_cpu,
    load_tokenizer,
    load_wt2_splits,
)
from ptq_icml.gated_ops import quantize_model_phase2
from ptq_icml.metrics import (
    collect_teacher_logprobs,
    eval_kl_vs_teacher,
    eval_ppl_direct,
    get_repro_metadata,
)

RESULTS_DIR = Path("/home/kaiky/ann-ip/ptq_icml/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def atomic_save_json(path: Path, data: Dict):
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def load_or_init_json(path: Path, header: Dict) -> Dict:
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    data = {"meta": header, "runs": {}}
    atomic_save_json(path, data)
    return data


def run_phase2a(models: List[str], seed: int = 42):
    out_path = RESULTS_DIR / "phase2a_tgate.json"
    data = load_or_init_json(
        out_path,
        {
            "phase": "2A_Directional_tGate_Sweep",
            "calib_domain": "c4",
            "n_calib": 128,
            "n_val": 64,
            "calib_seqlen": 512,
            "n_folds": 8,
            "seed": seed,
            "repro": get_repro_metadata(),
        },
    )

    # (tag, method, had_blk, tau, teacher_alpha)
    configs = [
        # ---- PART A: HADAMARD-128 (Solving the Hadamard Paradox!) ----
        ("had128_global_scale_qp",        "global_scale_qp", 128, 0.0, 0.0),
        ("had128_tg_jointq_t10",          "tg_jointq",       128, 1.0, 0.0),
        ("had128_tg_jointq_t15",          "tg_jointq",       128, 1.5, 0.0),
        ("had128_tg_jointq_t20",          "tg_jointq",       128, 2.0, 0.0),
        ("had128_tg_jointq_t25",          "tg_jointq",       128, 2.5, 0.0),
        ("had128_tg_jointq_t30",          "tg_jointq",       128, 3.0, 0.0),
        ("had128_tg_jointq_2opt_t20",     "tg_jointq_2opt",  128, 2.0, 0.0),
        ("had128_tg_jointq_2opt_t25",     "tg_jointq_2opt",  128, 2.5, 0.0),
        ("had128_gptq_tg_2opt_t20",       "gptq_tg_2opt",    128, 2.0, 0.0),
        ("had128_tg_jointq_miqp_t25",     "tg_jointq_miqp",  128, 2.5, 0.0),
        # Asymmetric Teacher Alignment + Directional t-Gate under Hadamard-128
        ("had128_asym025_gscale",         "global_scale_qp", 128, 0.0, 0.25),
        ("had128_asym025_tg_jq2o_t20",    "tg_jointq_2opt",  128, 2.0, 0.25),
        ("had128_asym050_tg_jq2o_t20",    "tg_jointq_2opt",  128, 2.0, 0.50),

        # ---- PART B: UNROTATED (Solving the OOD Double Crossover!) ----
        ("unrot_tg_cd_t15",               "tg_cd",             0, 1.5, 0.0),
        ("unrot_tg_cd_t25",               "tg_cd",             0, 2.5, 0.0),
        ("unrot_tg_jointq_t10",           "tg_jointq",         0, 1.0, 0.0),
        ("unrot_tg_jointq_t15",           "tg_jointq",         0, 1.5, 0.0),
        ("unrot_tg_jointq_t20",           "tg_jointq",         0, 2.0, 0.0),
        ("unrot_tg_jointq_t25",           "tg_jointq",         0, 2.5, 0.0),
        ("unrot_tg_jointq_t30",           "tg_jointq",         0, 3.0, 0.0),
        ("unrot_tg_jointq_2opt_t20",      "tg_jointq_2opt",    0, 2.0, 0.0),
        ("unrot_tg_jointq_2opt_t25",      "tg_jointq_2opt",    0, 2.5, 0.0),
        ("unrot_tg_jointq_miqp_t25",      "tg_jointq_miqp",    0, 2.5, 0.0),
        ("unrot_asym025_tg_jq2o_t20",     "tg_jointq_2opt",    0, 2.0, 0.25),
    ]

    for model_id in models:
        mshort = model_id.split("/")[-1]
        print(f"\n{'='*90}\nPHASE 2A Directional t-Gate Sweep: {model_id} (C4-128, M=8 folds, g=128)\n{'='*90}", flush=True)
        tok = load_tokenizer(model_id)
        wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
        c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)

        m_fp = load_model_cpu(model_id)
        teacher_lp = collect_teacher_logprobs(m_fp, c4["val"], n_seqs=16)
        del m_fp
        gc.collect()
        torch.cuda.empty_cache()

        for tag, method, had_blk, tau, ta in configs:
            key = f"{mshort}__{tag}"
            if key in data["runs"]:
                r = data["runs"][key]
                print(
                    f"  [SKIP cached] {key:<40} WT2={r['wt2_ppl']:.3f} C4={r['c4_ppl']:.3f} "
                    f"KL={r['kl_teacher']:.4f} valNLL={r['val_nll']:.4f}",
                    flush=True,
                )
                continue

            t0 = time.perf_counter()
            model = load_model_cpu(model_id)
            bit_budget = compute_model_bit_budget(model, code_bits=2, group_size=128, n_meta_fp16=2, store_perm_int16=True)
            q_info = quantize_model_phase2(
                model=model,
                calib_ids=c4["calib"],
                val_ids=c4["val"],
                method=method,
                bits=2,
                group_size=128,
                damping_rel=0.01,
                hadamard_block=had_blk,
                tau=tau,
                teacher_alpha=ta,
                n_folds=8,
                top_rows=240,
                sub_block_size=12,
                tlim=0.03,
                verbose=True,
            )

            kl_val, val_nll = eval_kl_vs_teacher(model, c4["val"], teacher_lp)
            wt2_ppl, wt2_nll, wt2_chunks = eval_ppl_direct(model, wt2["test"])
            c4_ppl, c4_nll, c4_chunks = eval_ppl_direct(model, c4["test"])

            del model
            gc.collect()
            torch.cuda.empty_cache()

            rec = {
                "model_id": model_id,
                "tag": tag,
                "method": method,
                "hadamard_block": had_blk,
                "tau": tau,
                "teacher_alpha": ta,
                "total_time_s": float(time.perf_counter() - t0),
                "bit_budget": bit_budget,
                "kl_teacher": kl_val,
                "val_nll": val_nll,
                "wt2_ppl": wt2_ppl,
                "wt2_nll": wt2_nll,
                "c4_ppl": c4_ppl,
                "c4_nll": c4_nll,
                "wt2_nlls": wt2_chunks.tolist(),
                "c4_nlls": c4_chunks.tolist(),
                "quant_info": q_info,
            }
            data["runs"][key] = rec
            atomic_save_json(out_path, data)
            print(
                f"  ==> DONE [{key:<40}] WT2={wt2_ppl:.3f} | C4={c4_ppl:.3f} | "
                f"KL={kl_val:.4f} | valNLL={val_nll:.4f} | t={rec['total_time_s']:.1f}s",
                flush=True,
            )

        del teacher_lp
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-3B", "unsloth/Llama-3.2-3B"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_phase2a(args.models, seed=args.seed)


if __name__ == "__main__":
    main()
