#!/usr/bin/env python3
"""
Persistent, resumable Phase 1 Go/No-Go Experimental Runner (ICML 2027 — Direction A).

Phase 1A: Full Go/No-Go Matrix on Qwen2.5-3B and Llama-3.2-3B (g=128, INT2 + INT3 iso-bit + Hadamard)
  Tests: dense, gptq_int3, gptq, global_scale_qp, global_scale_qp2, jarq_official,
         jointq_scale, jointq_affine, cd_converged, cd_fp64_refit, two_opt_analytic,
         cd_joint_miqp, jointq_miqp, plus Hadamard(128) subset!
  Records: E_calib, E_heldout (independent H_val), KL_teacher, val_nll, WT2 (full), C4 (128 chunks),
           exact linear & full-model bit budget, finite MIQP telemetry, and per-move directional t-stats.

Phase 1B: Fractional Factorial Causal Overfitting Diagnostics (Llama-3.2-3B & Qwen2.5-3B)
  Tests: true_sequential vs simultaneous, domain (c4 vs wt2), n_calib in {32, 64, 128, 256},
         damping in {0.001, 0.01, 0.05, 0.15}.

Resumable: atomically saves JSON after EVERY run. Safe across SSH disconnects or restarts.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from ptq_icml.data import (
    compute_model_bit_budget,
    load_c4_splits,
    load_model_cpu,
    load_tokenizer,
    load_wt2_splits,
)
from ptq_icml.metrics import (
    collect_teacher_logprobs,
    eval_kl_vs_teacher,
    eval_ppl_direct,
    get_repro_metadata,
    paired_nll_significance,
)
from ptq_icml.pipeline import quantize_model_ptq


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


def run_single_eval(
    model_id: str,
    calib_ids: torch.Tensor,
    val_ids: torch.Tensor,
    wt2_test: torch.Tensor,
    c4_test: torch.Tensor,
    teacher_lp: List[torch.Tensor],
    method: str,
    bits: int = 2,
    group_size: int = 128,
    damping_rel: float = 0.01,
    true_sequential: bool = True,
    hadamard_block: int = 0,
    top_rows: int = 240,
    sub_block_size: int = 12,
    tlim: float = 0.03,
    collect_fold_diagnostics: bool = False,
) -> Dict:
    t0 = time.perf_counter()
    model = load_model_cpu(model_id)
    bit_budget = (
        compute_model_bit_budget(model, code_bits=bits, group_size=group_size, n_meta_fp16=2, store_perm_int16=True)
        if method != "dense"
        else {"bits_linear_theory": 16.0, "bits_full_model": 16.0}
    )

    if method == "dense":
        q_info = {"method": "dense", "quant_time_s": 0.0}
    else:
        q_info = quantize_model_ptq(
            model=model,
            calib_ids=calib_ids,
            val_ids=val_ids,
            method=method,
            bits=bits,
            group_size=group_size,
            damping_rel=damping_rel,
            true_sequential=true_sequential,
            hadamard_block=hadamard_block,
            top_rows=top_rows,
            sub_block_size=sub_block_size,
            tlim=tlim,
            collect_fold_diagnostics=collect_fold_diagnostics,
            verbose=True,
        )

    kl_val, val_nll = eval_kl_vs_teacher(model, val_ids, teacher_lp)
    wt2_ppl, wt2_nll, wt2_chunks = eval_ppl_direct(model, wt2_test)
    c4_ppl, c4_nll, c4_chunks = eval_ppl_direct(model, c4_test)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    rec = {
        "model_id": model_id,
        "method": method,
        "bits": bits,
        "group_size": group_size,
        "damping_rel": damping_rel,
        "true_sequential": true_sequential,
        "hadamard_block": hadamard_block,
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
    print(
        f"  ==> DONE [{model_id.split('/')[-1]} | {method} b={bits} had={hadamard_block} seq={true_sequential}] "
        f"WT2={wt2_ppl:.3f} (NLL={wt2_nll:.4f}) | C4={c4_ppl:.3f} | KL={kl_val:.4f} | "
        f"t={rec['total_time_s']:.1f}s",
        flush=True,
    )
    return rec


def run_phase1a(models: List[str], seed: int = 42):
    out_path = RESULTS_DIR / "phase1a_gonogo.json"
    data = load_or_init_json(
        out_path,
        {
            "phase": "1A_GoNoGo_Matrix",
            "calib_domain": "c4",
            "n_calib": 128,
            "n_val": 64,
            "calib_seqlen": 512,
            "seed": seed,
            "repro": get_repro_metadata(),
        },
    )

    # Full Go/No-Go Matrix per model
    # (tag, method, bits, hadamard_block, collect_fold_diag)
    configs = [
        ("dense", "dense", 16, 0, False),
        ("gptq_int3", "gptq", 3, 0, False),
        ("gptq", "gptq", 2, 0, False),
        ("global_scale_qp", "global_scale_qp", 2, 0, False),
        ("global_scale_qp2", "global_scale_qp2", 2, 0, False),
        ("jarq_official", "jarq_official", 2, 0, False),
        ("jointq_scale", "jointq_scale", 2, 0, False),
        ("jointq_affine", "jointq_affine", 2, 0, False),
        ("cd_converged", "cd_converged", 2, 0, False),
        ("cd_fp64_refit", "cd_fp64_refit", 2, 0, False),
        ("two_opt_analytic", "two_opt_analytic", 2, 0, False),
        ("cd_joint_miqp", "cd_joint_miqp", 2, 0, True),
        ("jointq_miqp", "jointq_miqp", 2, 0, True),
        # Hadamard incoherence check (QuaRot-style)
        ("had128_gptq", "gptq", 2, 128, False),
        ("had128_jointq_affine", "jointq_affine", 2, 128, False),
        ("had128_two_opt", "two_opt_analytic", 2, 128, False),
        ("had128_jointq_miqp", "jointq_miqp", 2, 128, True),
    ]

    for model_id in models:
        mshort = model_id.split("/")[-1]
        print(f"\n{'='*90}\nPHASE 1A Go/No-Go Matrix: {model_id} (C4 calib=128x512, val=64x512, g=128)\n{'='*90}", flush=True)
        tok = load_tokenizer(model_id)
        wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
        c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)

        # Collect teacher logprobs once on independent C4 val split
        print("  Collecting teacher logprobs on held-out C4 validation...", flush=True)
        m_fp = load_model_cpu(model_id)
        teacher_lp = collect_teacher_logprobs(m_fp, c4["val"], n_seqs=16)
        del m_fp
        gc.collect()
        torch.cuda.empty_cache()

        for tag, method, bits, had_blk, fold_diag in configs:
            key = f"{mshort}__{tag}"
            if key in data["runs"]:
                r = data["runs"][key]
                print(f"  [SKIP cached] {key}: WT2={r['wt2_ppl']:.3f} C4={r['c4_ppl']:.3f} KL={r['kl_teacher']:.4f}", flush=True)
                continue
            rec = run_single_eval(
                model_id=model_id,
                calib_ids=c4["calib"],
                val_ids=c4["val"],
                wt2_test=wt2["test"],
                c4_test=c4["test"],
                teacher_lp=teacher_lp,
                method=method,
                bits=bits,
                group_size=128,
                damping_rel=0.01,
                true_sequential=True,
                hadamard_block=had_blk,
                top_rows=240,
                sub_block_size=12,
                tlim=0.03,
                collect_fold_diagnostics=fold_diag,
            )
            data["runs"][key] = rec
            atomic_save_json(out_path, data)

        # Compute paired MBB comparisons vs jointq_affine & cd_converged for this model
        data.setdefault("comparisons", {})[mshort] = {}
        ref_keys = ["cd_converged", "jointq_affine", "jarq_official"]
        cand_keys = ["cd_fp64_refit", "jointq_affine", "two_opt_analytic", "cd_joint_miqp", "jointq_miqp"]
        for ck in cand_keys:
            for rk in ref_keys:
                if ck == rk:
                    continue
                k_a, k_b = f"{mshort}__{ck}", f"{mshort}__{rk}"
                if k_a in data["runs"] and k_b in data["runs"]:
                    data["comparisons"][mshort][f"{ck}_vs_{rk}_wt2"] = paired_nll_significance(
                        ck, data["runs"][k_a]["wt2_nlls"], rk, data["runs"][k_b]["wt2_nlls"]
                    )
                    data["comparisons"][mshort][f"{ck}_vs_{rk}_c4"] = paired_nll_significance(
                        ck, data["runs"][k_a]["c4_nlls"], rk, data["runs"][k_b]["c4_nlls"]
                    )
        atomic_save_json(out_path, data)
        del teacher_lp
        gc.collect()


def run_phase1b(models: List[str], seed: int = 42):
    """
    Phase 1B Fractional Factorial Causal Overfitting Diagnostics:
      Isolates why deeper local discrete optimization helps or hurts held-out NLL/KL:
        1. True sequential vs simultaneous intrablock hooks
        2. Calibration domain: WT2-train vs C4-train
        3. Calibration size: n_calib in {32, 64, 128, 256}
        4. Damping: damping_rel in {0.001, 0.01, 0.05, 0.15}
    """
    out_path = RESULTS_DIR / "phase1b_diagnostics.json"
    data = load_or_init_json(
        out_path,
        {
            "phase": "1B_Causal_Overfitting_Diagnostics",
            "seed": seed,
            "repro": get_repro_metadata(),
        },
    )

    # Fractional factorial design (each setting compares jointq_affine vs two_opt_analytic vs jointq_miqp!)
    # (diag_tag, domain, n_calib, damping, true_seq)
    design = [
        ("sim_c4_n128_d001", "c4", 128, 0.01, False),    # Simultaneous intrablock ablation!
        ("seq_wt2_n64_d001", "wt2", 64, 0.01, True),     # Old v2-like WT2-64 calibration!
        ("seq_wt2_n128_d001", "wt2", 128, 0.01, True),   # WT2-128 calibration
        ("seq_c4_n32_d001", "c4", 32, 0.01, True),       # Small calib (high Hessian variance)
        ("seq_c4_n64_d001", "c4", 64, 0.01, True),       # Medium calib
        ("seq_c4_n256_d001", "c4", 256, 0.01, True),     # Large calib (low Hessian variance)
        ("seq_c4_n128_d0001", "c4", 128, 0.001, True),   # Weak damping
        ("seq_c4_n128_d005", "c4", 128, 0.05, True),     # Strong damping
        ("seq_c4_n128_d015", "c4", 128, 0.15, True),     # Very strong damping
    ]
    diag_methods = ["jointq_affine", "two_opt_analytic", "jointq_miqp"]

    for model_id in models:
        mshort = model_id.split("/")[-1]
        print(f"\n{'='*90}\nPHASE 1B Causal Diagnostics: {model_id}\n{'='*90}", flush=True)
        tok = load_tokenizer(model_id)
        wt2_256 = load_wt2_splits(tok, n_calib=256, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
        c4_256 = load_c4_splits(tok, n_calib=256, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)

        m_fp = load_model_cpu(model_id)
        teacher_lp = collect_teacher_logprobs(m_fp, c4_256["val"], n_seqs=16)
        del m_fp
        gc.collect()
        torch.cuda.empty_cache()

        for dtag, domain, n_cal, damp, tseq in design:
            calib_ids = c4_256["calib"][:n_cal] if domain == "c4" else wt2_256["calib"][:n_cal]
            val_ids = c4_256["val"]
            for method in diag_methods:
                key = f"{mshort}__{dtag}__{method}"
                if key in data["runs"]:
                    r = data["runs"][key]
                    print(f"  [SKIP cached] {key}: WT2={r['wt2_ppl']:.3f} C4={r['c4_ppl']:.3f} KL={r['kl_teacher']:.4f}", flush=True)
                    continue
                rec = run_single_eval(
                    model_id=model_id,
                    calib_ids=calib_ids,
                    val_ids=val_ids,
                    wt2_test=wt2_256["test"],
                    c4_test=c4_256["test"],
                    teacher_lp=teacher_lp,
                    method=method,
                    bits=2,
                    group_size=128,
                    damping_rel=damp,
                    true_sequential=tseq,
                    hadamard_block=0,
                    top_rows=240,
                    sub_block_size=12,
                    tlim=0.03,
                    collect_fold_diagnostics=(method == "jointq_miqp"),
                )
                data["runs"][key] = rec
                atomic_save_json(out_path, data)

        del teacher_lp
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["1a", "1b", "both"], default="both")
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-3B", "unsloth/Llama-3.2-3B"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.phase in ("1a", "both"):
        run_phase1a(args.models, seed=args.seed)
    if args.phase in ("1b", "both"):
        # Run Phase 1B prioritizing Llama-3.2-3B first (primary failure case!), then Qwen2.5-3B
        b_models = sorted(args.models, key=lambda m: 0 if "Llama" in m else 1)
        run_phase1b(b_models, seed=args.seed)


if __name__ == "__main__":
    main()
