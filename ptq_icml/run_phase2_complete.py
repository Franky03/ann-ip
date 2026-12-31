#!/usr/bin/env python3
"""
Persistent, resumable Phase 2 Complete Master Runner (ICML 2027 — Audited by GPT-6.3 Astra).

Executes ALL 3 stages automatically and saves atomic JSON checkpoints after EVERY evaluation:
  Stage 2A-Fast (Block B):
    Metric & Exponent Sweep + ER_post (frozen codes, SHA-256 verified) vs ER_seq across
    all 4 environments (Qwen2.5-3B & Llama-3.2-3B x {Had128, Unrotated}).
    Metrics: h_cal (undamped H_c), euclidean (I), h_damped (H_p), diag_hcal, scalar.
    Exponents: p in {0.0, 0.25, 0.5, 0.75, 1.0, 1.25}.
  Stage 2A-Factorial (Blocks A + D):
    Full solver factorial (GPTQ, GlobalScaleQP, JARQ, JointQ-Scale, JointQ-Affine, CD,
    2-opt, t-Gated JointQ, t-Gated 2-opt, Mean-Matched 2-opt, Random-Matched 2-opt,
    Analytic-SNR 2-opt, Sign-Consensus 2-opt, t-Gated JointQ+2-opt, t-Gated MIQP)
    x {No-ER, ER_post (frozen codes)} + ER_seq on key methods, across all 4 environments.
  Stage 2B (Frozen Zero-Tuning Transfer on Qwen2.5-7B):
    Selects frozen (er_metric*, er_exponent*, er_placement*, tau*, solver*) STRICTLY on
    held-out `val_nll` (tie-break `kl_teacher`) of the two 3B models, writes SHA-256 hashed
    `phase2b_frozen_manifest.json` BEFORE running Qwen2.5-7B (Unrotated & Hadamard-128).
"""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from ptq_icml.phase2_engine import (
    apply_posthoc_er_to_frozen_model,
    run_quant_config,
)

RESULTS_DIR = Path("/home/kaiky/ann-ip/ptq_icml/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def atomic_save_json(path: Path, data: Dict):
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def load_or_init(path: Path, header: Dict) -> Dict:
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    d = {"meta": header, "runs": {}}
    atomic_save_json(path, d)
    return d


def eval_loaded_model(model, val_ids, wt2_test, c4_test, teacher_lp) -> Dict:
    kl_val, val_nll = eval_kl_vs_teacher(model, val_ids, teacher_lp)
    wt2_ppl, wt2_nll, wt2_chunks = eval_ppl_direct(model, wt2_test)
    c4_ppl, c4_nll, c4_chunks = eval_ppl_direct(model, c4_test)
    return {
        "kl_teacher": kl_val,
        "val_nll": val_nll,
        "wt2_ppl": wt2_ppl,
        "wt2_nll": wt2_nll,
        "c4_ppl": c4_ppl,
        "c4_nll": c4_nll,
        "wt2_nlls": wt2_chunks.tolist(),
        "c4_nlls": c4_chunks.tolist(),
    }


def _prepare_model_data(model_id: str, seed: int):
    tok = load_tokenizer(model_id)
    wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
    c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)
    m_fp = load_model_cpu(model_id)
    teacher_lp = collect_teacher_logprobs(m_fp, c4["val"], n_seqs=16)
    bit_budget = compute_model_bit_budget(m_fp, code_bits=2, group_size=128, n_meta_fp16=2, store_perm_int16=True)
    del m_fp
    gc.collect()
    torch.cuda.empty_cache()
    return wt2, c4, teacher_lp, bit_budget


# ======================== STAGE 2A-FAST: BLOCK B (METRIC & EXPONENT SWEEP) ========================

def run_stage_2a_block_b(models_3b: List[str], seed: int = 42):
    out_path = RESULTS_DIR / "phase2a_blockB_er_sweep.json"
    data = load_or_init(out_path, {"stage": "2A_BlockB_ER_Sweep", "seed": seed, "repro": get_repro_metadata()})

    posthoc_grid = [
        ("none_p000",     "none",      0.00),
        ("hcal_p025",     "h_cal",     0.25),
        ("hcal_p050",     "h_cal",     0.50),
        ("hcal_p075",     "h_cal",     0.75),
        ("hcal_p100",     "h_cal",     1.00),
        ("hcal_p125",     "h_cal",     1.25),
        ("euclid_p050",   "euclidean", 0.50),
        ("euclid_p100",   "euclidean", 1.00),
        ("hdamped_p100",  "h_damped",  1.00),
        ("diag_p100",     "diag_hcal", 1.00),
        ("scalar_p100",   "scalar",    1.00),
    ]

    for model_id in models_3b:
        mshort = model_id.split("/")[-1]
        print(f"\n{'='*95}\nSTAGE 2A-BLOCK B (Metric & Exponent ER Sweep): {model_id}\n{'='*95}", flush=True)
        wt2, c4, teacher_lp, bit_budget = _prepare_model_data(model_id, seed)

        for had_blk in (128, 0):
            htag = f"had{had_blk}" if had_blk > 0 else "unrot"
            for solver in ("gptq", "global_scale_qp"):
                # Check if all posthoc grid keys already exist
                needed = [f"{mshort}__{htag}__{solver}__post_{ptag}" for ptag, _, _ in posthoc_grid]
                if not all(k in data["runs"] for k in needed):
                    model = load_model_cpu(model_id)
                    frozen_state: List[Dict] = []
                    q_info = run_quant_config(
                        model, c4["calib"], c4["val"], solver=solver, bits=2, group_size=128,
                        damping_rel=0.01, hadamard_block=had_blk, er_metric="none", er_exponent=0.0,
                        er_placement="post", save_frozen_state=frozen_state, verbose=True,
                    )
                    base_hash = q_info["codes_sha256"]

                    for ptag, met, p_exp in posthoc_grid:
                        key = f"{mshort}__{htag}__{solver}__post_{ptag}"
                        if key in data["runs"]:
                            continue
                        t0 = time.perf_counter()
                        post_hash, post_er = apply_posthoc_er_to_frozen_model(
                            model, frozen_state, group_size=128, metric=met, exponent_p=p_exp, clamp_range=(0.5, 1.5)
                        )
                        assert post_hash == base_hash, f"Hash mismatch on {key}!"
                        ev = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
                        rec = {
                            "model_id": model_id, "htag": htag, "solver": solver, "placement": "post",
                            "er_metric": met, "er_exponent": p_exp, "codes_sha256": post_hash,
                            "bit_budget": bit_budget, "er_stats": post_er,
                            "eval_time_s": float(time.perf_counter() - t0),
                            **ev,
                        }
                        data["runs"][key] = rec
                        atomic_save_json(out_path, data)
                        print(
                            f"  [2A-B {key:<44}] WT2={ev['wt2_ppl']:.3f} C4={ev['c4_ppl']:.3f} "
                            f"KL={ev['kl_teacher']:.4f} valNLL={ev['val_nll']:.4f} "
                            f"(p50_g={post_er['median_gamma_p50']:.3f}, cl={100*post_er['mean_frac_clamped']:.1f}%)",
                            flush=True,
                        )
                    del model, frozen_state
                    gc.collect()
                    torch.cuda.empty_cache()

                # Also test SEQUENTIAL ER (ER_seq, h_cal p=1.0 and p=0.75) vs FROZEN ER_post!
                for seq_p, stag in [(1.00, "seq_hcal_p100"), (0.75, "seq_hcal_p075")]:
                    skey = f"{mshort}__{htag}__{solver}__{stag}"
                    if skey in data["runs"]:
                        r = data["runs"][skey]
                        print(f"  [SKIP] {skey}: WT2={r['wt2_ppl']:.3f} C4={r['c4_ppl']:.3f} KL={r['kl_teacher']:.4f}", flush=True)
                        continue
                    t0 = time.perf_counter()
                    model = load_model_cpu(model_id)
                    q_info = run_quant_config(
                        model, c4["calib"], c4["val"], solver=solver, bits=2, group_size=128,
                        damping_rel=0.01, hadamard_block=had_blk, er_metric="h_cal", er_exponent=seq_p,
                        er_placement="seq", verbose=True,
                    )
                    ev = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
                    rec = {
                        "model_id": model_id, "htag": htag, "solver": solver, "placement": "seq",
                        "er_metric": "h_cal", "er_exponent": seq_p, "codes_sha256": q_info["codes_sha256"],
                        "bit_budget": bit_budget, "quant_info": q_info,
                        "total_time_s": float(time.perf_counter() - t0),
                        **ev,
                    }
                    data["runs"][skey] = rec
                    atomic_save_json(out_path, data)
                    print(
                        f"  [2A-B {skey:<44}] WT2={ev['wt2_ppl']:.3f} C4={ev['c4_ppl']:.3f} "
                        f"KL={ev['kl_teacher']:.4f} valNLL={ev['val_nll']:.4f}",
                        flush=True,
                    )
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()

        del teacher_lp
        gc.collect()

    return data


def _select_best_er_from_block_b(block_b_data: Dict) -> Tuple[str, float, str]:
    """Select (er_metric, er_exponent, placement) STRICTLY on mean val_nll (tie-break kl_teacher) across 3B!"""
    runs = block_b_data["runs"]
    # Evaluate candidate (metric, p) across all 4 environments on global_scale_qp + gptq
    cand_scores: Dict[Tuple[str, float, str], List[Tuple[float, float]]] = {}
    for k, r in runs.items():
        if r["er_metric"] == "none":
            continue
        cid = (r["er_metric"], float(r["er_exponent"]), r["placement"])
        cand_scores.setdefault(cid, []).append((r["val_nll"], r["kl_teacher"]))

    # Filter candidates evaluated across all 8 (model x rot x {gptq, gscale}) cells
    full_cands = [(cid, vals) for cid, vals in cand_scores.items() if len(vals) >= 8]
    if not full_cands:
        full_cands = list(cand_scores.items())
    full_cands.sort(key=lambda item: (float(np.mean([v[0] for v in item[1]])), float(np.mean([v[1] for v in item[1]]))))
    best_cid, best_vals = full_cands[0]
    print(
        f"\n>>> STRICT VAL-ONLY ER SELECTION from Block B: {best_cid} "
        f"(mean val_nll={np.mean([v[0] for v in best_vals]):.4f}, mean KL={np.mean([v[1] for v in best_vals]):.4f})",
        flush=True,
    )
    return best_cid


# ======================== STAGE 2A-FACTORIAL: BLOCKS A + D (SOLVERS x ER + GATE CONTROLS) ========================

def run_stage_2a_factorial(models_3b: List[str], er_metric: str, er_exp: float, seed: int = 42):
    out_path = RESULTS_DIR / "phase2a_factorial.json"
    data = load_or_init(
        out_path,
        {
            "stage": "2A_Blocks_AD_Factorial_And_GateControls",
            "selected_er_metric": er_metric,
            "selected_er_exponent": er_exp,
            "seed": seed,
            "repro": get_repro_metadata(),
        },
    )

    # Every entry is quantized ONCE, evaluated at No-ER AND at ER_post (frozen codes, +1.5s!)
    # (tag, solver, gate_mode, tau)
    factorial_specs = [
        ("gptq",                 "gptq",           "ungated",        0.0),
        ("global_scale_qp",      "global_scale_qp","ungated",        0.0),
        ("jarq",                 "jarq",           "ungated",        0.0),
        ("jointq_scale",         "jointq_scale",   "ungated",        0.0),
        ("jointq_affine",        "jointq_affine",  "ungated",        0.0),
        ("cd",                   "cd",             "ungated",        0.0),
        ("two_opt_ungated",      "two_opt",        "ungated",        0.0),
        # Astra Block D Gate Controls on GPU 2-opt (matched coverage!):
        ("two_opt_tgate_t15",    "gated_two_opt",  "t_gate",         1.5),
        ("two_opt_tgate_t20",    "gated_two_opt",  "t_gate",         2.0),
        ("two_opt_tgate_t25",    "gated_two_opt",  "t_gate",         2.5),
        ("two_opt_analytic_snr", "gated_two_opt",  "analytic_snr",   2.0),
        ("two_opt_sign_cons",    "gated_two_opt",  "sign_consensus", 2.0),
        ("two_opt_mean_matched", "gated_two_opt",  "mean_matched",   2.0),
        ("two_opt_rand_matched", "gated_two_opt",  "random_matched", 2.0),
        # Directional t-Gated JointQ-Affine & Full GPU Pipeline (t-Gated JointQ + t-Gated 2-opt):
        ("tg_jointq_t15",        "tg_jointq",      "t_gate",         1.5),
        ("tg_jointq_t20",        "tg_jointq",      "t_gate",         2.0),
        ("tg_jointq_t25",        "tg_jointq",      "t_gate",         2.5),
        ("tg_jointq_2opt_t15",   "tg_jointq_2opt", "t_gate",         1.5),
        ("tg_jointq_2opt_t20",   "tg_jointq_2opt", "t_gate",         2.0),
        ("tg_jointq_2opt_t25",   "tg_jointq_2opt", "t_gate",         2.5),
        # Gurobi MIQP Oracle (Ungated vs t-Gated):
        ("miqp_ungated",         "miqp",           "ungated",        0.0),
        ("miqp_tgate_t20",       "gated_miqp",     "t_gate",         2.0),
    ]

    for model_id in models_3b:
        mshort = model_id.split("/")[-1]
        print(f"\n{'='*95}\nSTAGE 2A-FACTORIAL (Blocks A+D): {model_id} (ER={er_metric} p={er_exp})\n{'='*95}", flush=True)
        wt2, c4, teacher_lp, bit_budget = _prepare_model_data(model_id, seed)

        for had_blk in (128, 0):
            htag = f"had{had_blk}" if had_blk > 0 else "unrot"
            for tag, solver, gmode, tau in factorial_specs:
                k_no = f"{mshort}__{htag}__{tag}__noER"
                k_er = f"{mshort}__{htag}__{tag}__ERpost"
                if k_no in data["runs"] and k_er in data["runs"]:
                    r0, r1 = data["runs"][k_no], data["runs"][k_er]
                    print(
                        f"  [SKIP] {mshort}__{htag}__{tag:<22} | noER: {r0['wt2_ppl']:.2f}/{r0['c4_ppl']:.2f}/KL={r0['kl_teacher']:.3f} "
                        f"| ER: {r1['wt2_ppl']:.2f}/{r1['c4_ppl']:.2f}/KL={r1['kl_teacher']:.3f}",
                        flush=True,
                    )
                    continue

                t0 = time.perf_counter()
                model = load_model_cpu(model_id)
                frozen_state: List[Dict] = []
                q_info = run_quant_config(
                    model, c4["calib"], c4["val"], solver=solver, bits=2, group_size=128,
                    damping_rel=0.01, hadamard_block=had_blk, er_metric="none", er_exponent=0.0,
                    er_placement="post", gate_mode=gmode, tau=tau,
                    save_frozen_state=frozen_state, verbose=True,
                )
                base_hash = q_info["codes_sha256"]
                ev_no = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
                data["runs"][k_no] = {
                    "model_id": model_id, "htag": htag, "tag": tag, "solver": solver,
                    "gate_mode": gmode, "tau": tau, "er_applied": False, "codes_sha256": base_hash,
                    "bit_budget": bit_budget, "quant_info": q_info,
                    "total_time_s": float(time.perf_counter() - t0),
                    **ev_no,
                }
                atomic_save_json(out_path, data)

                # Apply FROZEN Post-Hoc ER (+1.5s, exact same codes!)
                t_er0 = time.perf_counter()
                post_hash, er_st = apply_posthoc_er_to_frozen_model(
                    model, frozen_state, group_size=128, metric=er_metric, exponent_p=er_exp, clamp_range=(0.5, 1.5)
                )
                assert post_hash == base_hash, f"Hash changed during ER_post on {k_er}!"
                ev_er = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
                data["runs"][k_er] = {
                    "model_id": model_id, "htag": htag, "tag": tag, "solver": solver,
                    "gate_mode": gmode, "tau": tau, "er_applied": True, "er_metric": er_metric,
                    "er_exponent": er_exp, "codes_sha256": post_hash, "er_stats": er_st,
                    "bit_budget": bit_budget, "er_eval_time_s": float(time.perf_counter() - t_er0),
                    **ev_er,
                }
                atomic_save_json(out_path, data)

                print(
                    f"  [2A-F {mshort}__{htag}__{tag:<21}] "
                    f"noER: W={ev_no['wt2_ppl']:.3f} C={ev_no['c4_ppl']:.3f} KL={ev_no['kl_teacher']:.4f} vN={ev_no['val_nll']:.4f} | "
                    f"ERpost: W={ev_er['wt2_ppl']:.3f} C={ev_er['c4_ppl']:.3f} KL={ev_er['kl_teacher']:.4f} vN={ev_er['val_nll']:.4f}",
                    flush=True,
                )
                del model, frozen_state
                gc.collect()
                torch.cuda.empty_cache()

            # Also test ER_seq on the top 2 gated GPU candidates (tg_jointq_t20, tg_jointq_2opt_t20)
            for stag, s_sol, s_tau in [("tg_jointq_t20", "tg_jointq", 2.0), ("tg_jointq_2opt_t20", "tg_jointq_2opt", 2.0)]:
                k_seq = f"{mshort}__{htag}__{stag}__ERseq"
                if k_seq in data["runs"]:
                    continue
                t0 = time.perf_counter()
                model = load_model_cpu(model_id)
                q_info = run_quant_config(
                    model, c4["calib"], c4["val"], solver=s_sol, bits=2, group_size=128,
                    damping_rel=0.01, hadamard_block=had_blk, er_metric=er_metric, er_exponent=er_exp,
                    er_placement="seq", gate_mode="t_gate", tau=s_tau, verbose=True,
                )
                ev_seq = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
                data["runs"][k_seq] = {
                    "model_id": model_id, "htag": htag, "tag": stag, "solver": s_sol,
                    "gate_mode": "t_gate", "tau": s_tau, "er_applied": True, "er_placement": "seq",
                    "er_metric": er_metric, "er_exponent": er_exp, "codes_sha256": q_info["codes_sha256"],
                    "bit_budget": bit_budget, "quant_info": q_info,
                    "total_time_s": float(time.perf_counter() - t0),
                    **ev_seq,
                }
                atomic_save_json(out_path, data)
                print(
                    f"  [2A-F {k_seq:<46}] W={ev_seq['wt2_ppl']:.3f} C={ev_seq['c4_ppl']:.3f} "
                    f"KL={ev_seq['kl_teacher']:.4f} vN={ev_seq['val_nll']:.4f}",
                    flush=True,
                )
                del model
                gc.collect()
                torch.cuda.empty_cache()

        del teacher_lp
        gc.collect()

    return data


# ======================== STAGE 2B: FROZEN ZERO-TUNING TRANSFER ON QWEN2.5-7B ========================

def freeze_manifest_from_phase2a(block_b_data: Dict, fact_data: Dict) -> Dict:
    """
    Freeze ALL hyperparameters strictly from 3B `val_nll` (tie-break `kl_teacher`), NEVER touching test!
    Writes `phase2b_frozen_manifest.json` with SHA-256 fingerprint BEFORE Qwen2.5-7B runs.
    """
    manifest_path = RESULTS_DIR / "phase2b_frozen_manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            return json.load(f)

    er_metric, er_exp, er_place_b = _select_best_er_from_block_b(block_b_data)

    # Select best gated solver + tau strictly on mean val_nll across all 4 3B environments (with ERpost!)
    runs = fact_data["runs"]
    gated_tags = [
        "tg_jointq_t15", "tg_jointq_t20", "tg_jointq_t25",
        "tg_jointq_2opt_t15", "tg_jointq_2opt_t20", "tg_jointq_2opt_t25",
        "two_opt_tgate_t15", "two_opt_tgate_t20", "two_opt_tgate_t25",
        "two_opt_analytic_snr", "miqp_tgate_t20",
    ]
    scores = []
    for tag in gated_tags:
        vals = []
        meta_ref = None
        for m in ("Qwen2.5-3B", "Llama-3.2-3B"):
            for htag in ("had128", "unrot"):
                k = f"{m}__{htag}__{tag}__ERpost"
                if k in runs:
                    vals.append((runs[k]["val_nll"], runs[k]["kl_teacher"]))
                    meta_ref = runs[k]
        if len(vals) == 4 and meta_ref is not None:
            scores.append((float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])), tag, meta_ref))

    scores.sort(key=lambda x: (x[0], x[1]))
    best_vn, best_kl, best_tag, best_ref = scores[0]

    # Also check whether ER_seq beat ER_post on val_nll for the gated methods
    seq_vals, post_vals = [], []
    for m in ("Qwen2.5-3B", "Llama-3.2-3B"):
        for htag in ("had128", "unrot"):
            ks = f"{m}__{htag}__tg_jointq_2opt_t20__ERseq"
            kp = f"{m}__{htag}__tg_jointq_2opt_t20__ERpost"
            if ks in runs and kp in runs:
                seq_vals.append(runs[ks]["val_nll"])
                post_vals.append(runs[kp]["val_nll"])
    chosen_placement = "seq" if (seq_vals and float(np.mean(seq_vals)) < float(np.mean(post_vals))) else "post"

    # Also find the strongest published baseline on 3B val_nll (among jarq, jointq_scale, jointq_affine, cd)
    base_scores = []
    for btag in ("jarq", "jointq_scale", "jointq_affine", "cd"):
        vals = [runs[f"{m}__{ht}__{btag}__ERpost"]["val_nll"] for m in ("Qwen2.5-3B", "Llama-3.2-3B") for ht in ("had128", "unrot") if f"{m}__{ht}__{btag}__ERpost" in runs]
        if len(vals) == 4:
            base_scores.append((float(np.mean(vals)), btag))
    base_scores.sort()
    best_base_tag = base_scores[0][1] if base_scores else "jointq_affine"

    manifest = {
        "frozen_before_7b_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_rule": "Strictly min mean(val_nll) across 4 3B environments (tie-break mean(kl_teacher)); ZERO test access",
        "quantization": {"bits": 2, "group_size": 128, "damping_rel": 0.01},
        "er": {"metric": er_metric, "exponent_p": er_exp, "clamp": [0.5, 1.5], "placement": chosen_placement, "blockB_placement": er_place_b},
        "chosen_gated_method": {
            "tag": best_tag,
            "solver": best_ref["solver"],
            "gate_mode": best_ref["gate_mode"],
            "tau": best_ref["tau"],
            "n_folds": 8,
            "mean_3b_val_nll": best_vn,
            "mean_3b_kl": best_kl,
        },
        "strongest_baseline_on_3b_val": best_base_tag,
        "all_3b_gated_ranking": [{"tag": t, "mean_val_nll": vn, "mean_kl": kl} for vn, kl, t, _ in scores],
        "repro": get_repro_metadata(),
    }
    raw_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    atomic_save_json(manifest_path, manifest)
    print(f"\n>>> FROZEN PHASE 2B MANIFEST WRITTEN ({manifest['manifest_sha256'][:12]}): {best_tag} + ER({er_metric}, p={er_exp}, {chosen_placement})", flush=True)
    return manifest


def run_stage_2b_qwen7b(manifest: Dict, seed: int = 42):
    model_id = "Qwen/Qwen2.5-7B"
    mshort = "Qwen2.5-7B"
    out_path = RESULTS_DIR / "phase2b_qwen7b_transfer.json"
    data = load_or_init(
        out_path,
        {
            "stage": "2B_ZeroTuning_Transfer_Qwen2.5-7B",
            "model_id": model_id,
            "manifest_sha256": manifest["manifest_sha256"],
            "frozen_manifest": manifest,
            "seed": seed,
            "repro": get_repro_metadata(),
        },
    )

    print(f"\n{'='*95}\nSTAGE 2B ZERO-TUNING TRANSFER: {model_id} (Manifest {manifest['manifest_sha256'][:12]})\n{'='*95}", flush=True)
    wt2, c4, teacher_lp, bit_budget = _prepare_model_data(model_id, seed)

    # Dense reference once
    if f"{mshort}__dense" not in data["runs"]:
        m_fp = load_model_cpu(model_id)
        ev_d = eval_loaded_model(m_fp, c4["val"], wt2["test"], c4["test"], teacher_lp)
        data["runs"][f"{mshort}__dense"] = {"model_id": model_id, "tag": "dense", **ev_d}
        atomic_save_json(out_path, data)
        del m_fp; gc.collect(); torch.cuda.empty_cache()

    er_m = manifest["er"]["metric"]
    er_p = float(manifest["er"]["exponent_p"])
    er_cl = tuple(manifest["er"]["clamp"])
    ch = manifest["chosen_gated_method"]
    ch_sol, ch_gm, ch_tau = ch["solver"], ch["gate_mode"], float(ch["tau"])

    # Ungated counterpart of chosen solver
    ungated_sol = "two_opt" if "2opt" in ch_sol or "two_opt" in ch_sol else ("miqp" if "miqp" in ch_sol else "jointq_affine")

    confirm_specs = [
        ("gptq",             "gptq",            "ungated", 0.0),
        ("global_scale_qp",  "global_scale_qp", "ungated", 0.0),
        ("jarq",             "jarq",            "ungated", 0.0),
        ("jointq_affine",    "jointq_affine",   "ungated", 0.0),
        ("ungated_chosen",   ungated_sol,       "ungated", 0.0),
        ("gated_chosen",     ch_sol,            ch_gm,     ch_tau),
    ]

    for had_blk in (128, 0):
        htag = f"had{had_blk}" if had_blk > 0 else "unrot"
        for tag, solver, gmode, tau in confirm_specs:
            k_no = f"{mshort}__{htag}__{tag}__noER"
            k_er = f"{mshort}__{htag}__{tag}__ERpost"
            k_eu = f"{mshort}__{htag}__{tag}__EReuclid"
            need_eu = (tag in ("gptq", "gated_chosen"))
            if k_no in data["runs"] and k_er in data["runs"] and (not need_eu or k_eu in data["runs"]):
                continue

            t0 = time.perf_counter()
            model = load_model_cpu(model_id)
            frozen_state: List[Dict] = []
            q_info = run_quant_config(
                model, c4["calib"], c4["val"], solver=solver, bits=2, group_size=128,
                damping_rel=0.01, hadamard_block=had_blk, er_metric="none", er_exponent=0.0,
                er_placement="post", gate_mode=gmode, tau=tau,
                save_frozen_state=frozen_state, verbose=True,
            )
            base_hash = q_info["codes_sha256"]
            ev_no = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
            data["runs"][k_no] = {
                "model_id": model_id, "htag": htag, "tag": tag, "solver": solver,
                "gate_mode": gmode, "tau": tau, "er_applied": False, "codes_sha256": base_hash,
                "bit_budget": bit_budget, "quant_info": q_info,
                "total_time_s": float(time.perf_counter() - t0), **ev_no,
            }
            atomic_save_json(out_path, data)

            # Frozen ER_post (Hessian metric from manifest!)
            post_hash, er_st = apply_posthoc_er_to_frozen_model(
                model, frozen_state, group_size=128, metric=er_m, exponent_p=er_p, clamp_range=er_cl
            )
            assert post_hash == base_hash
            ev_er = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
            data["runs"][k_er] = {
                "model_id": model_id, "htag": htag, "tag": tag, "solver": solver,
                "gate_mode": gmode, "tau": tau, "er_applied": True, "er_metric": er_m,
                "er_exponent": er_p, "codes_sha256": post_hash, "er_stats": er_st,
                "bit_budget": bit_budget, **ev_er,
            }
            atomic_save_json(out_path, data)

            # Euclidean ER control on gptq & gated_chosen (Astra mandatory control!)
            if need_eu:
                eu_hash, eu_st = apply_posthoc_er_to_frozen_model(
                    model, frozen_state, group_size=128, metric="euclidean", exponent_p=er_p, clamp_range=er_cl
                )
                assert eu_hash == base_hash
                ev_eu = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
                data["runs"][k_eu] = {
                    "model_id": model_id, "htag": htag, "tag": tag, "solver": solver,
                    "gate_mode": gmode, "tau": tau, "er_applied": True, "er_metric": "euclidean",
                    "er_exponent": er_p, "codes_sha256": eu_hash, "er_stats": eu_st,
                    "bit_budget": bit_budget, **ev_eu,
                }
                atomic_save_json(out_path, data)

            print(
                f"  [2B 7B {htag}__{tag:<16}] noER: W={ev_no['wt2_ppl']:.3f} C={ev_no['c4_ppl']:.3f} KL={ev_no['kl_teacher']:.4f} | "
                f"ER({er_m}): W={ev_er['wt2_ppl']:.3f} C={ev_er['c4_ppl']:.3f} KL={ev_er['kl_teacher']:.4f}",
                flush=True,
            )
            del model, frozen_state
            gc.collect()
            torch.cuda.empty_cache()

        # Also evaluate ER_seq if chosen placement in manifest was "seq"!
        if manifest["er"]["placement"] == "seq":
            k_seq = f"{mshort}__{htag}__gated_chosen__ERseq"
            if k_seq not in data["runs"]:
                t0 = time.perf_counter()
                model = load_model_cpu(model_id)
                q_info = run_quant_config(
                    model, c4["calib"], c4["val"], solver=ch_sol, bits=2, group_size=128,
                    damping_rel=0.01, hadamard_block=had_blk, er_metric=er_m, er_exponent=er_p,
                    er_placement="seq", er_clamp=er_cl, gate_mode=ch_gm, tau=ch_tau, verbose=True,
                )
                ev_s = eval_loaded_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
                data["runs"][k_seq] = {
                    "model_id": model_id, "htag": htag, "tag": "gated_chosen", "solver": ch_sol,
                    "gate_mode": ch_gm, "tau": ch_tau, "er_applied": True, "er_placement": "seq",
                    "er_metric": er_m, "er_exponent": er_p, "codes_sha256": q_info["codes_sha256"],
                    "bit_budget": bit_budget, "quant_info": q_info,
                    "total_time_s": float(time.perf_counter() - t0), **ev_s,
                }
                atomic_save_json(out_path, data)
                print(
                    f"  [2B 7B {k_seq:<38}] W={ev_s['wt2_ppl']:.3f} C={ev_s['c4_ppl']:.3f} KL={ev_s['kl_teacher']:.4f}",
                    flush=True,
                )
                del model; gc.collect(); torch.cuda.empty_cache()

    del teacher_lp
    gc.collect()
    print("\n=== PHASE 2 COMPLETE (2A-BlockB + 2A-Factorial + 2B-Qwen7B) ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    models_3b = ["Qwen/Qwen2.5-3B", "unsloth/Llama-3.2-3B"]

    block_b = run_stage_2a_block_b(models_3b, seed=args.seed)
    er_m, er_p, _ = _select_best_er_from_block_b(block_b)
    fact = run_stage_2a_factorial(models_3b, er_metric=er_m, er_exp=er_p, seed=args.seed)
    manifest = freeze_manifest_from_phase2a(block_b, fact)
    run_stage_2b_qwen7b(manifest, seed=args.seed)


if __name__ == "__main__":
    main()
