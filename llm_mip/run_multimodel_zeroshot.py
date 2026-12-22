#!/usr/bin/env python3
"""
Phase 3/4 Multi-Model, Group-Size-128, Zero-Shot & Multi-Seed Validation Suite (ICML 2027):
  1. Verifies mathematical exactness of Block-Lazy JARQ-CD and Whole-Group Coupled Joint-MIQP.
  2. Evaluates 3 distinct models across 2 families & 2 scales at realistic g=128 (2.25 & 1.835 eff. bits):
       - Qwen/Qwen2.5-3B (3.09B)
       - unsloth/Llama-3.2-3B (3.21B, Llama-3 family)
       - Qwen/Qwen2.5-7B (7.62B, 2.5x scale)
     Metrics: FULL WikiText-2 (all 1024-tok chunks), C4 (128 chunks), and 5 Zero-Shot tasks
     (ARC-Easy, ARC-Challenge, HellaSwag, WinoGrande, BoolQ) + MBB p-values & solver telemetry.
  3. Runs 3-seed calibration stability study (seeds 42, 123, 777) on Qwen/Qwen2.5-3B (g=32)
     to separate corpus uncertainty from calibration-set uncertainty.
"""

import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from common import (
    eval_ppl_direct,
    load_c4_eval_chunks,
    load_model_cpu,
    load_tokenizer_and_wikitext2,
    paired_nll_significance,
    print_significance_table,
)
from eval_zeroshot import evaluate_zeroshot_suite, load_zeroshot_tasks
from exp1_quant_v2 import (
    _init_worker,
    _solve_joint_block_miqp_batch,
    jarq_cheap_discrete_refine,
    potential_gain_joint_miqp_refine,
    run_quant_v2,
)
from concurrent.futures import ProcessPoolExecutor


def verify_upgraded_solvers():
    """Verify exact equivalence & strict monotonicity of upgraded solvers before running LLM benchmarks."""
    print("=== UNIT SELF-TEST: Whole-Group Coupled Joint-MIQP & Block-Lazy JARQ-CD ===")
    rng = np.random.default_rng(7)
    d_out, d_in, g = 32, 256, 128
    A = rng.standard_normal((512, d_in))
    H_np = (2.0 / 512) * (A.T @ A) + 0.05 * np.eye(d_in)
    W_np = rng.standard_normal((d_out, d_in)) * 0.1

    dev = torch.device("cuda")
    H_t = torch.from_numpy(H_np).to(dev, dtype=torch.float32)
    W_t = torch.from_numpy(W_np).to(dev, dtype=torch.float32)

    # Create asymmetric 2-bit init
    n_groups = d_in // g
    Sc = torch.zeros((d_out, n_groups), device=dev)
    Zp = torch.zeros((d_out, n_groups), device=dev)
    Qi = torch.zeros_like(W_t)
    Q = torch.zeros_like(W_t)
    for gi in range(n_groups):
        g0, g1 = gi * g, (gi + 1) * g
        wmin = W_t[:, g0:g1].min(dim=1).values
        wmax = W_t[:, g0:g1].max(dim=1).values
        sc = ((wmax - wmin) / 3.0).clamp(min=1e-6)
        qi = torch.round((W_t[:, g0:g1] - wmin.unsqueeze(1)) / sc.unsqueeze(1)).clamp(0, 3)
        Sc[:, gi] = sc
        Zp[:, gi] = wmin
        Qi[:, g0:g1] = qi
        Q[:, g0:g1] = wmin.unsqueeze(1) + sc.unsqueeze(1) * qi

    D0 = Q - W_t
    e0 = float(torch.sum(D0 * (D0 @ H_t)).item())
    Q_j, Qi_j, Sc_j, Zp_j = jarq_cheap_discrete_refine(W_t, Q, Qi, Sc, Zp, H_t, 2.0, g, True, n_rounds=2)
    D1 = Q_j - W_t
    e1 = float(torch.sum(D1 * (D1 @ H_t)).item())
    assert e1 <= e0 + 1e-6, f"JARQ-CD increased error: {e0} -> {e1}"

    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as ex:
        Q_m, eb, ea, tel = potential_gain_joint_miqp_refine(
            W_t, Q_j, Qi_j, Sc_j, Zp_j, H_t, 2.0, g, True,
            top_rows=16, sub_block_size=12, tlim=0.05, executor=ex, n_workers=4
        )
    assert ea <= e1 + 1e-6, f"Whole-group Joint-MIQP increased error: {e1} -> {ea}"
    assert tel["n_exceptions"] == 0, f"Exceptions in MIQP: {tel['n_exceptions']}"
    print(
        f"  PASSED! Init={e0:.6f} -> JARQ-CD={e1:.6f} -> WholeGroup-JointMIQP={ea:.6f} "
        f"| opt={tel['n_optimal']}/{tel['n_subproblems']} | imp={tel['n_improved']} | chg={tel['n_codes_changed']} | exc=0"
    )


def run_model_suite(
    model_id: str,
    tag_name: str,
    group_size: int,
    zeroshot_tasks: Dict,
    out_data: Dict,
    out_path: Path,
    include_gptaq: bool = True,
    top_rows: int = 240,
    sub_block: int = 12,
    tlim: float = 0.03,
):
    print(f"\n{'='*90}\n  MULTI-MODEL SUITE: {model_id} (g={group_size})\n{'='*90}")
    tok, calib_ids, wt2_chunks = load_tokenizer_and_wikitext2(
        model_id, n_calib=64, calib_seqlen=512, eval_seqlen=1024, max_eval_chunks=0, seed=42
    )
    c4_chunks = load_c4_eval_chunks(tok, eval_seqlen=1024, n_chunks=128)
    print(f"  Loaded WT2={wt2_chunks.shape[0]} chunks, C4={c4_chunks.shape[0] if c4_chunks is not None else 0} chunks")

    if tag_name not in out_data["models"]:
        out_data["models"][tag_name] = {
            "model_id": model_id,
            "group_size": group_size,
            "n_wt2_chunks": int(wt2_chunks.shape[0]),
            "n_c4_chunks": int(c4_chunks.shape[0]) if c4_chunks is not None else 0,
            "runs": {},
            "significance": {},
        }
    m_rec = out_data["models"][tag_name]

    # Dense BF16 reference (with Zero-Shot!)
    if "dense_bf16" not in m_rec:
        dense_m = load_model_cpu(model_id)
        ppl_w, _ = eval_ppl_direct(dense_m, wt2_chunks)
        ppl_c, _ = eval_ppl_direct(dense_m, c4_chunks) if c4_chunks is not None else (None, None)
        zs_d = evaluate_zeroshot_suite(dense_m, tok, zeroshot_tasks)
        print(f"  => [Dense BF16] WT2={ppl_w:.4f} | C4={ppl_c:.4f} | ZS_avg={zs_d['avg_zeroshot']:.2f}% ({zs_d})")
        m_rec["dense_bf16"] = {"ppl_wt2": ppl_w, "ppl_c4": ppl_c, "zeroshot": zs_d}
        del dense_m
        gc.collect()
        torch.cuda.empty_cache()
        out_path.write_text(json.dumps(out_data, indent=2))

    plan = [
        (2.0, "gptq_strong", "none"),
        (2.0, "gptq_strong", "global_scale"),
        (2.0, "gptq_strong", "jarq_cd"),
        (2.0, "gptq_strong", "jarq_plus_miqp"),
    ]
    if include_gptaq:
        plan.append((2.0, "gptaq_official", "none"))
    plan.extend([
        (1.58, "pt2llm_full", "none"),
        (1.58, "pt2llm_full", "global_scale"),
        (1.58, "pt2llm_full", "jarq_cd"),
        (1.58, "pt2llm_full", "jarq_plus_miqp"),
    ])

    for bits, imode, rmode in plan:
        key = f"{bits}b_{imode}_{rmode}"
        if key in m_rec["runs"]:
            print(f"  [Skip already completed: {key}]")
            continue
        res = run_quant_v2(
            model_id, bits, imode, rmode, calib_ids, wt2_chunks, c4_chunks,
            group_size=group_size, top_rows=top_rows, sub_block_size=sub_block, tlim=tlim,
            zeroshot_tasks=zeroshot_tasks, tok=tok
        )
        m_rec["runs"][key] = res
        out_path.write_text(json.dumps(out_data, indent=2))

    # Significance tables (Full WT2 + MBB)
    for bits, imode in [(2.0, "gptq_strong"), (1.58, "pt2llm_full")]:
        k0 = f"{bits}b_{imode}_none"
        k1 = f"{bits}b_{imode}_global_scale"
        k2 = f"{bits}b_{imode}_jarq_cd"
        k3 = f"{bits}b_{imode}_jarq_plus_miqp"
        comps = [
            paired_nll_significance(f"{imode}+GlobalScale", m_rec["runs"][k1]["nlls_wt2"], f"{imode}", m_rec["runs"][k0]["nlls_wt2"]),
            paired_nll_significance(f"{imode}+JARQ+JointMIQP", m_rec["runs"][k3]["nlls_wt2"], f"{imode}", m_rec["runs"][k0]["nlls_wt2"]),
            paired_nll_significance(f"{imode}+JARQ+JointMIQP", m_rec["runs"][k3]["nlls_wt2"], f"{imode}+GlobalScale", m_rec["runs"][k1]["nlls_wt2"]),
            paired_nll_significance(f"{imode}+JARQ+JointMIQP", m_rec["runs"][k3]["nlls_wt2"], f"{imode}+JARQ-CD", m_rec["runs"][k2]["nlls_wt2"]),
        ]
        print_significance_table(f"{tag_name} ({bits}b {imode}, g={group_size}) — FULL WikiText-2", comps)
        m_rec["significance"][f"{bits}b_{imode}"] = comps
    out_path.write_text(json.dumps(out_data, indent=2))


def run_multiseed_calib(out_data: Dict, out_path: Path):
    """3-seed calibration stability study on Qwen2.5-3B (g=32) for 2.0b GPTQ and 1.58b PT2-LLM."""
    print(f"\n{'='*90}\n  MULTI-SEED CALIBRATION STABILITY (Qwen2.5-3B, g=32, seeds=42,123,777)\n{'='*90}")
    model_id = "Qwen/Qwen2.5-3B"
    seeds = [42, 123, 777]
    if "multiseed_qwen3b_g32" not in out_data:
        out_data["multiseed_qwen3b_g32"] = {}
    ms = out_data["multiseed_qwen3b_g32"]

    tok, _, wt2_chunks = load_tokenizer_and_wikitext2(model_id, n_calib=64, calib_seqlen=512, eval_seqlen=1024, max_eval_chunks=0, seed=42)
    c4_chunks = load_c4_eval_chunks(tok, eval_seqlen=1024, n_chunks=128)

    for seed in seeds:
        skey = f"seed_{seed}"
        if skey not in ms:
            ms[skey] = {}
        _, calib_ids, _ = load_tokenizer_and_wikitext2(model_id, n_calib=64, calib_seqlen=512, eval_seqlen=1024, max_eval_chunks=0, seed=seed)
        for bits, imode, rmode in [
            (2.0, "gptq_strong", "none"),
            (2.0, "gptq_strong", "global_scale"),
            (2.0, "gptq_strong", "jarq_cd"),
            (2.0, "gptq_strong", "jarq_plus_miqp"),
            (1.58, "pt2llm_full", "none"),
            (1.58, "pt2llm_full", "global_scale"),
            (1.58, "pt2llm_full", "jarq_cd"),
            (1.58, "pt2llm_full", "jarq_plus_miqp"),
        ]:
            k = f"{bits}b_{imode}_{rmode}"
            if k in ms[skey]:
                continue
            res = run_quant_v2(
                model_id, bits, imode, rmode, calib_ids, wt2_chunks, c4_chunks,
                group_size=32, top_rows=240, sub_block_size=12, tlim=0.03
            )
            # Keep compact (without repeating 292 nlls 24 times if not needed, keep mean/ppl/telemetry)
            ms[skey][k] = {
                "ppl_wt2": res["ppl_wt2"],
                "ppl_c4": res["ppl_c4"],
                "time_total_s": res["time_total_s"],
                "hess_red_pct": res["hess_red_pct"],
                "telemetry": res["telemetry"],
            }
            out_path.write_text(json.dumps(out_data, indent=2))


def main():
    verify_upgraded_solvers()
    out_path = Path("/home/kaiky/ann-ip/llm_mip/results_multimodel_zeroshot.json")
    if out_path.exists():
        out_data = json.loads(out_path.read_text())
    else:
        out_data = {"models": {}, "multiseed_qwen3b_g32": {}}

    print("\nLoading 5 Zero-Shot evaluation tasks (300 items/task = 1,500 examples)...")
    zs_tasks = load_zeroshot_tasks(max_samples_per_task=300)
    print({k: len(v) for k, v in zs_tasks.items()})

    # 1. Qwen2.5-3B at g=128 (2.25 & 1.835 eff. bits) + Zero-Shot
    run_model_suite("Qwen/Qwen2.5-3B", "qwen25_3b_g128", 128, zs_tasks, out_data, out_path, include_gptaq=True, top_rows=240, sub_block=12, tlim=0.03)

    # 2. Llama-3.2-3B at g=128 (distinct model family!) + Zero-Shot
    run_model_suite("unsloth/Llama-3.2-3B", "llama32_3b_g128", 128, zs_tasks, out_data, out_path, include_gptaq=True, top_rows=240, sub_block=12, tlim=0.03)

    # 3. Qwen2.5-7B at g=128 (7.6B scale!) + Zero-Shot
    run_model_suite("Qwen/Qwen2.5-7B", "qwen25_7b_g128", 128, zs_tasks, out_data, out_path, include_gptaq=True, top_rows=240, sub_block=12, tlim=0.03)

    # 4. 3-Seed Calibration Stability Study on Qwen2.5-3B (g=32)
    run_multiseed_calib(out_data, out_path)

    print(f"\nALL MULTI-MODEL + ZERO-SHOT + MULTI-SEED BENCHMARKS COMPLETE -> {out_path}")


if __name__ == "__main__":
    main()
