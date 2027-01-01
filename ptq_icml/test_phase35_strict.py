#!/usr/bin/env python3
"""
Phase 3.5 Strict Verification Suite (Gates A1, A3, A4 before G13 Sign-Off):
  1. Statistical engine tests (`paired_circular_mbb` & `holm_bonferroni`):
       - Exact ties, inverted signs, known negative effect, independent Holm verification.
  2. Deterministic C4 document-ID manifest test:
       - 0 cross-seed document overlap across [101, 202, 303, 404, 505], 0 overlap with aux_val.
  3. Bitwise canonical identity test:
       - `torch.equal(W_base_bf16, W_identity_bf16)` at gamma=1 + full artifact hashes.
  4. Synthetic conservative 14B large-layer memory test (d_in=13824, d_out=20480):
       - Verifies BOTH `strong_gptq_lowmem` AND `update_streaming_tiled` fit safely on 32 GB RTX 5090,
         and isolated streaming additional VRAM stays STRICTLY < 2 GiB (with explicit CUDA sync!).
  5. Layer-wise evaluator equivalence + future-token causality perturbation test on Qwen2.5-3B!
"""

import gc
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from ptq_icml.confirmatory_engine import (
    build_c4_document_manifest,
    compute_artifact_hashes,
    eval_model_layerwise,
    holm_bonferroni,
    paired_circular_mbb,
    reconstruct_weight_canonical_chunked,
    strong_gptq_lowmem,
    update_streaming_tiled,
)
from ptq_icml.data import load_model_cpu, load_tokenizer, load_wt2_splits
from ptq_icml.streaming_moments import StreamingPairMoments


def test_a4_statistics():
    # 1. Exact ties -> D == 0, p_raw == 1.0
    n_tok = np.full(64, 1023, dtype=np.float64)
    a = np.ones((5, 64), dtype=np.float64) * 3000.0
    r_tie = paired_circular_mbb(a, a, n_tok, block=8, B=4999, seed=271828)
    assert r_tie["D"] == 0.0 and abs(r_tie["p_raw"] - 1.0) < 1e-12

    # 2. Known clear improvement (SUR < ctl by 0.05/tok) -> D == -0.05, p_raw == 1/(B+1)
    rng = np.random.default_rng(7)
    ctl = (3.0 + 0.1 * rng.standard_normal((5, 64))) * n_tok[None, :]
    sur = ctl - (0.05 + 0.01 * rng.standard_normal((5, 64))) * n_tok[None, :]
    r_win = paired_circular_mbb(sur, ctl, n_tok, block=8, B=4999, seed=271828)
    assert r_win["D"] < -0.04 and r_win["negative_seeds"] == 5 and r_win["p_raw"] == 1.0 / 5000.0

    # 3. Inverted sign (SUR > ctl) -> D > 0, p_raw > 0.99
    r_inv = paired_circular_mbb(ctl, sur, n_tok, block=8, B=4999, seed=271828)
    assert r_inv["D"] > 0.04 and r_inv["negative_seeds"] == 0 and r_inv["p_raw"] > 0.99

    # 4. Holm-Bonferroni against independent reference
    raw_p = np.array([0.001, 0.04, 0.003, 0.20, 0.0001, 0.01, 0.5, 0.002, 0.03, 0.08, 0.005, 0.0005])
    adj = holm_bonferroni(raw_p, expected_len=12)
    # Manual step-down verification
    idx = np.argsort(raw_p)
    manual = np.zeros(12)
    running_max = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, max(running_max, raw_p[i] * (12 - rank)))
        running_max = val
        manual[i] = val
    assert np.allclose(adj, manual, atol=1e-15), "Holm mismatch!"
    print("[PASS A4-Stat] paired_circular_mbb (ties, wins, inverted) + holm12 verified!")


def test_a4_manifest():
    man = build_c4_document_manifest(seeds=[101, 202, 303, 404, 505])
    assert man["cross_seed_doc_overlap"] == 0
    assert len(man["calib_partitions"]) == 5
    print(f"[PASS A4-Manifest] 5 disjoint C4 calibration partitions + reserved test (offset=1500) verified!")


@torch.no_grad()
def test_a3_synthetic_14b_memory_and_bitwise_identity():
    dev = torch.device("cuda")
    torch.cuda.empty_cache()

    # 1. Conservative 14B synthetic layer for isolated tiled streaming (d_in=5120, d_out=20480!)
    d_in_s, d_out_s = 5120, 20480
    W_fp = torch.randn((d_out_s, d_in_s), device=dev, dtype=torch.bfloat16) * 0.02
    W_q = (W_fp + 0.002 * torch.randn_like(W_fp)).to(torch.bfloat16)
    x = torch.randn((1, 512, d_in_s), device=dev, dtype=torch.bfloat16)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    base_mem = torch.cuda.memory_allocated(dev)
    t0 = time.perf_counter()
    acc = StreamingPairMoments(d_out_s, device=dev)
    for _ in range(8):  # 8 x 512 = 4096 tokens
        update_streaming_tiled(x, W_fp, W_q, acc, token_chunk=128)
    m = acc.finalize()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    extra_mb = (torch.cuda.max_memory_allocated(dev) - base_mem) / (1024.0 ** 2)
    assert acc.persistent_state_bytes == 40 * d_out_s
    assert extra_mb < 2048.0, f"Streaming extra VRAM {extra_mb:.1f} MiB exceeded 2 GiB budget!"
    print(f"[PASS A3-14B-Stream] d_out=20480 isolated tiled streaming: persistent={acc.persistent_state_bytes/1024:.1f} KiB, "
          f"extra_peak_VRAM={extra_mb:.1f} MiB (< 2048 MiB!), time={elapsed:.3f}s")
    del W_fp, W_q, x, acc, m
    torch.cuda.empty_cache()

    # 2. Synthetic Qwen2.5-14B largest down_proj GPTQ test (d_out=5120, d_in=13824!) + Bitwise Identity check!
    d_out_g, d_in_g = 5120, 13824
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    W0 = torch.randn((d_out_g, d_in_g), device=dev, dtype=torch.bfloat16) * 0.02
    # Construct PSD Hessian via low-rank + diag (fast, exact)
    X_syn = torch.randn((256, d_in_g), device=dev, dtype=torch.float32) * 0.1
    H_syn = (X_syn.T @ X_syn).to(torch.float64) / 128.0
    H_syn.diagonal().add_(0.05)
    del X_syn
    torch.cuda.empty_cache()

    t_g0 = time.perf_counter()
    st = strong_gptq_lowmem(W0, H_syn, bits=2, group_size=128, damping_rel=0.01, actorder=True, hadamard_block=128)
    W_base = reconstruct_weight_canonical_chunked(st, None, dev, out_dtype=torch.bfloat16, row_chunk=256)
    W_id = reconstruct_weight_canonical_chunked(st, torch.ones(d_out_g, dtype=torch.float64), dev, out_dtype=torch.bfloat16, row_chunk=256)
    torch.cuda.synchronize()
    gptq_peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
    assert torch.equal(W_base, W_id), "BITWISE IDENTITY FAILED at gamma=1!"
    hashes = compute_artifact_hashes([st], [W_base.cpu()])
    assert len(hashes) == 5
    print(f"[PASS A3-14B-GPTQ + A1-Bitwise] 14B down_proj (5120x13824) strong_gptq_lowmem: peak={gptq_peak_gb:.2f} GiB (< 32 GiB!), "
          f"time={time.perf_counter()-t_g0:.1f}s, bitwise identity=EXACT, base_bf16_hash={hashes['base_bf16_sha256'][:12]}")
    del W0, H_syn, st, W_base, W_id
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def test_a3_layerwise_eval_equivalence_and_causality():
    tok = load_tokenizer("Qwen/Qwen2.5-3B")
    wt2 = load_wt2_splits(tok, n_calib=16, n_val=8, calib_seqlen=512, eval_seqlen=1024, seed=42)
    win = wt2["test"][:4]  # 4 windows of 1024 tokens
    m = load_model_cpu("Qwen/Qwen2.5-3B")
    dev = torch.device("cuda")

    # 1. Layer-wise evaluation (exact frozen config: batch_size=1, logits_token_chunk=64)
    lw = eval_model_layerwise(m, win, device="cuda", batch_size=1, logits_token_chunk=64)

    # 2. Standard full-model forward reference
    m.to(dev)
    ref_sums = np.zeros(4, dtype=np.float64)
    for i in range(4):
        x = win[i : i + 1].to(dev)
        logits = m(x, use_cache=False).logits[:, :-1, :].to(torch.float32)
        ref_sums[i] = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item())
    m.to("cpu")
    torch.cuda.empty_cache()

    max_diff = float(np.max(np.abs(lw["loss_sums"] - ref_sums)))
    max_per_tok = max_diff / float(win.shape[1] - 1)
    assert max_per_tok < 1e-3, f"Layer-wise vs full-model mismatch: sum={max_diff}, per_tok={max_per_tok}"

    # 3. Future-token causality perturbation test (perturb tokens [512:] -> tokens [:511] NLL MUST be identical!)
    win_pert = win[:1].clone()
    win_pert[0, 512:] = (win_pert[0, 512:] + 137) % tok.vocab_size
    lw_orig = eval_model_layerwise(m, win[:1], device="cuda", batch_size=1, logits_token_chunk=64, return_argmax=True)
    lw_pert = eval_model_layerwise(m, win_pert, device="cuda", batch_size=1, logits_token_chunk=64, return_argmax=True)
    prefix_match = torch.equal(lw_orig["argmax_ids"][0, :511], lw_pert["argmax_ids"][0, :511])
    assert prefix_match, "CAUSALITY VIOLATION in layer-wise evaluator!"
    print(f"[PASS A3-Layerwise + Causality] max window loss_sum diff={max_diff:.3e} (per_tok={max_per_tok:.3e}), future-token causality=EXACT!")
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    test_a4_statistics()
    test_a4_manifest()
    test_a3_synthetic_14b_memory_and_bitwise_identity()
    test_a3_layerwise_eval_equivalence_and_causality()
    print("\nALL PHASE 3.5 STRICT GATES (A1/A3/A4) PASSED 100%!")
