"""
Clean 3-split data loading (Calibration / Held-Out Validation / Frozen Test)
with true seeded non-overlapping sampling and exact linear + full-model bit accounting.
"""

import gzip
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def load_model_cpu(model_id: str) -> nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    model.eval()
    return model


def _sample_non_overlapping_windows(
    token_ids: torch.Tensor,
    n_seqs: int,
    seqlen: int,
    seed: int,
    exclude_range: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, List[int]]:
    """
    Sample `n_seqs` strictly NON-OVERLAPPING windows of length `seqlen` from `token_ids`
    using a deterministic RNG seeded by `seed`.
    """
    total_len = int(token_ids.numel())
    n_slots = total_len // seqlen
    valid_slots = []
    for s in range(n_slots):
        start = s * seqlen
        end = start + seqlen
        if exclude_range is not None:
            ex0, ex1 = exclude_range
            if not (end <= ex0 or start >= ex1):
                continue
        valid_slots.append(s)

    if len(valid_slots) < n_seqs:
        raise ValueError(
            f"Requested {n_seqs} non-overlapping windows of length {seqlen}, "
            f"but only {len(valid_slots)} slots exist (total_len={total_len})."
        )

    rng = np.random.RandomState(seed)
    chosen = rng.choice(valid_slots, size=n_seqs, replace=False)
    chosen_sorted = [int(s) for s in chosen]
    seqs = [token_ids[s * seqlen : (s + 1) * seqlen] for s in chosen_sorted]
    return torch.stack(seqs, dim=0), chosen_sorted


def load_wt2_splits(
    tok,
    n_calib: int = 128,
    n_val: int = 64,
    calib_seqlen: int = 512,
    eval_seqlen: int = 1024,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Strictly disjoint WikiText-2 splits:
      - calib: non-overlapping windows from wikitext-2 train
      - val:   non-overlapping windows from wikitext-2 validation (NEVER overlaps train or test!)
      - test:  FULL wikitext-2 test set split into eval_seqlen chunks
    """
    ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    train_enc = tok("\n\n".join(ds_train["text"]), return_tensors="pt").input_ids[0]
    calib_ids, _ = _sample_non_overlapping_windows(train_enc, n_calib, calib_seqlen, seed=seed)

    ds_val = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    val_enc = tok("\n\n".join(ds_val["text"]), return_tensors="pt").input_ids[0]
    val_ids, _ = _sample_non_overlapping_windows(val_enc, n_val, calib_seqlen, seed=seed + 10000)

    ds_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    test_enc = tok("\n\n".join(ds_test["text"]), return_tensors="pt").input_ids[0]
    n_test = test_enc.numel() // eval_seqlen
    test_chunks = test_enc[: n_test * eval_seqlen].view(n_test, eval_seqlen)

    return {
        "calib": calib_ids,
        "val": val_ids,
        "test": test_chunks,
    }


LOCAL_C4_CACHE = {
    "train": Path("/home/kaiky/ann-ip/ptq_icml/cache/c4-train.00000-of-01024.json.gz"),
    "validation": Path("/home/kaiky/ann-ip/ptq_icml/cache/c4-validation.00000-of-00008.json.gz"),
}


def _stream_c4_tokens(
    tok,
    split: str,
    target_tokens: int,
    skip_docs: int = 0,
    min_chars: int = 150,
) -> torch.Tensor:
    """
    Deterministic token collector from allenai/c4 with explicit document skip.
    Reads 100% offline from local cached first shard (byte-for-byte identical to HF streaming!)
    when present, avoiding HF Hub 429 rate limits permanently.
    """
    buf: List[int] = []
    seen_valid = 0
    local_path = LOCAL_C4_CACHE.get(split)
    if local_path is not None and local_path.exists() and local_path.stat().st_size > 1024:
        with gzip.open(local_path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                txt = row.get("text", "")
                if len(txt) < min_chars:
                    continue
                if seen_valid < skip_docs:
                    seen_valid += 1
                    continue
                ids = tok(txt, add_special_tokens=False).input_ids
                buf.extend(ids)
                seen_valid += 1
                if len(buf) >= target_tokens:
                    break
    else:
        ds = load_dataset("allenai/c4", "en", split=split, streaming=True)
        for row in ds:
            txt = row.get("text", "")
            if len(txt) < min_chars:
                continue
            if seen_valid < skip_docs:
                seen_valid += 1
                continue
            ids = tok(txt, add_special_tokens=False).input_ids
            buf.extend(ids)
            seen_valid += 1
            if len(buf) >= target_tokens:
                break
    if len(buf) < target_tokens:
        raise RuntimeError(f"C4 split={split} yielded only {len(buf)} < {target_tokens} tokens.")
    return torch.tensor(buf[:target_tokens], dtype=torch.long)


def load_c4_splits(
    tok,
    n_calib: int = 128,
    n_val: int = 64,
    calib_seqlen: int = 512,
    eval_seqlen: int = 1024,
    n_test_chunks: int = 128,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Strictly disjoint & truly SEEDED C4 splits:
      - calib: seeded non-overlapping windows from C4 train (draws from a 4x larger pool so seed truly varies!)
      - val:   disjoint region of C4 validation (skipping the first 1000 docs reserved for test!)
      - test:  first `n_test_chunks` x `eval_seqlen` tokens from C4 validation (frozen benchmark)
    """
    # Collect a 4x pool from C4 train so different seeds sample genuinely distinct non-overlapping windows
    pool_seqs = max(n_calib * 4, 512)
    # Also vary document offset deterministically by seed mod 7 * 150 so seeds sample distinct documents
    train_skip = (seed % 7) * 150
    train_pool = _stream_c4_tokens(tok, "train", pool_seqs * calib_seqlen, skip_docs=train_skip)
    calib_ids, _ = _sample_non_overlapping_windows(train_pool, n_calib, calib_seqlen, seed=seed)

    # Frozen C4 test chunks: first n_test_chunks from C4 validation
    test_pool = _stream_c4_tokens(tok, "validation", n_test_chunks * eval_seqlen, skip_docs=0)
    test_chunks = test_pool.view(n_test_chunks, eval_seqlen)

    # Disjoint C4 held-out validation chunks: skip well past test documents (skip_docs=2500)
    val_pool = _stream_c4_tokens(tok, "validation", n_val * 2 * calib_seqlen, skip_docs=2500)
    val_ids, _ = _sample_non_overlapping_windows(val_pool, n_val, calib_seqlen, seed=seed + 20000)

    return {
        "calib": calib_ids,
        "val": val_ids,
        "test": test_chunks,
    }


def get_linear_sublayers(layer: nn.Module) -> Dict[str, nn.Linear]:
    return {
        "self_attn.q_proj": layer.self_attn.q_proj,
        "self_attn.k_proj": layer.self_attn.k_proj,
        "self_attn.v_proj": layer.self_attn.v_proj,
        "self_attn.o_proj": layer.self_attn.o_proj,
        "mlp.gate_proj": layer.mlp.gate_proj,
        "mlp.up_proj": layer.mlp.up_proj,
        "mlp.down_proj": layer.mlp.down_proj,
    }


def get_sequential_sublayer_groups(layer: nn.Module) -> List[List[Tuple[str, nn.Linear]]]:
    """
    True sequential execution order inside a Transformer decoder block:
      Stage 1: q_proj, k_proj, v_proj (all share input norm -> attention input)
      Stage 2: o_proj (depends on quantized q/k/v attention output!)
      Stage 3: gate_proj, up_proj (share post-attention norm -> MLP input)
      Stage 4: down_proj (depends on quantized gate/up SwiGLU output!)
    """
    return [
        [
            ("self_attn.q_proj", layer.self_attn.q_proj),
            ("self_attn.k_proj", layer.self_attn.k_proj),
            ("self_attn.v_proj", layer.self_attn.v_proj),
        ],
        [("self_attn.o_proj", layer.self_attn.o_proj)],
        [
            ("mlp.gate_proj", layer.mlp.gate_proj),
            ("mlp.up_proj", layer.mlp.up_proj),
        ],
        [("mlp.down_proj", layer.mlp.down_proj)],
    ]


def compute_model_bit_budget(
    model: nn.Module,
    code_bits: float,
    group_size: int,
    n_meta_fp16: int = 2,
    store_perm_int16: bool = True,
) -> Dict[str, float]:
    """
    Exact bit accounting distinguishing:
      1. Linear-only bits/weight (codes + FP16 scale/offset + optional actorder perm)
      2. Full-model bits/parameter (accounting for BF16 embeddings, norms, biases, untied lm_head)
      3. Estimated serialized bytes on disk (packed weights + metadata + full-precision non-linear params)
    """
    total_params = 0
    seen_ptrs = set()
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_params += p.numel()

    quant_params = 0
    total_groups = 0
    perm_bits = 0
    for layer in model.model.layers:
        for _, mod in get_linear_sublayers(layer).items():
            d_out, d_in = mod.weight.shape
            quant_params += d_out * d_in
            n_g = (d_in + group_size - 1) // group_size
            total_groups += d_out * n_g
            if store_perm_int16:
                perm_bits += d_in * 16

    non_quant_params = total_params - quant_params
    linear_code_bits = quant_params * float(code_bits)
    linear_meta_bits = total_groups * 16.0 * float(n_meta_fp16) + perm_bits
    linear_total_bits = linear_code_bits + linear_meta_bits
    full_model_bits = linear_total_bits + non_quant_params * 16.0

    return {
        "total_params": int(total_params),
        "quant_params": int(quant_params),
        "non_quant_params": int(non_quant_params),
        "non_quant_frac": float(non_quant_params / max(1, total_params)),
        "bits_linear_theory": float(code_bits) + (16.0 * n_meta_fp16) / float(group_size),
        "bits_linear_with_perm": float(linear_total_bits / max(1, quant_params)),
        "bits_full_model": float(full_model_bits / max(1, total_params)),
        "serialized_gb_est": float((full_model_bits / 8.0) / (1024.0 ** 3)),
    }
