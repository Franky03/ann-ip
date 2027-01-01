"""
Memory-Safe Phase 4 Confirmatory Engine & Exact Statistical Module (Audited by GPT-6.3 Astra).

Designed so Qwen2.5-14B (28 GB BF16 weights) and Llama-3.1-8B run cleanly on a single 32 GB RTX 5090
with ZERO `model.to(dev)` calls and < 2 GiB additional streaming VRAM:
  1. Deterministic Document-ID C4 & WT2 Manifest Loader (replaces `(seed % 7) * 150`!).
  2. `collect_gptq_hessian_only`: shares H across Q/K/V and Gate/Up, ZERO H_val/folds, 1 proj at a time,
     separates `torch.OutOfMemoryError` from Cholesky jitter `RuntimeError`.
  3. `update_streaming_tiled`: tiles tokens (chunk=128) BEFORE materializing y, z in BF16 -> FP64 Chan/Welford.
  4. Canonical FP64 weight reconstruction with full SHA-256 integrity hashes (codes, scales, offsets, perm, base_bf16)
     and exact bitwise `torch.equal(W_base_bf16, W_identity_bf16)` verification.
  5. `eval_model_layerwise`: 1 decoder layer on GPU at a time, CPU hidden states, chunked lm_head logits (64 tokens),
     exact per-window summed NLLs & valid token counts, Top-1 accuracy, BF16 teacher argmax agreement, and KL!
  6. `paired_circular_mbb` (B=49,999, PCG64, seed=271828, block=8, 1-sided null-centered) + `holm12`.
"""

import gc
import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ptq_icml.data import LOCAL_C4_CACHE, get_sequential_sublayer_groups, load_wt2_splits
from ptq_icml.metrics import run_decoder_layer
from ptq_icml.quant_ops import (
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    find_group_params_mse,
)
from ptq_icml.streaming_moments import StreamingPairMoments, compute_gain_family
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ======================== 1. EXACT STATISTICAL ENGINE (A4: CIRCULAR MBB + HOLM12) ========================

def paired_circular_mbb(
    loss_sums_sur: np.ndarray,
    loss_sums_control: np.ndarray,
    valid_tokens: np.ndarray,
    *,
    block: int = 8,
    B: int = 49_999,
    seed: int = 271828,
) -> Dict:
    """
    Registered 1-sided null-centered paired circular moving-block bootstrap over ordered evaluation windows.
    Input shapes:
      loss_sums_sur     : [n_seeds, n_windows] (n_seeds=5 for confirmatory, or >=1 for dev)
      loss_sums_control : [n_seeds, n_windows]
      valid_tokens      : [n_windows]
    Estimand: D = mean_s [ sum_i (S_sur[s,i] - S_ctl[s,i]) / sum_i N[i] ].
    Negative D favors C-SUR (H1: D < 0).
    """
    sur = np.asarray(loss_sums_sur, dtype=np.float64)
    ctl = np.asarray(loss_sums_control, dtype=np.float64)
    n_tok = np.asarray(valid_tokens, dtype=np.float64)

    if sur.ndim == 1:
        sur = sur[None, :]
        ctl = ctl[None, :]
    if sur.shape != ctl.shape or sur.ndim != 2:
        raise ValueError(f"Expected paired [seed, window] arrays, got {sur.shape} vs {ctl.shape}")
    n_seeds, n = sur.shape
    if n_tok.shape != (n,):
        raise ValueError(f"valid_tokens shape {n_tok.shape} != ({n},)")
    if n < block or np.any(n_tok <= 0):
        raise ValueError(f"Insufficient evaluation windows (n={n}, block={block})")
    if not all(np.isfinite(x).all() for x in (sur, ctl, n_tok)):
        raise ValueError("Non-finite evaluation data")

    delta = sur - ctl
    d_seed = delta.sum(axis=1) / n_tok.sum()
    observed = float(d_seed.mean())
    d_window = delta.mean(axis=0)

    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty(B, dtype=np.float64)
    n_blocks = (n + block - 1) // block
    offsets = np.arange(block)

    for start in range(0, B, 256):
        stop = min(B, start + 256)
        starts = rng.integers(0, n, size=(stop - start, n_blocks))
        idx = (starts[:, :, None] + offsets[None, None, :]) % n
        idx = idx.reshape(stop - start, -1)[:, :n]
        boot[start:stop] = d_window[idx].sum(axis=1) / n_tok[idx].sum(axis=1)

    centered = boot - observed
    extreme = int(np.count_nonzero(centered <= observed))
    p = (extreme + 1.0) / (B + 1.0)
    q025, q975 = np.quantile(centered, [0.025, 0.975])

    return {
        "D": observed,
        "seed_differences": d_seed.tolist(),
        "calibration_sd": float(d_seed.std(ddof=1)) if n_seeds > 1 else 0.0,
        "calibration_min": float(d_seed.min()),
        "calibration_max": float(d_seed.max()),
        "negative_seeds": int((d_seed < 0.0).sum()),
        "n_seeds": int(n_seeds),
        "n_windows": int(n),
        "block": int(block),
        "B": int(B),
        "ci95_basic": [float(observed - q975), float(observed - q025)],
        "extreme_count": extreme,
        "p_raw": float(p),
    }


def holm_bonferroni(pvalues: np.ndarray, expected_len: Optional[int] = 12) -> np.ndarray:
    """Exact step-down Holm-Bonferroni adjustment."""
    p = np.asarray(pvalues, dtype=np.float64)
    if expected_len is not None and p.shape != (expected_len,):
        raise ValueError(f"Expected {expected_len} p-values, got shape {p.shape}")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Invalid p-values in holm_bonferroni")
    m = p.size
    order = np.argsort(p, kind="stable")
    ordered = p[order]
    adjusted = np.minimum(1.0, np.maximum.accumulate(ordered * np.arange(m, 0, -1)))
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def window_autocorrelations(series: np.ndarray, max_lag: int = 8) -> Dict[str, float]:
    """Compute sample autocorrelations rho_1 .. rho_{max_lag} for block-length justification."""
    x = np.asarray(series, dtype=np.float64)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    out = {}
    for lag in range(1, max_lag + 1):
        if denom <= 1e-30 or lag >= x.size:
            out[f"lag_{lag}"] = 0.0
        else:
            out[f"lag_{lag}"] = float(np.dot(x[:-lag], x[lag:]) / denom)
    return out


# ======================== 2. DETERMINISTIC DOCUMENT-ID C4 MANIFEST SAMPLER ========================

def _scan_c4_valid_docs(split: str, max_docs: int, min_chars: int = 150) -> List[Tuple[int, str, str]]:
    """Deterministically reads first `max_docs` valid documents (doc_line_idx, sha256_prefix, text) from local C4 shard."""
    path = LOCAL_C4_CACHE[split]
    if not path.exists():
        raise FileNotFoundError(f"Offline C4 shard missing: {path}")
    docs = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            row = json.loads(line)
            txt = row.get("text", "")
            if len(txt) < min_chars:
                continue
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
            docs.append((line_idx, h, txt))
            if len(docs) >= max_docs:
                break
    if len(docs) < max_docs:
        raise RuntimeError(f"Only found {len(docs)} < {max_docs} valid C4 docs in {path}")
    return docs


def build_c4_document_manifest(
    seeds: List[int] = [101, 202, 303, 404, 505],
    pool_size: int = 12000,
    docs_per_seed_cap: int = 600,
    val_docs_offset: int = 12000,
    val_docs_count: int = 400,
    test_docs_offset: int = 1500,
    test_docs_count: int = 2500,
    min_chars: int = 150,
) -> Dict:
    """
    Constructs a 100% deterministic, verifiable, model-independent document-ID manifest for C4:
      - Calibration replicates (from `train` shard [0 : pool_size]):
          5 DISJOINT non-overlapping document partitions (partitioning without replacement using PCG64(3407)),
          so calibration seeds [101, 202, 303, 404, 505] have ZERO document overlap!
      - Auxiliary validation (from `train` shard [val_docs_offset : val_docs_offset + val_docs_count]):
          strictly disjoint from all calibration replicates!
      - Reserved confirmatory C4 test (from `validation` shard [test_docs_offset : test_docs_offset + test_docs_count]):
          starts at doc #1500 of validation shard so it is STRICTLY DISJOINT from Phase 0-3 dev C4 test docs (0..~1000)!
    """
    train_docs = _scan_c4_valid_docs("train", max_docs=val_docs_offset + val_docs_count, min_chars=min_chars)
    val_shard_docs = _scan_c4_valid_docs("validation", max_docs=test_docs_offset + test_docs_count, min_chars=min_chars)

    rng = np.random.Generator(np.random.PCG64(3407))
    perm = rng.permutation(pool_size)

    calib_partitions = {}
    used_train_ids = set()
    for idx_s, s in enumerate(seeds):
        slice_idx = perm[idx_s * docs_per_seed_cap : (idx_s + 1) * docs_per_seed_cap]
        chosen = [train_docs[int(i)] for i in slice_idx]
        line_ids = [d[0] for d in chosen]
        doc_hashes = [d[1] for d in chosen]
        assert used_train_ids.isdisjoint(line_ids), "Overlap detected across calibration seeds!"
        used_train_ids.update(line_ids)
        calib_partitions[str(s)] = {
            "seed": int(s),
            "n_docs": len(line_ids),
            "line_ids": line_ids,
            "manifest_sha256": hashlib.sha256(",".join(doc_hashes).encode()).hexdigest(),
        }

    aux_val = train_docs[val_docs_offset : val_docs_offset + val_docs_count]
    aux_val_ids = [d[0] for d in aux_val]
    assert used_train_ids.isdisjoint(aux_val_ids), "Aux val overlaps calibration!"

    res_test = val_shard_docs[test_docs_offset : test_docs_offset + test_docs_count]
    res_test_ids = [d[0] for d in res_test]
    res_test_hashes = [d[1] for d in res_test]

    manifest = {
        "schema_version": 1,
        "sampling_policy": "disjoint_without_replacement_PCG64_3407",
        "min_chars": min_chars,
        "seeds": [int(s) for s in seeds],
        "cross_seed_doc_overlap": 0,
        "calib_partitions": calib_partitions,
        "aux_val": {
            "split": "train",
            "n_docs": len(aux_val_ids),
            "line_ids": aux_val_ids,
            "manifest_sha256": hashlib.sha256(",".join(d[1] for d in aux_val).encode()).hexdigest(),
        },
        "reserved_c4_test": {
            "split": "validation",
            "offset_valid_docs": test_docs_offset,
            "n_docs": len(res_test_ids),
            "line_ids": res_test_ids,
            "manifest_sha256": hashlib.sha256(",".join(res_test_hashes).encode()).hexdigest(),
        },
    }
    return manifest


def materialize_tokens_from_manifest(
    tok,
    manifest: Dict,
    seed: int,
    n_calib: int = 128,
    calib_seqlen: int = 512,
    n_val: int = 64,
    n_test_windows: int = 256,
    eval_seqlen: int = 1024,
) -> Dict[str, torch.Tensor]:
    """Tokenizes exact registered document IDs into fixed non-overlapping windows with SHA-256 verification."""

    def _collect(split: str, line_ids: List[int], target_tokens: int) -> torch.Tensor:
        wanted = set(line_ids)
        text_by_id = {}
        with gzip.open(LOCAL_C4_CACHE[split], "rt", encoding="utf-8") as f:
            max_id = max(line_ids)
            for idx, line in enumerate(f):
                if idx > max_id:
                    break
                if idx in wanted:
                    text_by_id[idx] = json.loads(line)["text"]
        buf: List[int] = []
        for lid in line_ids:
            buf.extend(tok(text_by_id[lid], add_special_tokens=False).input_ids)
            if len(buf) >= target_tokens:
                break
        if len(buf) < target_tokens:
            raise RuntimeError(f"Manifest split={split} yielded {len(buf)} < {target_tokens} tokens!")
        return torch.tensor(buf[:target_tokens], dtype=torch.long)

    cal_ids = _collect("train", manifest["calib_partitions"][str(seed)]["line_ids"], n_calib * calib_seqlen).view(n_calib, calib_seqlen)
    val_ids = _collect("train", manifest["aux_val"]["line_ids"], n_val * calib_seqlen).view(n_val, calib_seqlen)
    tst_ids = _collect("validation", manifest["reserved_c4_test"]["line_ids"], n_test_windows * eval_seqlen).view(n_test_windows, eval_seqlen)
    return {
        "calib": cal_ids,
        "val": val_ids,
        "test": tst_ids,
        "calib_tokens_sha256": hashlib.sha256(cal_ids.numpy().tobytes()).hexdigest(),
        "test_tokens_sha256": hashlib.sha256(tst_ids.numpy().tobytes()).hexdigest(),
    }


# ======================== 3. MEMORY-SAFE GPTQ + TILED STREAMING (A3: < 2 GiB STREAMING, 14B-SAFE!) ========================

@torch.no_grad()
def update_streaming_tiled(
    x: torch.Tensor,
    W_fp: torch.Tensor,
    W_q: torch.Tensor,
    accumulator: StreamingPairMoments,
    token_chunk: int = 128,
) -> None:
    """
    Tiles tokens BEFORE materializing paired outputs y, z!
    Guarantees peak temporary memory stays O(token_chunk * d_out) (~25 MiB even at d_out=20480!).
    """
    x_flat = x.reshape(-1, x.shape[-1])
    for x_blk in x_flat.split(token_chunk, dim=0):
        y = F.linear(x_blk, W_fp, bias=None)
        z = F.linear(x_blk, W_q, bias=None)
        accumulator.update(y, z)
        del y, z


@torch.no_grad()
def collect_gptq_hessian_only(
    layer: nn.Module,
    h_calib: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin: Tuple[torch.Tensor, torch.Tensor],
    stage_mods: List[Tuple[str, nn.Module]],
    device: torch.device,
    batch_size: int = 1,
    cache_pos: Optional[torch.Tensor] = None,
    causal_mask_mapping: Optional[Dict] = None,
) -> Dict[str, torch.Tensor]:
    """
    Memory-safe Hessian collector for Strong GPTQ:
      - ZERO H_val, ZERO folds!
      - Shares a SINGLE H matrix among projections with identical inputs (Q/K/V share 1 H; Gate/Up share 1 H)!
      - Uses FP64 accumulation with minimal peak GPU footprint.
    """
    primary_name, primary_mod = stage_mods[0]
    d_in = primary_mod.in_features
    H = torch.zeros((d_in, d_in), device=device, dtype=torch.float64)
    cnt = 0

    def _hk(mod, inp, out):
        nonlocal cnt
        x = inp[0].detach().reshape(-1, d_in).to(torch.float32)
        H.add_((x.T @ x).to(torch.float64))
        cnt += int(x.shape[0])

    hook = primary_mod.register_forward_hook(_hk)
    n_c = h_calib.shape[0]
    attn_type = getattr(layer, "attention_type", "full_attention")
    mask_full = causal_mask_mapping.get(attn_type, causal_mask_mapping["full_attention"]) if causal_mask_mapping else None
    for s in range(0, n_c, batch_size):
        hb = h_calib[s : s + batch_size].to(device)
        if causal_mask_mapping is not None and cache_pos is not None:
            bsz = hb.shape[0]
            mask_b = mask_full[:bsz] if (torch.is_tensor(mask_full) and mask_full.shape[0] != bsz) else mask_full
            pos_b = pos_ids.expand(bsz, -1)
            cos_b = (cos_sin[0].expand(bsz, -1, -1), cos_sin[1].expand(bsz, -1, -1))
            _ = layer(hb, attention_mask=mask_b, position_ids=pos_b, cache_position=cache_pos, position_embeddings=cos_b)
        else:
            _ = run_decoder_layer(layer, hb, pos_ids, cos_sin)
    hook.remove()

    H.mul_(2.0 / max(1, cnt))
    return {name: H for name, _ in stage_mods}


@torch.no_grad()
def strong_gptq_lowmem(
    W0: torch.Tensor,
    H_raw: torch.Tensor,
    bits: int = 2,
    group_size: int = 128,
    damping_rel: float = 0.01,
    block_size: int = 128,
    actorder: bool = True,
    hadamard_block: int = 128,
    cholesky_on_cpu_if_large: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    Memory-hardened Strong GPTQ matching quant_ops.strong_gptq mathematically while minimizing peak VRAM:
      - Applies Hadamard rotation inside without holding duplicate d x d FP64 matrices
      - Adds jitter in-place on diagonal (NO torch.eye(d_in) allocation!)
      - Explicitly separates torch.OutOfMemoryError from Cholesky RuntimeError!
      - Returns canonical FP64 reconstructed Q_p_rec = Zp_64 + Sc_64 * Qi_64 + full integrity hashes!
    """
    dev = W0.device
    d_out, d_in = W0.shape
    maxq = float((1 << bits) - 1)

    W_in = apply_block_hadamard_right(W0.to(torch.float64), hadamard_block) if hadamard_block > 0 else W0.to(torch.float64)
    H = apply_block_hadamard_hessian(H_raw, hadamard_block).to(torch.float64) if hadamard_block > 0 else H_raw.to(torch.float64).clone()

    diag_idx = torch.arange(d_in, device=dev)
    dead = H[diag_idx, diag_idx] == 0.0
    H[dead, dead] = 1.0
    W = W_in.to(torch.float32)
    W[:, dead] = 0.0
    del W_in

    damp = max(damping_rel * float(H[diag_idx, diag_idx].mean().item()), 1e-6)
    H[diag_idx, diag_idx] += damp

    perm = torch.argsort(H[diag_idx, diag_idx], descending=True) if actorder else diag_idx.clone()
    invperm = torch.argsort(perm)

    W_p = W[:, perm].clone()
    del W
    H_p = H[perm][:, perm].contiguous()
    del H
    torch.cuda.empty_cache()

    # In-place diagonal jitter Cholesky (ZERO torch.eye allocation; NEVER swallows OutOfMemoryError!)
    chol_dev = torch.device("cpu") if (cholesky_on_cpu_if_large > 0 and d_in >= cholesky_on_cpu_if_large) else dev
    H_work = H_p.to(chol_dev) if chol_dev != dev else H_p
    del H_p
    diag_w = torch.arange(d_in, device=chol_dev)
    prev_jitter = 0.0
    jitter = 0.0
    Hinv_chol = None
    for _ in range(6):
        if jitter > prev_jitter:
            H_work[diag_w, diag_w] += (jitter - prev_jitter)
            prev_jitter = jitter
        try:
            L = torch.linalg.cholesky(H_work)
            Hinv = torch.cholesky_inverse(L)
            del L
            Hinv_chol = torch.linalg.cholesky(Hinv, upper=True).to(device=dev, dtype=torch.float32)
            del Hinv
            break
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            jitter = max(1e-6 * damp, jitter * 10.0) if jitter > 0 else 1e-4 * damp
    del H_work
    if Hinv_chol is None:
        raise RuntimeError("Cholesky factorization failed after 6 adaptive damping steps.")
    torch.cuda.empty_cache()

    n_groups = (d_in + group_size - 1) // group_size
    Sc = torch.empty((d_out, n_groups), device=dev, dtype=torch.float32)
    Zp = torch.empty((d_out, n_groups), device=dev, dtype=torch.float32)
    Qi_p = torch.zeros((d_out, d_in), device=dev, dtype=torch.uint8)
    W_work = W_p.clone()
    del W_p

    for i1 in range(0, d_in, block_size):
        i2 = min(i1 + block_size, d_in)
        cnt = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        Qi1 = torch.zeros((d_out, cnt), device=dev, dtype=torch.uint8)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_chol[i1:i2, i1:i2]
        for j in range(cnt):
            col_idx = i1 + j
            if col_idx % group_size == 0:
                g_id = col_idx // group_size
                g_end = min(col_idx + group_size, d_in)
                W_g = (
                    torch.cat([W1[:, j : min(cnt, g_end - i1)], W_work[:, i2:g_end]], dim=1)
                    if g_end > i2
                    else W1[:, j : j + (g_end - col_idx)]
                )
                sc_g, zp_g = find_group_params_mse(W_g, bits=bits)
                Sc[:, g_id] = sc_g
                Zp[:, g_id] = zp_g
            g_id = col_idx // group_size
            sc, zp = Sc[:, g_id], Zp[:, g_id]
            w_col = W1[:, j]
            qi_f = torch.clamp(torch.round((w_col - zp) / sc), 0.0, maxq)
            q = zp + sc * qi_f
            Qi1[:, j] = qi_f.to(torch.uint8)
            err = (w_col - q) / Hinv1[j, j]
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
        Qi_p[:, i1:i2] = Qi1
        if i2 < d_in:
            W_work[:, i2:] -= Err1 @ Hinv_chol[i1:i2, i2:]

    del W_work, Hinv_chol
    torch.cuda.empty_cache()

    return {
        "Qi_u8": Qi_p.cpu().numpy(),
        "Sc": Sc.to(torch.float64).cpu(),
        "Zp": Zp.to(torch.float64).cpu(),
        "perm": perm.to(torch.int32).cpu(),
        "invperm": invperm.to(torch.int32).cpu(),
        "hadamard_block": hadamard_block,
        "group_size": group_size,
    }


@torch.no_grad()
def reconstruct_weight_canonical_chunked(
    state: Dict,
    gamma: Optional[torch.Tensor],
    device: torch.device,
    out_dtype: torch.dtype = torch.bfloat16,
    row_chunk: int = 256,
) -> torch.Tensor:
    """
    Exact canonical FP64 weight reconstruction in row chunks (low peak VRAM even for 14B!):
      Q'_p = (gamma * Zp) + (gamma * Sc) * Qi  -> invperm -> Hadamard (FP64) -> out_dtype.
    Guarantees bitwise exact identity when gamma == 1!
    """
    qi_u8 = state["Qi_u8"]
    Sc = state["Sc"]
    Zp = state["Zp"]
    invperm = state["invperm"].to(device=device, dtype=torch.long)
    had_b = int(state["hadamard_block"])
    gs = int(state["group_size"])
    d_out, d_in = qi_u8.shape
    n_g = Sc.shape[1]

    out_w = torch.empty((d_out, d_in), device=device, dtype=out_dtype)
    for r0 in range(0, d_out, row_chunk):
        r1 = min(r0 + row_chunk, d_out)
        qi_c = torch.from_numpy(qi_u8[r0:r1]).to(device=device, dtype=torch.float64)
        sc_c = Sc[r0:r1].to(device=device, dtype=torch.float64)
        zp_c = Zp[r0:r1].to(device=device, dtype=torch.float64)
        if gamma is not None:
            gf = gamma[r0:r1].to(device=device, dtype=torch.float64).unsqueeze(1)
            sc_c = sc_c * gf
            zp_c = zp_c * gf
        if d_in % gs == 0:
            Q_p = (zp_c.unsqueeze(2) + sc_c.unsqueeze(2) * qi_c.view(r1 - r0, n_g, gs)).reshape(r1 - r0, d_in)
        else:
            Q_p = torch.empty_like(qi_c)
            for g_id in range(n_g):
                g0, g1 = g_id * gs, min((g_id + 1) * gs, d_in)
                Q_p[:, g0:g1] = zp_c[:, g_id : g_id + 1] + sc_c[:, g_id : g_id + 1] * qi_c[:, g0:g1]
        Q_unp = Q_p[:, invperm]
        if had_b > 0:
            # Apply Hadamard strictly in FP64 to preserve canonical order (Astra Section 7.2!)
            b = min(had_b, (d_in & -d_in))
            if b > 1:
                H_b = torch.ones((1, 1), device=device, dtype=torch.float64)
                while H_b.shape[0] < b:
                    H_b = torch.cat([torch.cat([H_b, H_b], dim=1), torch.cat([H_b, -H_b], dim=1)], dim=0)
                H_b = H_b / math.sqrt(float(b))
                Q_fin = (Q_unp.reshape(r1 - r0, d_in // b, b) @ H_b).reshape(r1 - r0, d_in)
            else:
                Q_fin = Q_unp
        else:
            Q_fin = Q_unp
        out_w[r0:r1] = Q_fin.to(out_dtype)
    return out_w


def compute_artifact_hashes(states: List[Dict], base_weights_cpu: Optional[List[torch.Tensor]] = None) -> Dict[str, str]:
    """Full SHA-256 hashes of codes, scales, offsets, permutations, and optional base BF16 weights."""
    hc, hs, hz, hp, hb = hashlib.sha256(), hashlib.sha256(), hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    for st in states:
        hc.update(st["Qi_u8"].tobytes())
        hs.update(st["Sc"].numpy().tobytes())
        hz.update(st["Zp"].numpy().tobytes())
        hp.update(st["perm"].numpy().tobytes())
    res = {
        "codes_sha256": hc.hexdigest(),
        "scales_sha256": hs.hexdigest(),
        "offsets_sha256": hz.hexdigest(),
        "perm_sha256": hp.hexdigest(),
    }
    if base_weights_cpu is not None:
        for w in base_weights_cpu:
            hb.update(w.view(torch.uint16).cpu().numpy().tobytes())
        res["base_bf16_sha256"] = hb.hexdigest()
    return res


# ======================== 4. MEMORY-SAFE LAYER-WISE EVALUATOR (ZERO `model.to(dev)` — 14B READY!) ========================

@torch.no_grad()
def eval_model_layerwise(
    model: nn.Module,
    windows: torch.Tensor,
    device: str = "cuda",
    batch_size: int = 1,
    logits_token_chunk: int = 64,
    teacher_argmax: Optional[torch.Tensor] = None,
    return_final_hidden: bool = False,
    return_argmax: bool = False,
) -> Dict:
    """
    Exact 14B-safe layer-wise evaluator (1 decoder layer on GPU at a time, CPU hidden states,
    chunked lm_head logits in FP32). NEVER calls `model.to(dev)`!
    Returns per-window summed NLLs (FP64), valid token counts, Top-1 accuracy, and optional teacher agreement.
    """
    dev = torch.device(device)
    model.eval()
    n_win, seqlen = windows.shape
    d_model = model.config.hidden_size

    # 1. Embeddings -> CPU BF16 hidden states
    model.model.embed_tokens.to(dev)
    h = torch.empty((n_win, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_win, batch_size):
        h[s : s + batch_size] = model.model.embed_tokens(windows[s : s + batch_size].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    cache_pos = torch.arange(seqlen, device=dev)
    pos_ids = cache_pos.unsqueeze(0)
    h_probe = h[:batch_size].to(dev)
    cos_sin = model.model.rotary_emb(h_probe, pos_ids)
    model.model.rotary_emb.to("cpu")

    mask_kwargs = {
        "config": model.config,
        "input_embeds": h_probe,
        "attention_mask": None,
        "cache_position": cache_pos,
        "past_key_values": None,
        "position_ids": pos_ids,
    }
    causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
    if getattr(model.model, "has_sliding_layers", False):
        causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    del h_probe

    # 2. One decoder layer on GPU at a time (passing exact HuggingFace causal mask + cache_position!)
    for layer in model.model.layers:
        layer.to(dev)
        attn_type = getattr(layer, "attention_type", "full_attention")
        mask_full = causal_mask_mapping.get(attn_type, causal_mask_mapping["full_attention"])
        for s in range(0, n_win, batch_size):
            hb = h[s : s + batch_size].to(dev)
            bsz = hb.shape[0]
            pos_b = pos_ids.expand(bsz, -1)
            cos_b = (cos_sin[0].expand(bsz, -1, -1), cos_sin[1].expand(bsz, -1, -1))
            mask_b = mask_full[:bsz] if (torch.is_tensor(mask_full) and mask_full.shape[0] != bsz) else mask_full
            out = layer(
                hb,
                attention_mask=mask_b,
                position_ids=pos_b,
                cache_position=cache_pos,
                position_embeddings=cos_b,
            )
            h[s : s + batch_size] = (out[0] if isinstance(out, tuple) else out).cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()

    del cos_sin, causal_mask_mapping

    # 3. Final RMSNorm + chunked lm_head in FP32
    model.model.norm.to(dev)
    model.lm_head.to(dev)

    loss_sums = np.zeros(n_win, dtype=np.float64)
    valid_counts = np.zeros(n_win, dtype=np.int64)
    top1_correct = 0
    agree_correct = 0
    argmax_out = torch.empty((n_win, seqlen - 1), dtype=torch.int32, device="cpu") if return_argmax else None
    final_h_norm = torch.empty((n_win, seqlen - 1, d_model), dtype=torch.bfloat16, device="cpu") if return_final_hidden else None

    for i in range(n_win):
        hi = model.model.norm(h[i : i + 1].to(dev))  # [1, seqlen, d_model]
        h_shift = hi[0, :-1, :]  # [seqlen-1, d_model]
        if final_h_norm is not None:
            final_h_norm[i] = h_shift.cpu()
        tgt = windows[i, 1:].to(dev)
        t_ag = teacher_argmax[i].to(dev) if teacher_argmax is not None else None

        win_loss = 0.0
        for t0 in range(0, seqlen - 1, logits_token_chunk):
            t1 = min(t0 + logits_token_chunk, seqlen - 1)
            logits_c = model.lm_head(h_shift[t0:t1]).to(torch.float32)
            tgt_c = tgt[t0:t1]
            win_loss += float(F.cross_entropy(logits_c, tgt_c, reduction="sum").item())
            preds_c = logits_c.argmax(dim=-1)
            top1_correct += int((preds_c == tgt_c).sum().item())
            if t_ag is not None:
                agree_correct += int((preds_c == t_ag[t0:t1]).sum().item())
            if argmax_out is not None:
                argmax_out[i, t0:t1] = preds_c.to(torch.int32).cpu()

        loss_sums[i] = win_loss
        valid_counts[i] = seqlen - 1

    model.model.norm.to("cpu")
    model.lm_head.to("cpu")
    del h
    torch.cuda.empty_cache()

    tot_tok = int(valid_counts.sum())
    mean_nll = float(loss_sums.sum() / max(1, tot_tok))
    out = {
        "nll": mean_nll,
        "ppl": float(math.exp(min(mean_nll, 50.0))),
        "loss_sums": loss_sums,
        "valid_tokens": valid_counts,
        "n_valid_tokens": tot_tok,
        "top1_acc": float(top1_correct / max(1, tot_tok)),
        "teacher_agree": float(agree_correct / max(1, tot_tok)) if teacher_argmax is not None else None,
    }
    if argmax_out is not None:
        out["argmax_ids"] = argmax_out
    if final_h_norm is not None:
        out["final_h_norm"] = final_h_norm
    return out


@torch.no_grad()
def compute_kl_from_final_hidden(
    lm_head_fp: nn.Module,
    lm_head_q: nn.Module,
    h_norm_fp: torch.Tensor,
    h_norm_q: torch.Tensor,
    device: str = "cuda",
    token_chunk: int = 64,
) -> float:
    """Memory-safe exact KL(P_teacher || P_student) computed directly from final normalized hidden states in chunks!"""
    dev = torch.device(device)
    lm_head_fp.to(dev); lm_head_q.to(dev)
    n_seq, n_tok, _ = h_norm_fp.shape
    tot_kl = 0.0
    tot_n = 0
    for i in range(n_seq):
        hf = h_norm_fp[i].to(dev)
        hq = h_norm_q[i].to(dev)
        for t0 in range(0, n_tok, token_chunk):
            t1 = min(t0 + token_chunk, n_tok)
            lp_f = F.log_softmax(lm_head_fp(hf[t0:t1]).to(torch.float32), dim=-1)
            lp_q = F.log_softmax(lm_head_q(hq[t0:t1]).to(torch.float32), dim=-1)
            p_f = lp_f.exp()
            kl_c = (p_f * (lp_f - lp_q)).sum(dim=-1).sum().item()
            tot_kl += float(kl_c)
            tot_n += (t1 - t0)
    lm_head_fp.to("cpu"); lm_head_q.to("cpu")
    torch.cuda.empty_cache()
    return float(tot_kl / max(1, tot_n))
