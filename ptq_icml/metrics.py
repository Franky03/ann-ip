"""
Exact evaluation, teacher-KL measurement, statistical inference, and reproducibility metadata.
"""

import gc
import math
import subprocess
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon


def get_repro_metadata() -> Dict:
    def _run(cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(_run(["git", "status", "--porcelain"])),
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    try:
        import gurobipy as gp
        meta["gurobi_version"] = ".".join(map(str, gp.gurobi.version()))
    except Exception:
        meta["gurobi_version"] = "none"
    try:
        import lm_eval
        meta["lm_eval_version"] = getattr(lm_eval, "__version__", "unknown")
    except Exception:
        meta["lm_eval_version"] = "none"
    return meta


def run_decoder_layer(
    layer: nn.Module,
    h: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    b = h.shape[0]
    pos_b = pos_ids.expand(b, -1)
    cos_b = (cos_sin[0].expand(b, -1, -1), cos_sin[1].expand(b, -1, -1))
    out = layer(h, position_ids=pos_b, position_embeddings=cos_b)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def eval_ppl_direct(
    model: nn.Module,
    test_chunks: torch.Tensor,
    device: str = "cuda",
) -> Tuple[float, float, np.ndarray]:
    """
    Exact full-model forward pass NLL & Perplexity evaluation.
    Falls back automatically to VRAM-safe streaming if model exceeds free GPU memory.
    Returns (ppl, mean_nll, per_chunk_nll_array).
    """
    dev = torch.device(device)
    model.eval()
    n_chunks, seqlen = test_chunks.shape
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    chunk_nlls = np.zeros(n_chunks, dtype=np.float64)

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    if param_bytes + 4 * (1024 ** 3) < free_bytes:
        model.to(dev)
        for s in range(n_chunks):
            ids = test_chunks[s : s + 1].to(dev)
            logits = model(ids, use_cache=False).logits.float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = ids[:, 1:].contiguous()
            tok_loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            chunk_nlls[s] = float(tok_loss.mean().item())
            del ids, logits, shift_logits, shift_labels, tok_loss
        model.to("cpu")
        torch.cuda.empty_cache()
    else:
        chunk_nlls = _eval_nll_streaming(model, test_chunks, device=device)

    mean_nll = float(np.mean(chunk_nlls))
    return float(math.exp(mean_nll)), mean_nll, chunk_nlls


@torch.no_grad()
def _eval_nll_streaming(
    model: nn.Module,
    test_chunks: torch.Tensor,
    device: str = "cuda",
    batch_size: int = 4,
) -> np.ndarray:
    model.eval()
    n_chunks, seqlen = test_chunks.shape
    dev = torch.device(device)

    model.model.embed_tokens.to(dev)
    hidden = torch.empty((n_chunks, seqlen, model.config.hidden_size), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_chunks, batch_size):
        e = min(s + batch_size, n_chunks)
        hidden[s:e] = model.model.embed_tokens(test_chunks[s:e].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(hidden[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    for layer in model.model.layers:
        layer.to(dev)
        for s in range(0, n_chunks, batch_size):
            e = min(s + batch_size, n_chunks)
            hidden[s:e] = run_decoder_layer(layer, hidden[s:e].to(dev), pos_ids, cos_sin).cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()

    model.model.norm.to(dev)
    model.lm_head.to(dev)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    chunk_nlls = np.zeros(n_chunks, dtype=np.float64)
    for s in range(n_chunks):
        h = model.model.norm(hidden[s : s + 1].to(dev))
        logits = model.lm_head(h).float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = test_chunks[s : s + 1, 1:].to(dev).contiguous()
        tok_loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        chunk_nlls[s] = float(tok_loss.mean().item())
        del h, logits, shift_logits, shift_labels, tok_loss

    model.model.norm.to("cpu")
    model.lm_head.to("cpu")
    del hidden, cos_sin
    gc.collect()
    torch.cuda.empty_cache()
    return chunk_nlls


@torch.no_grad()
def collect_teacher_logprobs(
    model: nn.Module,
    val_seqs: torch.Tensor,
    n_seqs: int = 16,
    device: str = "cuda",
) -> List[torch.Tensor]:
    """
    Collect full-precision teacher log-probabilities (stored in FP16 on CPU) for exact KL(p_fp || p_q).
    Using 16 x 512 tokens (~8k tokens) uses ~2.4 GB CPU RAM for Qwen vocab 152k and runs in ~0.8s.
    """
    dev = torch.device(device)
    model.eval()
    seqs = val_seqs[:n_seqs]
    out_lp: List[torch.Tensor] = []

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    if param_bytes + 4 * (1024 ** 3) < free_bytes:
        model.to(dev)
        for s in range(seqs.shape[0]):
            ids = seqs[s : s + 1].to(dev)
            logits = model(ids, use_cache=False).logits[:, :-1, :].float()
            lp = F.log_softmax(logits, dim=-1).to(torch.float16).cpu()
            out_lp.append(lp)
            del ids, logits
        model.to("cpu")
        torch.cuda.empty_cache()
    else:
        raise RuntimeError("Teacher logprobs streaming fallback not yet needed for <=8B on 32GB GPU.")
    return out_lp


@torch.no_grad()
def eval_kl_vs_teacher(
    model: nn.Module,
    val_seqs: torch.Tensor,
    teacher_logprobs: List[torch.Tensor],
    device: str = "cuda",
) -> Tuple[float, float]:
    """
    Compute exact token-averaged KL(p_teacher || p_student) and held-out validation NLL
    on `val_seqs[:len(teacher_logprobs)]`.
    """
    dev = torch.device(device)
    model.eval()
    n = len(teacher_logprobs)
    seqs = val_seqs[:n]
    loss_fn = nn.CrossEntropyLoss(reduction="mean")

    kl_vals = []
    nll_vals = []
    model.to(dev)
    for s in range(n):
        ids = seqs[s : s + 1].to(dev)
        logits = model(ids, use_cache=False).logits[:, :-1, :].float()
        log_q = F.log_softmax(logits, dim=-1)
        log_p = teacher_logprobs[s].to(dev, dtype=torch.float32)
        p = log_p.exp()
        kl = (p * (log_p - log_q)).sum(dim=-1).mean().item()
        kl_vals.append(float(kl))
        nll = loss_fn(logits.view(-1, logits.size(-1)), ids[:, 1:].contiguous().view(-1)).item()
        nll_vals.append(float(nll))
        del ids, logits, log_q, log_p, p
    model.to("cpu")
    torch.cuda.empty_cache()
    return float(np.mean(kl_vals)), float(np.mean(nll_vals))


def moving_block_bootstrap_ci(
    diffs: np.ndarray,
    block_len: int = 8,
    n_boot: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    n = len(diffs)
    if n <= 1:
        return 0.0, 0.0, 1.0
    b = min(block_len, max(1, n // 4))
    n_blocks = int(math.ceil(n / b))
    rng = np.random.RandomState(seed)
    max_start = max(1, n - b + 1)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for r in range(n_boot):
        starts = rng.randint(0, max_start, size=n_blocks)
        sample = np.concatenate([diffs[s : s + b] for s in starts])[:n]
        boot_means[r] = np.mean(sample)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    centered = boot_means - np.mean(diffs)
    obs = abs(float(np.mean(diffs)))
    p_boot = float((np.sum(np.abs(centered) >= obs) + 1) / (n_boot + 1))
    return float(lo), float(hi), p_boot


def paired_nll_significance(
    name_a: str,
    nll_a: np.ndarray,
    name_b: str,
    nll_b: np.ndarray,
    block_len: int = 8,
) -> Dict:
    """
    Paired comparison: positive nll_gain means `name_a` has LOWER NLL (better) than `name_b`.
    """
    nll_a = np.asarray(nll_a, dtype=np.float64)
    nll_b = np.asarray(nll_b, dtype=np.float64)
    diffs = nll_b - nll_a
    n = len(diffs)
    wins = int(np.sum(diffs > 1e-9))
    ties = int(np.sum(np.abs(diffs) <= 1e-9))
    losses = int(np.sum(diffs < -1e-9))
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

    if n > 2 and std_diff > 1e-12:
        d0 = diffs[:-1] - mean_diff
        d1 = diffs[1:] - mean_diff
        rho1 = float(np.dot(d0, d1) / (np.sqrt(np.dot(d0, d0) * np.dot(d1, d1)) + 1e-12))
    else:
        rho1 = 0.0
    rho_c = max(-0.95, min(0.95, rho1))
    n_eff = float(n * (1.0 - rho_c) / (1.0 + rho_c))

    if wins + losses > 0:
        _, p_wilc = wilcoxon(diffs, alternative="two-sided")
        p_wilc = float(p_wilc)
    else:
        p_wilc = 1.0

    ci_lo, ci_hi, p_mbb = moving_block_bootstrap_ci(diffs, block_len=block_len)
    ppl_a = float(math.exp(float(np.mean(nll_a))))
    ppl_b = float(math.exp(float(np.mean(nll_b))))
    sig = "***" if p_mbb < 0.001 else ("**" if p_mbb < 0.01 else ("*" if p_mbb < 0.05 else "ns"))

    return {
        "method_a": name_a,
        "method_b": name_b,
        "n_chunks": n,
        "ppl_a": ppl_a,
        "ppl_b": ppl_b,
        "nll_a": float(np.mean(nll_a)),
        "nll_b": float(np.mean(nll_b)),
        "nll_gain": mean_diff,
        "ppl_rel_pct": float(100.0 * (ppl_b - ppl_a) / max(1e-12, ppl_b)),
        "nll_ci95_mbb": [ci_lo, ci_hi],
        "rho1": rho1,
        "n_eff": n_eff,
        "wtl": f"{wins}/{ties}/{losses}",
        "p_wilcoxon_approx": p_wilc,
        "p_mbb": p_mbb,
        "sig": sig,
    }
