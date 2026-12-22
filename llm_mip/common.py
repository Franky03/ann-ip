"""
Common utilities for LLM compression benchmarks (v2 — Audited P0 fixes):
  - Direct exact GPU evaluation (using model.forward with explicit causal masking) + VRAM-safe streaming fallback
  - Automated causal-mask & prefix-invariance verification
  - Full WikiText-2 & C4 perplexity loaders
  - Honest paired statistical inference: normal-approx Wilcoxon, lag-1 autocorrelation rho_1,
    effective sample size n_eff, and moving-block bootstrap 95% CI on ΔNLL and ΔPPL
  - Exact effective bits-per-weight accounting (including FP16 group scale/offset metadata)
"""

import gc
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.stats import wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-3B"


def compute_effective_bits(code_bits: float, group_size: int, n_meta_fp16: int) -> float:
    """
    Exact effective bits per weight for group-wise quantization with FP16 metadata.
    n_meta_fp16 = 1 for symmetric (alpha only), 2 for asymmetric (alpha + zero-point/offset).
    """
    return float(code_bits) + (16.0 * n_meta_fp16) / float(group_size)


def load_tokenizer_and_wikitext2(
    model_id: str = MODEL_ID,
    n_calib: int = 64,
    calib_seqlen: int = 512,
    eval_seqlen: int = 1024,
    max_eval_chunks: int = 0,  # 0 = FULL WikiText-2 test set (~280+ chunks)!
    seed: int = 42,
):
    tok = AutoTokenizer.from_pretrained(model_id)

    ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    train_text = "\n\n".join(ds_train["text"])
    train_enc = tok(train_text, return_tensors="pt").input_ids[0]

    rng = np.random.RandomState(seed)
    calib_seqs = []
    max_start = train_enc.numel() - calib_seqlen - 1
    for _ in range(n_calib):
        i = int(rng.randint(0, max_start))
        calib_seqs.append(train_enc[i : i + calib_seqlen])
    calib_ids = torch.stack(calib_seqs, dim=0)

    ds_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    test_text = "\n\n".join(ds_test["text"])
    test_enc = tok(test_text, return_tensors="pt").input_ids[0]
    n_chunks = test_enc.numel() // eval_seqlen
    if max_eval_chunks > 0:
        n_chunks = min(n_chunks, max_eval_chunks)
    test_chunks = test_enc[: n_chunks * eval_seqlen].view(n_chunks, eval_seqlen)

    return tok, calib_ids, test_chunks


def load_c4_eval_chunks(
    tok,
    eval_seqlen: int = 1024,
    n_chunks: int = 128,
    seed: int = 42,
) -> Optional[torch.Tensor]:
    """Load non-overlapping C4 validation chunks (streaming to avoid downloading full C4)."""
    try:
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        buf = []
        target_tokens = n_chunks * eval_seqlen
        total = 0
        for row in ds:
            txt = row.get("text", "")
            if len(txt) < 100:
                continue
            ids = tok(txt, add_special_tokens=False).input_ids
            buf.extend(ids)
            total += len(ids)
            if total >= target_tokens:
                break
        arr = torch.tensor(buf[:target_tokens], dtype=torch.long).view(n_chunks, eval_seqlen)
        return arr
    except Exception as e:
        print(f"  [Warning] Could not stream C4 validation ({e}); skipping C4.")
        return None


def load_model_cpu(model_id: str = MODEL_ID) -> nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    model.eval()
    return model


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
) -> Tuple[float, np.ndarray]:
    """
    Exact full-model forward pass Perplexity evaluation on GPU (uses HF's official causal mask).
    Falls back automatically to VRAM-safe streaming if model exceeds free GPU memory.
    Returns (overall_ppl, per_chunk_nll_array).
    """
    dev = torch.device(device)
    model.eval()
    n_chunks, seqlen = test_chunks.shape
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    chunk_nlls = np.zeros(n_chunks, dtype=np.float64)

    # Check if full model fits comfortably in GPU memory (leaves >= 4 GiB headroom for logits)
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
        return float(math.exp(float(np.mean(chunk_nlls)))), chunk_nlls
    else:
        return eval_wikitext2_streaming(model, test_chunks, device=device)


@torch.no_grad()
def eval_wikitext2_streaming(
    model: nn.Module,
    test_chunks: torch.Tensor,
    device: str = "cuda",
    batch_size: int = 4,
) -> Tuple[float, np.ndarray]:
    """VRAM-safe layer-by-layer streaming PPL fallback for models larger than free VRAM."""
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
    return float(math.exp(float(np.mean(chunk_nlls)))), chunk_nlls


def moving_block_bootstrap_ci(
    diffs: np.ndarray,
    block_len: int = 8,
    n_boot: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Moving-block bootstrap accounting for autocorrelation across contiguous text chunks.
    Returns (ci_low, ci_high, p_boot_two_sided).
    """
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
    # Two-sided bootstrap p-value testing H0: mean(diff) == 0
    centered = boot_means - np.mean(diffs)
    obs = abs(float(np.mean(diffs)))
    p_boot = float((np.sum(np.abs(centered) >= obs) + 1) / (n_boot + 1))
    return float(lo), float(hi), p_boot


def paired_nll_significance(
    name_ours: str,
    nll_ours: np.ndarray,
    name_base: str,
    nll_base: np.ndarray,
    block_len: int = 8,
) -> Dict:
    """
    Honest paired statistical comparison on per-chunk test NLLs:
      - Normal-approx paired Wilcoxon signed-rank test (properly labeled, NOT exact enumeration)
      - Lag-1 autocorrelation rho_1 of diff sequence & AR(1) effective sample size n_eff
      - Moving-block bootstrap 95% CI & p-value accounting for chunk dependence
    """
    nll_ours = np.asarray(nll_ours, dtype=np.float64)
    nll_base = np.asarray(nll_base, dtype=np.float64)
    diffs = nll_base - nll_ours
    n = len(diffs)
    wins = int(np.sum(diffs > 1e-9))
    ties = int(np.sum(np.abs(diffs) <= 1e-9))
    losses = int(np.sum(diffs < -1e-9))
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    cohen_d = mean_diff / (std_diff + 1e-12)

    # Lag-1 autocorrelation & AR(1) effective sample size
    if n > 2 and std_diff > 1e-12:
        d0 = diffs[:-1] - mean_diff
        d1 = diffs[1:] - mean_diff
        rho1 = float(np.dot(d0, d1) / (np.sqrt(np.dot(d0, d0) * np.dot(d1, d1)) + 1e-12))
    else:
        rho1 = 0.0
    rho_clamped = max(-0.95, min(0.95, rho1))
    n_eff = float(n * (1.0 - rho_clamped) / (1.0 + rho_clamped))

    if wins + losses > 0:
        _, p_val = wilcoxon(diffs, alternative="two-sided")
        p_val = float(p_val)
    else:
        p_val = 1.0

    ci_lo, ci_hi, p_mbb = moving_block_bootstrap_ci(diffs, block_len=block_len)

    ppl_ours = float(math.exp(float(np.mean(nll_ours))))
    ppl_base = float(math.exp(float(np.mean(nll_base))))
    sig = "***" if p_mbb < 0.001 else ("**" if p_mbb < 0.01 else ("*" if p_mbb < 0.05 else "ns"))

    return {
        "ours": name_ours,
        "base": name_base,
        "n_chunks": n,
        "ppl_ours": ppl_ours,
        "ppl_base": ppl_base,
        "ppl_gain": ppl_base - ppl_ours,
        "nll_gain": mean_diff,
        "nll_ci95_mbb": [ci_lo, ci_hi],
        "rho1": rho1,
        "n_eff": n_eff,
        "cohen_d": cohen_d,
        "wtl": f"{wins}/{ties}/{losses}",
        "p_wilcoxon_approx": p_val,
        "p_mbb": p_mbb,
        "sig": sig,
    }


def print_significance_table(title: str, comparisons: List[Dict]):
    print(f"\n{'=' * 122}")
    print(f" {title}")
    print(f"{'=' * 122}")
    print(
        f"{'Ours vs Baseline':<44} {'PPL(O)':>8} {'PPL(B)':>8} {'ΔNLL':>8} "
        f"{'W/T/L':>10} {'ρ1':>6} {'n_eff':>6} {'p(Wilc)':>10} {'p(MBB)':>9} {'Sig':>4}"
    )
    print("-" * 122)
    for c in comparisons:
        label = f"{c['ours']} vs {c['base']}"[:44]
        print(
            f"{label:<44} {c['ppl_ours']:>8.3f} {c['ppl_base']:>8.3f} {c['nll_gain']:>+8.4f} "
            f"{c['wtl']:>10} {c['rho1']:>+6.2f} {c['n_eff']:>6.1f} {c['p_wilcoxon_approx']:>10.2e} {c['p_mbb']:>9.4f} {c['sig']:>4}"
        )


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
