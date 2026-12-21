"""
Common utilities for LLM compression benchmarks on Qwen2.5-3B (3.09B params):
  - VRAM-safe layer-by-layer calibration & WikiText-2 evaluation (<2 GB peak VRAM)
  - Exact paired Wilcoxon signed-rank test on per-chunk test NLLs
  - GPU latency & VRAM measurement for structured pruning
"""

import gc
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.stats import wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-3B"


def load_tokenizer_and_wikitext2(
    model_id: str = MODEL_ID,
    n_calib: int = 64,
    calib_seqlen: int = 512,
    eval_seqlen: int = 1024,
    max_eval_chunks: int = 128,
    seed: int = 42,
):
    tok = AutoTokenizer.from_pretrained(model_id)

    # Calibration set from WikiText-2 train (standard GPTQ / SparseGPT protocol)
    ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    train_text = "\n\n".join(ds_train["text"])
    train_enc = tok(train_text, return_tensors="pt").input_ids[0]

    rng = np.random.RandomState(seed)
    calib_seqs = []
    max_start = train_enc.numel() - calib_seqlen - 1
    for _ in range(n_calib):
        i = int(rng.randint(0, max_start))
        calib_seqs.append(train_enc[i : i + calib_seqlen])
    calib_ids = torch.stack(calib_seqs, dim=0)  # [n_calib, calib_seqlen]

    # Evaluation set from WikiText-2 test (non-overlapping chunks of eval_seqlen)
    ds_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    test_text = "\n\n".join(ds_test["text"])
    test_enc = tok(test_text, return_tensors="pt").input_ids[0]
    n_chunks = test_enc.numel() // eval_seqlen
    if max_eval_chunks > 0:
        n_chunks = min(n_chunks, max_eval_chunks)
    test_chunks = test_enc[: n_chunks * eval_seqlen].view(n_chunks, eval_seqlen)

    return tok, calib_ids, test_chunks


def load_model_cpu(model_id: str = MODEL_ID) -> nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    model.eval()
    return model


def run_decoder_layer(layer: nn.Module, h: torch.Tensor, pos_ids: torch.Tensor, cos_sin: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    b = h.shape[0]
    pos_b = pos_ids.expand(b, -1)
    cos_b = (cos_sin[0].expand(b, -1, -1), cos_sin[1].expand(b, -1, -1))
    out = layer(h, position_ids=pos_b, position_embeddings=cos_b)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def eval_wikitext2_streaming(
    model: nn.Module,
    test_chunks: torch.Tensor,
    device: str = "cuda",
    batch_size: int = 4,
) -> Tuple[float, np.ndarray]:
    """
    VRAM-safe streaming layer-by-layer WikiText-2 Perplexity evaluation.
    Peak GPU VRAM < 1.8 GB even for 3B-8B models.
    Returns (overall_ppl, per_chunk_nll_array).
    """
    model.eval()
    n_chunks, seqlen = test_chunks.shape
    dev = torch.device(device)

    # 1. Embeddings
    model.model.embed_tokens.to(dev)
    hidden = torch.empty((n_chunks, seqlen, model.config.hidden_size), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_chunks, batch_size):
        e = min(s + batch_size, n_chunks)
        h = model.model.embed_tokens(test_chunks[s:e].to(dev))
        hidden[s:e] = h.cpu()
    model.model.embed_tokens.to("cpu")

    # Precompute rotary position embeddings once
    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(hidden[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    # 2. Stream through Transformer layers
    for layer in model.model.layers:
        layer.to(dev)
        for s in range(0, n_chunks, batch_size):
            e = min(s + batch_size, n_chunks)
            h_in = hidden[s:e].to(dev)
            out = run_decoder_layer(layer, h_in, pos_ids, cos_sin)
            hidden[s:e] = out.cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()

    # 3. Final norm + lm_head -> exact per-chunk NLL (batch_size=1 here to keep 152k-vocab logits < 0.6 GB!)
    model.model.norm.to(dev)
    model.lm_head.to(dev)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    chunk_nlls = np.zeros(n_chunks, dtype=np.float64)

    for s in range(n_chunks):
        h = model.model.norm(hidden[s : s + 1].to(dev))
        logits = model.lm_head(h).float()  # [1, T, V] (~0.58 GB)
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

    overall_ppl = float(math.exp(float(np.mean(chunk_nlls))))
    return overall_ppl, chunk_nlls


@torch.no_grad()
def benchmark_gpu_latency(
    model: nn.Module,
    seqlen: int = 512,
    batch_size: int = 1,
    warmup: int = 5,
    iters: int = 20,
    device: str = "cuda",
) -> Tuple[float, float, float]:
    """
    Measure true end-to-end GPU prefill latency (ms), throughput (tokens/s), and peak VRAM (GB).
    """
    dev = torch.device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    model.to(dev)
    model.eval()

    x = torch.randint(0, model.config.vocab_size, (batch_size, seqlen), device=dev)
    for _ in range(warmup):
        _ = model(x, use_cache=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x, use_cache=False)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / iters

    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    tok_per_sec = (batch_size * seqlen) / elapsed
    model.to("cpu")
    torch.cuda.empty_cache()
    return elapsed * 1000.0, tok_per_sec, peak_gb


def paired_nll_significance(
    name_ours: str,
    nll_ours: np.ndarray,
    name_base: str,
    nll_base: np.ndarray,
) -> Dict:
    """
    Exact paired Wilcoxon signed-rank test on per-chunk WikiText-2 test NLLs.
    diff = nll_base - nll_ours > 0 means `ours` has lower NLL (better PPL).
    """
    diffs = nll_base - nll_ours
    wins = int(np.sum(diffs > 1e-9))
    ties = int(np.sum(np.abs(diffs) <= 1e-9))
    losses = int(np.sum(diffs < -1e-9))
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    cohen_d = mean_diff / (std_diff + 1e-12)

    if wins + losses > 0:
        stat, p_val = wilcoxon(diffs, alternative="two-sided")
        p_val = float(p_val)
    else:
        p_val = 1.0

    ppl_ours = float(math.exp(float(np.mean(nll_ours))))
    ppl_base = float(math.exp(float(np.mean(nll_base))))
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))

    return {
        "ours": name_ours,
        "base": name_base,
        "ppl_ours": ppl_ours,
        "ppl_base": ppl_base,
        "ppl_gain": ppl_base - ppl_ours,
        "nll_gain": mean_diff,
        "cohen_d": cohen_d,
        "wtl": f"{wins}/{ties}/{losses}",
        "p_wilcoxon": p_val,
        "sig": sig,
    }


def print_significance_table(title: str, comparisons: List[Dict]):
    print(f"\n{'=' * 105}")
    print(f" {title}")
    print(f"{'=' * 105}")
    print(
        f"{'Ours vs Baseline':<44} {'PPL(Ours)':>10} {'PPL(Base)':>10} {'ΔPPL':>9} "
        f"{'Cohen d':>8} {'W/T/L':>10} {'p(Wilc)':>11} {'Sig':>4}"
    )
    print("-" * 105)
    for c in comparisons:
        label = f"{c['ours']} vs {c['base']}"
        print(
            f"{label:<44} {c['ppl_ours']:>10.3f} {c['ppl_base']:>10.3f} {c['ppl_gain']:>+9.3f} "
            f"{c['cohen_d']:>+8.2f} {c['wtl']:>10} {c['p_wilcoxon']:>11.2e} {c['sig']:>4}"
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
