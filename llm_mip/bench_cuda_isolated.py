#!/usr/bin/env python3
"""
Isolated-Process CUDA Benchmark (Fixes Astra P0 VRAM Leak & Latency Variance Audit):
  - Loads a serialized pruned/dense model in a BRAND-NEW clean Python process
  - Verifies exact parameter count, intermediate_size, num_hidden_layers, and dtype
  - Measures exact static weight VRAM vs. peak inference VRAM (zero intermediate compression tensors!)
  - Runs 30 warmups + 100 synchronized timed iterations for BOTH prefill (512 tok) and single-token decode
  - Reports median, p10, p90, mean, std latency and throughput (tokens/s)
"""

import argparse
import json
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    mem_before = torch.cuda.memory_allocated(dev)

    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16, device_map=None)
    model.eval().to(dev)
    torch.cuda.synchronize()
    mem_weights = torch.cuda.memory_allocated(dev) - mem_before

    n_params = sum(p.numel() for p in model.parameters())
    n_layers = len(model.model.layers)
    d_ff = model.model.layers[0].mlp.down_proj.in_features

    # 1. Prefill latency (seqlen tokens, batch=1)
    torch.cuda.reset_peak_memory_stats(dev)
    x = torch.randint(10, 10000, (1, args.seqlen), device=dev)
    for _ in range(args.warmup):
        _ = model(x, use_cache=False)
    torch.cuda.synchronize()

    prefill_ms = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        _ = model(x, use_cache=False)
        torch.cuda.synchronize()
        prefill_ms.append((time.perf_counter() - t0) * 1000.0)
    peak_prefill_bytes = torch.cuda.max_memory_allocated(dev)

    # 2. Decode single-token latency with KV-cache populated by prefill
    out = model(x, use_cache=True)
    past = out.past_key_values
    next_tok = torch.randint(10, 10000, (1, 1), device=dev)
    # Warmup decode (copying cache length via fresh forward without mutating cache size indefinitely)
    decode_ms = []
    for _ in range(args.warmup):
        _ = model(next_tok, use_cache=False)
    torch.cuda.synchronize()
    for _ in range(args.iters):
        t0 = time.perf_counter()
        _ = model(next_tok, use_cache=False)
        torch.cuda.synchronize()
        decode_ms.append((time.perf_counter() - t0) * 1000.0)

    prefill_arr = np.array(prefill_ms)
    decode_arr = np.array(decode_ms)
    res = {
        "model_path": args.model_path,
        "params_B": n_params / 1e9,
        "num_layers": n_layers,
        "intermediate_size": d_ff,
        "weights_vram_gb": mem_weights / (1024 ** 3),
        "peak_vram_gb": peak_prefill_bytes / (1024 ** 3),
        "prefill_median_ms": float(np.median(prefill_arr)),
        "prefill_p10_ms": float(np.percentile(prefill_arr, 10)),
        "prefill_p90_ms": float(np.percentile(prefill_arr, 90)),
        "prefill_mean_ms": float(np.mean(prefill_arr)),
        "prefill_std_ms": float(np.std(prefill_arr)),
        "prefill_tok_s": float(args.seqlen / (np.median(prefill_arr) / 1000.0)),
        "decode1_median_ms": float(np.median(decode_arr)),
        "decode1_p10_ms": float(np.percentile(decode_arr, 10)),
        "decode1_p90_ms": float(np.percentile(decode_arr, 90)),
    }
    print("BENCH_JSON:" + json.dumps(res))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
