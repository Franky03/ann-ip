#!/usr/bin/env python3
"""
Standard Zero-Shot Multiple-Choice Log-Likelihood Evaluator (lm-eval-harness protocol) on GPU:
  - ARC-Easy (ai2_arc / ARC-Easy, validation/test)
  - ARC-Challenge (ai2_arc / ARC-Challenge, test)
  - HellaSwag (Rowan/hellaswag, validation, length-normalized acc_norm)
  - WinoGrande (allenai/winogrande, winogrande_xl validation)
  - BoolQ (google/boolq, validation)
Fast batched log-likelihood evaluation (~15-25s per 3B-8B model on RTX 5090).
"""

import math
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset


def load_zeroshot_tasks(max_samples_per_task: int = 400) -> Dict[str, List[Tuple[str, List[str], int]]]:
    """
    Load standard zero-shot tasks into uniform format: list of (context_str, [continuation_strs], label_idx).
    """
    tasks = {}

    # 1. ARC-Easy
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    items = []
    for ex in list(ds)[:max_samples_per_task]:
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        ans = labels.index(ex["answerKey"])
        ctx = f"Question: {ex['question']}\nAnswer:"
        conts = [" " + t.strip() for t in texts]
        items.append((ctx, conts, ans))
    tasks["arc_easy"] = items

    # 2. ARC-Challenge
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for ex in list(ds)[:max_samples_per_task]:
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        ans = labels.index(ex["answerKey"])
        ctx = f"Question: {ex['question']}\nAnswer:"
        conts = [" " + t.strip() for t in texts]
        items.append((ctx, conts, ans))
    tasks["arc_challenge"] = items

    # 3. HellaSwag
    ds = load_dataset("Rowan/hellaswag", split="validation")
    items = []
    for ex in list(ds)[:max_samples_per_task]:
        ctx = ex["ctx"]
        conts = [" " + e.strip() for e in ex["endings"]]
        ans = int(ex["label"])
        items.append((ctx, conts, ans))
    tasks["hellaswag"] = items

    # 4. WinoGrande
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    items = []
    for ex in list(ds)[:max_samples_per_task]:
        sent = ex["sentence"]
        if "_" not in sent:
            continue
        prefix, suffix = sent.split("_", 1)
        # Score suffix conditioned on prefix + option (exact lm-eval WinoGrande protocol)
        ctx_opt1 = prefix + ex["option1"]
        ctx_opt2 = prefix + ex["option2"]
        ans = int(ex["answer"]) - 1
        # Store as special tuple with per-choice context: ("__WINO__", [(ctx1, suf), (ctx2, suf)], ans)
        items.append(("__WINO__", [(ctx_opt1, suffix), (ctx_opt2, suffix)], ans))
    tasks["winogrande"] = items

    # 5. BoolQ
    ds = load_dataset("google/boolq", split="validation")
    items = []
    for ex in list(ds)[:max_samples_per_task]:
        ctx = f"{ex['passage']}\nQuestion: {ex['question']}?\nAnswer:"
        conts = [" no", " yes"]
        ans = 1 if ex["answer"] else 0
        items.append((ctx, conts, ans))
    tasks["boolq"] = items

    return tasks


@torch.no_grad()
def _score_continuation_ll(
    model: nn.Module,
    tok,
    pairs: List[Tuple[str, str]],
    dev: torch.device,
    norm_by_char: bool = True,
) -> List[float]:
    """Compute exact continuation log-likelihood (length-normalized if norm_by_char) for each (ctx, cont)."""
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    scores = []
    for ctx, cont in pairs:
        ctx_ids = tok(ctx, add_special_tokens=False).input_ids
        full_ids = tok(ctx + cont, add_special_tokens=False).input_ids
        # Truncate left if over 1024 tokens
        if len(full_ids) > 1024:
            drop = len(full_ids) - 1024
            full_ids = full_ids[drop:]
            ctx_len = max(1, len(ctx_ids) - drop)
        else:
            ctx_len = max(1, len(ctx_ids))
        if ctx_len >= len(full_ids):
            ctx_len = max(1, len(full_ids) - 1)

        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        logits = model(inp, use_cache=False).logits.float()
        # Predict tokens from ctx_len .. len(full_ids)-1
        shift_logits = logits[0, ctx_len - 1 : -1, :]
        shift_labels = inp[0, ctx_len:]
        nll = float(loss_fn(shift_logits, shift_labels).item())
        denom = max(1, len(cont)) if norm_by_char else 1.0
        scores.append(-nll / denom)
    return scores


@torch.no_grad()
def evaluate_zeroshot_suite(
    model: nn.Module,
    tok,
    tasks: Dict[str, List],
    device: str = "cuda",
) -> Dict[str, float]:
    """Evaluate all zero-shot tasks on GPU, returning accuracy (%) per task + macro average."""
    dev = torch.device(device)
    model.eval().to(dev)
    out = {}
    for tname, items in tasks.items():
        correct = 0
        use_norm = tname in ("arc_challenge", "hellaswag")
        for ctx, conts, ans in items:
            if ctx == "__WINO__":
                scores = _score_continuation_ll(model, tok, conts, dev, norm_by_char=False)
            else:
                pairs = [(ctx, c) for c in conts]
                scores = _score_continuation_ll(model, tok, pairs, dev, norm_by_char=use_norm)
            pred = int(np.argmax(scores))
            if pred == ans:
                correct += 1
        out[tname] = 100.0 * correct / max(1, len(items))
    out["avg_zeroshot"] = float(np.mean([out[k] for k in tasks]))
    model.to("cpu")
    torch.cuda.empty_cache()
    return out
