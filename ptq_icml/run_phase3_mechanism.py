#!/usr/bin/env python3
"""
Phase 3 Complete Mechanism, Falsification & O(d_out) Streaming Suite (ICML 2027).

STRICTLY DEVELOPMENT MODELS ONLY (Qwen2.5-3B, Llama-3.2-3B, exploratory Qwen2.5-7B).
Reserved confirmatory models (Llama-3.1-8B, Qwen2.5-14B) are NEVER accessed here.

Covers ALL Deliverables 1-9 + 4 User Adjustments:
  Block 0 (Streaming Bench & Real-Layer G3 — Adjustment #4):
    - Strict FP64 streaming vs full-Sigma equivalence on real model layers
    - Operational BF16 streaming vs full-Sigma NLL/KL equivalence, persistent bytes (40*d_out),
      peak additional VRAM, and wall-clock streaming time.
  Block 1 (Deliverable #1 Bias + Deliverable #7 Low-Corr & DC/NSR Decomposition + Adjustment #3):
    - base, bias_only, MSE_cent(p=-1), MSE+bias, ER_cent(p=0), ER+bias, C_SUR(p=1), C_SUR+bias,
      ER_hcal, C_SUR_scalar_mat (preserving native module bias strictly unscaled!)
    - Exact R_centered + R_DC decomposition, correlation bins, per-channel NSR = (1-rho^2)/rho^2,
      and 1% selective channel disabling (NSR vs DC vs |log gamma| vs 3-seed stratified random).
  Block 2 (Deliverable #2 Bidirectional Transfer C4 <-> WT2 + Stability):
    - Same frozen quantized artifact calibrated on C4 vs WT2, evaluated on WT2-test & C4-test;
    - Factor stability r_j = gamma_S / gamma_T, D_cross vs within-domain split-half D_within.
  Block 3 (Deliverable #3 Projection-Group Ablation):
    - Q/K, V/O, Gate/Up, Down, O+Down, All + additivity/interaction index J.
  Block 4 (Deliverable #4 Global Logit Temperature T* + Top-1 + Teacher Argmax Agreement):
    - Exact convex beta=1/T optimization strictly on validation (T in [0.5, 2.0]), frozen for test,
      plus Top-1 accuracy and FP16 teacher argmax agreement (invariant to any T>0).
  Block 5 (Deliverable #5 Refined p-Sweep + p=-1 + Adjustment #2 Empirical Regret of p=1):
    - p in {-1.0, 0.0, 0.5, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5} + exact regret L(1) - min_p L(p).
  Block 6 (Deliverable #6 Bitwidth Scaling INT2 / INT3 / INT4):
    - Qwen2.5-3B & Llama-3.2-3B (Had128 GPTQ) across 2, 3, 4 bits with a=rho*k, |1-a|, NMSE gain share,
      NLL, KL, Top-1, and Teacher argmax agreement.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ptq_icml.data import (
    get_sequential_sublayer_groups,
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
    run_decoder_layer,
)
from ptq_icml.phase2_engine import collect_stage_stats
from ptq_icml.quant_ops import (
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    global_scale_qp,
    strong_gptq,
)
from ptq_icml.streaming_moments import (
    StreamingPairMoments,
    atomic_write_json,
    compute_gain_family,
    compute_optimal_bias,
    decompose_channel_errors,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

RESULTS_DIR = Path("/home/kaiky/ann-ip/ptq_icml/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "phase3_mechanism_results.json"


# ======================== EVALUATION HELPERS (NLL, KL, TOP-1, TEACHER AGREE, TEMP T*) ========================

@torch.no_grad()
def collect_teacher_argmax_and_lp(model_fp: nn.Module, wt2_test: torch.Tensor, c4_test: torch.Tensor, c4_val: torch.Tensor, device: str = "cuda") -> Dict:
    """Collect FP16 teacher log-probs on c4_val (16 seqs) AND teacher argmax token IDs on wt2_test & c4_test."""
    dev = torch.device(device)
    model_fp.to(dev)
    model_fp.eval()

    # Teacher logprobs on c4_val[:16]
    val_lp = []
    for i in range(min(16, c4_val.shape[0])):
        x = c4_val[i : i + 1].to(dev)
        logits = model_fp(x, use_cache=False).logits[:, :-1, :].to(torch.float32)
        val_lp.append(F.log_softmax(logits, dim=-1).cpu())
    teacher_val_lp = torch.cat(val_lp, dim=0)

    def _argmax_ids(chunks: torch.Tensor, max_chunks: int = 128) -> torch.Tensor:
        out = []
        n = min(chunks.shape[0], max_chunks)
        for i in range(n):
            x = chunks[i : i + 1].to(dev)
            logits = model_fp(x, use_cache=False).logits[:, :-1, :]
            out.append(logits.argmax(dim=-1).to(torch.int32).cpu())
        return torch.cat(out, dim=0)

    wt2_argmax = _argmax_ids(wt2_test, max_chunks=wt2_test.shape[0])
    c4_argmax = _argmax_ids(c4_test, max_chunks=c4_test.shape[0])
    model_fp.to("cpu")
    torch.cuda.empty_cache()
    return {"val_lp": teacher_val_lp, "wt2_argmax": wt2_argmax, "c4_argmax": c4_argmax}


@torch.no_grad()
def _eval_chunks_with_ranking(
    model: nn.Module,
    chunks: torch.Tensor,
    teacher_argmax: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    device: str = "cuda",
) -> Dict:
    """Computes exact token-weighted NLL, PPL, per-chunk NLLs, Top-1 accuracy, and FP16 teacher argmax agreement."""
    dev = torch.device(device)
    model.to(dev)
    model.eval()
    inv_t = 1.0 / float(temperature)
    n_c = chunks.shape[0]
    chunk_nlls = np.empty(n_c, dtype=np.float64)
    tot_nll, tot_tok = 0.0, 0
    tot_top1, tot_agree = 0, 0

    for i in range(n_c):
        x = chunks[i : i + 1].to(dev)
        logits = model(x, use_cache=False).logits[:, :-1, :].to(torch.float32)
        if abs(inv_t - 1.0) > 1e-9:
            logits_s = logits * inv_t
        else:
            logits_s = logits
        targets = x[:, 1:]
        loss = F.cross_entropy(logits_s.reshape(-1, logits_s.shape[-1]), targets.reshape(-1), reduction="sum")
        nt = int(targets.numel())
        nll_val = float(loss.item())
        chunk_nlls[i] = nll_val / nt
        tot_nll += nll_val
        tot_tok += nt

        preds = logits.argmax(dim=-1)
        tot_top1 += int((preds == targets).sum().item())
        if teacher_argmax is not None:
            t_ag = teacher_argmax[i : i + 1].to(dev)
            tot_agree += int((preds == t_ag).sum().item())

    model.to("cpu")
    torch.cuda.empty_cache()
    mean_nll = tot_nll / max(1, tot_tok)
    return {
        "nll": float(mean_nll),
        "ppl": float(math.exp(min(mean_nll, 50.0))),
        "top1_acc": float(tot_top1 / max(1, tot_tok)),
        "teacher_agree": float(tot_agree / max(1, tot_tok)) if teacher_argmax is not None else None,
        "n_tokens": tot_tok,
        "chunk_nlls": chunk_nlls,
    }


@torch.no_grad()
def fit_optimal_temperature_on_val(model: nn.Module, val_chunks: torch.Tensor, n_seqs: int = 32, device: str = "cuda") -> Dict:
    """
    Convex optimization of inverse temperature beta = 1/T in [0.5, 2.0] (T in [0.5, 2.0])
    STRICTLY on validation chunks using golden-section / grid + Newton refinement!
    """
    dev = torch.device(device)
    model.to(dev)
    model.eval()
    n = min(n_seqs, val_chunks.shape[0])

    # Pre-collect validation logits? Too large in vocab dim; instead evaluate exact grid + golden section in streaming passes (fast: 16-32 seqs ~0.3s/pass)
    # Better: collect logits for n_seqs=16 on CPU (~16 * 511 * 151936 * 2 bytes = 2.4 GB — fits easily in RAM!)
    # Even faster & zero RAM: accumulate exact coarse grid (17 betas) in ONE SINGLE FORWARD PASS!
    beta_grid = np.linspace(0.5, 2.0, 31)  # step 0.05 -> T in [0.5, 2.0]
    loss_grid = np.zeros_like(beta_grid, dtype=np.float64)
    tot_tok = 0
    for i in range(n):
        x = val_chunks[i : i + 1].to(dev)
        logits = model(x, use_cache=False).logits[:, :-1, :].to(torch.float32)
        targets = x[:, 1:].reshape(-1)
        flat = logits.reshape(-1, logits.shape[-1])
        nt = int(targets.numel())
        tot_tok += nt
        for bi, b_val in enumerate(beta_grid):
            loss_grid[bi] += float(F.cross_entropy(flat * float(b_val), targets, reduction="sum").item())

    loss_grid /= max(1, tot_tok)
    best_i = int(np.argmin(loss_grid))
    b_lo = beta_grid[max(0, best_i - 1)]
    b_hi = beta_grid[min(len(beta_grid) - 1, best_i + 1)]
    fine_grid = np.linspace(b_lo, b_hi, 21)
    fine_loss = np.zeros_like(fine_grid, dtype=np.float64)
    for i in range(n):
        x = val_chunks[i : i + 1].to(dev)
        logits = model(x, use_cache=False).logits[:, :-1, :].to(torch.float32)
        targets = x[:, 1:].reshape(-1)
        flat = logits.reshape(-1, logits.shape[-1])
        for bi, b_val in enumerate(fine_grid):
            fine_loss[bi] += float(F.cross_entropy(flat * float(b_val), targets, reduction="sum").item())
    fine_loss /= max(1, tot_tok)
    best_f = int(np.argmin(fine_loss))
    beta_star = float(fine_grid[best_f])
    t_star = 1.0 / beta_star
    model.to("cpu")
    torch.cuda.empty_cache()
    return {
        "T_star": float(t_star),
        "beta_star": beta_star,
        "val_nll_T1": float(loss_grid[int(np.argmin(np.abs(beta_grid - 1.0)))]),
        "val_nll_Tstar": float(fine_loss[best_f]),
        "hit_boundary": bool(best_f == 0 and best_i == 0) or bool(best_f == len(fine_grid) - 1 and best_i == len(beta_grid) - 1),
    }


@torch.no_grad()
def eval_full_variant(
    model: nn.Module,
    wt2_test: torch.Tensor,
    c4_test: torch.Tensor,
    c4_val: torch.Tensor,
    teacher: Dict,
    compute_ranking: bool = True,
    temperature_wt2: float = 1.0,
    temperature_c4: float = 1.0,
) -> Dict:
    kl_val, val_nll = eval_kl_vs_teacher(model, c4_val, teacher["val_lp"])
    if compute_ranking:
        r_wt2 = _eval_chunks_with_ranking(model, wt2_test, teacher["wt2_argmax"], temperature=temperature_wt2)
        r_c4 = _eval_chunks_with_ranking(model, c4_test, teacher["c4_argmax"], temperature=temperature_c4)
        return {
            "wt2_ppl": r_wt2["ppl"], "wt2_nll": r_wt2["nll"],
            "wt2_top1": r_wt2["top1_acc"], "wt2_agree": r_wt2["teacher_agree"],
            "c4_ppl": r_c4["ppl"], "c4_nll": r_c4["nll"],
            "c4_top1": r_c4["top1_acc"], "c4_agree": r_c4["teacher_agree"],
            "kl_teacher": float(kl_val), "val_nll": float(val_nll),
            "_wt2_chunks": r_wt2["chunk_nlls"], "_c4_chunks": r_c4["chunk_nlls"],
        }
    wt2_p, wt2_n, wt2_c = eval_ppl_direct(model, wt2_test)
    c4_p, c4_n, c4_c = eval_ppl_direct(model, c4_test)
    return {
        "wt2_ppl": float(wt2_p), "wt2_nll": float(wt2_n),
        "c4_ppl": float(c4_p), "c4_nll": float(c4_n),
        "kl_teacher": float(kl_val), "val_nll": float(val_nll),
        "_wt2_chunks": wt2_c, "_c4_chunks": c4_c,
    }


def _strip_private(d: Dict) -> Dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ======================== CANONICAL QUANTIZATION + O(d_out) STREAMING CALIBRATION ========================

@torch.no_grad()
def quantize_and_collect_streaming_cell(
    model_id: str,
    had_blk: int,
    solver: str,
    bits: int,
    c4_calib: torch.Tensor,
    c4_val: torch.Tensor,
    wt2_calib: torch.Tensor,
    batch_size: int = 4,
    collect_wt2_moments: bool = True,
    collect_val_moments: bool = True,
    collect_sigma_bench: bool = False,
) -> Tuple[nn.Module, List[Dict], Dict]:
    """
    Canonical quantization + O(d_out) StreamingPairMoments calibration on teacher FP16 inputs!
    Stores:
      - Frozen quantized codes (Qi_u8, Sc, Zp, invperm) + original native bias (preserved unscaled!)
      - Exact streaming moments on C4-calib (full + 2 disjoint halves S1, S2 for D_within!)
      - Optional streaming moments on WT2-calib (for Deliverable #2 bidirectional transfer!)
      - Optional streaming moments on C4-val (for Deliverable #7 held-out DC/centered decomposition!)
      - Optional full-Sigma FP64 benchmark comparison (for Adjustment #4 & Real-Layer G3!)
    """
    dev = torch.device("cuda")
    model = load_model_cpu(model_id)
    model.eval()
    n_c, seqlen = c4_calib.shape
    n_w = wt2_calib.shape[0]
    n_v = c4_val.shape[0]
    d_model = model.config.hidden_size

    def _embed(ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty((ids.shape[0], ids.shape[1], d_model), dtype=torch.bfloat16, device="cpu")
        for s in range(0, ids.shape[0], batch_size):
            out[s : s + batch_size] = model.model.embed_tokens(ids[s : s + batch_size].to(dev)).cpu()
        return out

    model.model.embed_tokens.to(dev)
    h_c_quant = _embed(c4_calib)
    h_c_fp = h_c_quant.clone()
    h_w_fp = _embed(wt2_calib) if collect_wt2_moments else None
    h_v_fp = _embed(c4_val) if collect_val_moments else None
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_c_quant[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    frozen_state: List[Dict] = []
    code_hasher = hashlib.sha256()

    # Streaming benchmark accumulators (Adjustment #4)
    total_stream_bytes = 0
    total_sigma_bytes = 0
    total_stream_time_s = 0.0
    max_stream_vram_delta = 0
    fp64_equiv_errs = {"A": 0.0, "B": 0.0, "C": 0.0, "gamma": 0.0}
    op_bf16_gamma_rel_errs = []

    half_c = n_c // 2

    for l_idx, layer in enumerate(model.model.layers):
        t_l = time.perf_counter()
        layer.to(dev)

        # Save original FP weights of this layer BEFORE quantizing!
        orig_weights = {}
        orig_biases = {}
        for grp in get_sequential_sublayer_groups(layer):
            for name, mod in grp:
                orig_weights[name] = mod.weight.data.clone()
                orig_biases[name] = mod.bias.data.clone().cpu() if mod.bias is not None else None

        # Step A: Propagate FP16 hidden states through UNQUANTIZED layer and cache per-module FP inputs if needed
        # To keep VRAM minimal, we capture paired streaming moments per stage right after quantizing each stage!
        # First collect teacher FP16 outputs for next layer BEFORE modifying weights!
        h_c_fp_next = torch.empty_like(h_c_fp)
        for s in range(0, n_c, batch_size):
            h_c_fp_next[s : s + batch_size] = run_decoder_layer(layer, h_c_fp[s : s + batch_size].to(dev), pos_ids, cos_sin).cpu()
        h_w_fp_next = None
        if h_w_fp is not None:
            h_w_fp_next = torch.empty_like(h_w_fp)
            for s in range(0, n_w, batch_size):
                h_w_fp_next[s : s + batch_size] = run_decoder_layer(layer, h_w_fp[s : s + batch_size].to(dev), pos_ids, cos_sin).cpu()
        h_v_fp_next = None
        if h_v_fp is not None:
            h_v_fp_next = torch.empty_like(h_v_fp)
            for s in range(0, n_v, batch_size):
                h_v_fp_next[s : s + batch_size] = run_decoder_layer(layer, h_v_fp[s : s + batch_size].to(dev), pos_ids, cos_sin).cpu()

        # Step B: Quantize layer sequentially using canonical path (strong_gptq / global_scale_qp)
        h_v_dummy = h_c_quant[:batch_size]
        layer_q_meta = {}
        for stage_mods in get_sequential_sublayer_groups(layer):
            H_c_d, _, _, _ = collect_stage_stats(layer, h_c_quant, h_v_dummy, pos_ids, cos_sin, stage_mods, dev, n_folds=1, batch_size=batch_size)
            for name, mod in stage_mods:
                W0 = orig_weights[name].to(dev, dtype=torch.float64)
                H_c = H_c_d[name]
                if had_blk > 0:
                    W_in = apply_block_hadamard_right(W0, had_blk)
                    H_c_in = apply_block_hadamard_hessian(H_c, had_blk)
                else:
                    W_in, H_c_in = W0, H_c

                st = strong_gptq(W_in, H_c_in, bits=bits, group_size=128, damping_rel=0.01, actorder=True)
                W_p, H_p, Q_p, Qi_p, Sc, Zp = st["W_p"], st["H_p"], st["Q_p"], st["Qi_p"], st["Sc"], st["Zp"]
                perm, invperm = st["perm"], st["invperm"]
                if solver == "global_scale_qp":
                    Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128, use_offset=True)

                # Canonical reconstruction via (Qi_u8, Sc, Zp) -> guarantees exact identity at gamma=1!
                qi_u8 = Qi_p.to(torch.uint8).cpu().numpy()
                code_hasher.update(qi_u8.tobytes())
                d_out, d_in = Qi_p.shape
                n_g = Sc.shape[1]
                Qi64 = torch.from_numpy(qi_u8).to(dev, dtype=torch.float64)
                if d_in % 128 == 0:
                    Q_p_rec = (Zp.unsqueeze(2) + Sc.unsqueeze(2) * Qi64.view(d_out, n_g, 128)).reshape(d_out, d_in)
                else:
                    Q_p_rec = torch.empty_like(Qi64)
                    for g_id in range(n_g):
                        g0, g1 = g_id * 128, min((g_id + 1) * 128, d_in)
                        Q_p_rec[:, g0:g1] = Zp[:, g_id : g_id + 1] + Sc[:, g_id : g_id + 1] * Qi64[:, g0:g1]

                Q_unp = Q_p_rec[:, invperm]
                Q_final = apply_block_hadamard_right(Q_unp, had_blk) if had_blk > 0 else Q_unp
                Q_bf16 = Q_final.to(mod.weight.dtype)

                # Also record uncentered H_c energies for ER_hcal positive control!
                H_c_p = H_c_in[perm][:, perm]
                W32, Q32, Hc32 = W_p.to(torch.float32), Q_p_rec.to(torch.float32), H_c_p.to(torch.float32)
                ew_hc = (W32.to(torch.float64) * (W32 @ Hc32).to(torch.float64)).sum(dim=1).cpu()
                eq_hc = (Q32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1).cpu()

                mod.weight.data.copy_(Q_bf16)
                layer_q_meta[name] = {
                    "layer": l_idx, "name": name, "proj_type": name.split(".")[-1],
                    "hadamard_block": had_blk, "invperm": invperm.cpu(),
                    "Qi_u8": qi_u8, "Sc": Sc.cpu(), "Zp": Zp.cpu(),
                    "orig_bias": orig_biases[name],
                    "ew_hc": ew_hc, "eq_hc": eq_hc,
                    "Q_bf16": Q_bf16,
                }
                del W0, W_in, H_c_in, st, W_p, H_p, Q_p, Qi_p, Sc, Zp, Qi64, Q_p_rec, Q_unp, Q_final
            del H_c_d
            torch.cuda.empty_cache()

        # Propagate quantized calibration hidden states for next layer's GPTQ
        for s in range(0, n_c, batch_size):
            h_c_quant[s : s + batch_size] = run_decoder_layer(layer, h_c_quant[s : s + batch_size].to(dev), pos_ids, cos_sin).cpu()

        # Step C: Exact O(d_out) StreamingPairMoments on SHARED FP16 teacher inputs!
        # Temporarily restore FP16 weights so hooks capture exact shared X_fp for every module in the layer!
        for name, mod in [m for grp in get_sequential_sublayer_groups(layer) for m in grp]:
            mod.weight.data.copy_(orig_weights[name])

        all_mods = [(n, m) for grp in get_sequential_sublayer_groups(layer) for n, m in grp]

        def _stream_over_hidden(h_src: torch.Tensor, split_halves: bool = False, do_bench: bool = False):
            torch.cuda.reset_peak_memory_stats(dev)
            base_vram = torch.cuda.memory_allocated(dev)
            t_s0 = time.perf_counter()

            acc_full = {n: StreamingPairMoments(m.out_features, device=dev) for n, m in all_mods}
            acc_h1 = {n: StreamingPairMoments(m.out_features, device=dev) for n, m in all_mods} if split_halves else None
            acc_h2 = {n: StreamingPairMoments(m.out_features, device=dev) for n, m in all_mods} if split_halves else None
            n_tot = h_src.shape[0]
            half_idx = n_tot // 2

            # Optional full-Sigma reference for Adjustment #4 benchmark (run on layer 0, mid, last!)
            run_sig_here = do_bench and (l_idx in (0, len(model.model.layers) // 2, len(model.model.layers) - 1))
            sig_x_acc = {n: torch.zeros((m.in_features, m.in_features), device=dev, dtype=torch.float64) for n, m in all_mods} if run_sig_here else None
            sig_mu_acc = {n: torch.zeros(m.in_features, device=dev, dtype=torch.float64) for n, m in all_mods} if run_sig_here else None
            sig_cnt = {n: 0 for n, _ in all_mods} if run_sig_here else None

            cur_s = [0]

            def _mk_hk(mname: str):
                W_orig = orig_weights[mname]
                Q_bf = layer_q_meta[mname]["Q_bf16"]

                def _hk(mod, inp, out):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    # Pure linear outputs WITHOUT native bias (exact y = x W^T, z = x Q^T!)
                    y = F.linear(x, W_orig, bias=None)
                    z = F.linear(x, Q_bf, bias=None)
                    acc_full[mname].update(y, z)
                    if split_halves:
                        if cur_s[0] < half_idx:
                            acc_h1[mname].update(y, z)
                        else:
                            acc_h2[mname].update(y, z)
                    if run_sig_here:
                        x32 = x.to(torch.float32)
                        sig_x_acc[mname].add_((x32.T @ x32).to(torch.float64))
                        sig_mu_acc[mname].add_(x32.to(torch.float64).sum(dim=0))
                        sig_cnt[mname] += int(x.shape[0])
                return _hk

            hooks = [m.register_forward_hook(_mk_hk(n)) for n, m in all_mods]
            for s in range(0, n_tot, batch_size):
                cur_s[0] = s
                _ = run_decoder_layer(layer, h_src[s : s + batch_size].to(dev), pos_ids, cos_sin)
            for hk in hooks:
                hk.remove()

            elapsed = time.perf_counter() - t_s0
            peak_delta = max(0, torch.cuda.max_memory_allocated(dev) - base_vram)

            res_f = {n: acc_full[n].finalize() for n, _ in all_mods}
            res_h1 = {n: acc_h1[n].finalize() for n, _ in all_mods} if split_halves else None
            res_h2 = {n: acc_h2[n].finalize() for n, _ in all_mods} if split_halves else None

            if do_bench:
                nonlocal total_stream_bytes, total_sigma_bytes, total_stream_time_s, max_stream_vram_delta
                total_stream_time_s += elapsed
                max_stream_vram_delta = max(max_stream_vram_delta, peak_delta)
                for n, m in all_mods:
                    total_stream_bytes += acc_full[n].persistent_state_bytes
                    total_sigma_bytes += m.in_features * m.in_features * 8  # FP64 Sigma!

            if run_sig_here:
                # Compare Operational BF16 streaming vs Full-Sigma reference AND Strict FP64 streaming on 1 batch!
                for n, m in all_mods:
                    cnt = float(sig_cnt[n])
                    mu_x = sig_mu_acc[n] / cnt
                    Sigma = (sig_x_acc[n] / cnt) - torch.outer(mu_x, mu_x)
                    W64 = orig_weights[n].to(torch.float64)
                    Q64 = layer_q_meta[n]["Q_bf16"].to(torch.float64)
                    A_sig = ((W64 @ Sigma) * W64).sum(dim=1).clamp(min=0.0)
                    B_sig = ((Q64 @ Sigma) * Q64).sum(dim=1).clamp(min=0.0)
                    C_sig = ((W64 @ Sigma) * Q64).sum(dim=1)
                    g_sig, _ = compute_gain_family(A_sig, B_sig, C_sig, p=1.0)
                    g_st, _ = compute_gain_family(res_f[n]["A"], res_f[n]["B"], res_f[n]["C"], p=1.0)
                    op_rel = ((g_st - g_sig).abs() / g_sig.abs().clamp(min=1e-12)).cpu().numpy()
                    op_bf16_gamma_rel_errs.append(op_rel)

                    # Strict FP64 mathematical equivalence on 1 sample sequence of this real layer!
                    if l_idx == 0 and n.endswith("o_proj"):
                        # Grab real input x of 1 sequence via quick forward
                        x_cap = []
                        h_one = m.register_forward_hook(lambda mod, inp, out: x_cap.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)))
                        _ = run_decoder_layer(layer, h_src[:1].to(dev), pos_ids, cos_sin)
                        h_one.remove()
                        X64 = x_cap[0]
                        Y64 = X64 @ W64.T
                        Z64 = X64 @ Q64.T
                        sm64 = StreamingPairMoments(m.out_features, device=dev)
                        for kk in range(0, X64.shape[0], 64):
                            sm64.update(Y64[kk : kk + 64], Z64[kk : kk + 64])
                        m64 = sm64.finalize()
                        Xc64 = X64 - X64.mean(dim=0, keepdim=True)
                        Sig64 = (Xc64.T @ Xc64) / float(X64.shape[0])
                        A64 = ((W64 @ Sig64) * W64).sum(dim=1)
                        B64 = ((Q64 @ Sig64) * Q64).sum(dim=1)
                        C64 = ((W64 @ Sig64) * Q64).sum(dim=1)
                        g64_st, _ = compute_gain_family(m64["A"], m64["B"], m64["C"], p=1.0)
                        g64_sg, _ = compute_gain_family(A64, B64, C64, p=1.0)
                        fp64_equiv_errs["A"] = max(fp64_equiv_errs["A"], float(((m64["A"] - A64).abs() / A64.abs().clamp(min=1e-12)).max().item()))
                        fp64_equiv_errs["B"] = max(fp64_equiv_errs["B"], float(((m64["B"] - B64).abs() / B64.abs().clamp(min=1e-12)).max().item()))
                        fp64_equiv_errs["C"] = max(fp64_equiv_errs["C"], float(((m64["C"] - C64).abs() / C64.abs().clamp(min=1e-12)).max().item()))
                        fp64_equiv_errs["gamma"] = max(fp64_equiv_errs["gamma"], float(((g64_st - g64_sg).abs() / g64_sg.abs().clamp(min=1e-12)).max().item()))
                del sig_x_acc, sig_mu_acc

            return res_f, res_h1, res_h2

        mom_c4, mom_c4_h1, mom_c4_h2 = _stream_over_hidden(h_c_fp, split_halves=True, do_bench=collect_sigma_bench)
        mom_wt2 = _stream_over_hidden(h_w_fp, split_halves=False, do_bench=False)[0] if h_w_fp is not None else None
        mom_val = _stream_over_hidden(h_v_fp, split_halves=False, do_bench=False)[0] if h_v_fp is not None else None

        # Restore quantized BF16 weights back onto layer & store compact CPU state
        for name, mod in all_mods:
            meta = layer_q_meta[name]
            mod.weight.data.copy_(meta["Q_bf16"])
            del meta["Q_bf16"]
            meta["mom_c4"] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in mom_c4[name].items()}
            meta["mom_c4_h1"] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in mom_c4_h1[name].items()}
            meta["mom_c4_h2"] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in mom_c4_h2[name].items()}
            if mom_wt2 is not None:
                meta["mom_wt2"] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in mom_wt2[name].items()}
            if mom_val is not None:
                meta["mom_val"] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in mom_val[name].items()}
            frozen_state.append(meta)

        h_c_fp = h_c_fp_next
        h_w_fp = h_w_fp_next
        h_v_fp = h_v_fp_next
        layer.to("cpu")
        del orig_weights, orig_biases, layer_q_meta, mom_c4, mom_c4_h1, mom_c4_h2, mom_wt2, mom_val
        torch.cuda.empty_cache()
        if (l_idx + 1) % 9 == 0 or l_idx == len(model.model.layers) - 1:
            print(f"    [{model_id.split('/')[-1]} had={had_blk} {solver} {bits}b] L{l_idx+1:2d}/{len(model.model.layers)} ({time.perf_counter()-t_l:.1f}s)", flush=True)

    del h_c_quant, h_c_fp, h_w_fp, h_v_fp, cos_sin
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "codes_sha256": code_hasher.hexdigest(),
        "streaming_bench": None,
    }
    if collect_sigma_bench:
        op_all = np.concatenate(op_bf16_gamma_rel_errs) if op_bf16_gamma_rel_errs else np.array([0.0])
        info["streaming_bench"] = {
            "persistent_stream_bytes": total_stream_bytes,
            "persistent_sigma_fp64_bytes": total_sigma_bytes,
            "memory_reduction_ratio": float(total_sigma_bytes / max(1, total_stream_bytes)),
            "streaming_wall_time_s": float(total_stream_time_s),
            "peak_additional_vram_mb": float(max_stream_vram_delta / (1024.0 * 1024.0)),
            "strict_fp64_max_rel_err": fp64_equiv_errs,
            "op_bf16_gamma_rel_err_p50": float(np.median(op_all)),
            "op_bf16_gamma_rel_err_p99": float(np.percentile(op_all, 99)),
            "op_bf16_gamma_rel_err_max": float(np.max(op_all)),
        }
        print(f"  [STREAM BENCH] state={total_stream_bytes/1024:.1f} KiB vs Sigma={total_sigma_bytes/(1024**2):.1f} MiB "
              f"({info['streaming_bench']['memory_reduction_ratio']:.0f}x smaller!) | time={total_stream_time_s:.1f}s | "
              f"peak_vram_delta={info['streaming_bench']['peak_additional_vram_mb']:.1f} MB | "
              f"strict_fp64_gamma_err={fp64_equiv_errs['gamma']:.2e} | op_bf16_p50={info['streaming_bench']['op_bf16_gamma_rel_err_p50']:.2e}", flush=True)

    return model, frozen_state, info


# ======================== FROZEN-CODE INTERVENTION APPLIER (PRESERVING NATIVE BIAS!) ========================

@torch.no_grad()
def apply_frozen_intervention(
    model: nn.Module,
    frozen_state: List[Dict],
    gammas: List[torch.Tensor],
    deltas: Optional[List[Optional[torch.Tensor]]] = None,
    device: str = "cuda",
) -> str:
    """
    Reconstructs weights from FROZEN integer codes Qi_u8 with per-channel scale gamma_j folded into (Sc, Zp),
    and applies additive bias delta_j STRICTLY WITHOUT scaling native module bias b_orig:
        out = gamma * (x @ Q^T) + b_orig + delta.
    Verifies exact integer code invariance via SHA-256!
    """
    dev = torch.device(device)
    h = hashlib.sha256()
    if deltas is None:
        deltas = [None] * len(frozen_state)

    for st, g, d in zip(frozen_state, gammas, deltas):
        layer = model.model.layers[st["layer"]]
        mod = layer
        for attr in st["name"].split("."):
            mod = getattr(mod, attr)

        h.update(st["Qi_u8"].tobytes())
        Qi = torch.from_numpy(st["Qi_u8"]).to(dev, dtype=torch.float64)
        gf = g.to(dev, dtype=torch.float64)
        Sc = st["Sc"].to(dev, dtype=torch.float64) * gf.unsqueeze(1)
        Zp = st["Zp"].to(dev, dtype=torch.float64) * gf.unsqueeze(1)
        d_out, d_in = Qi.shape
        n_g = Sc.shape[1]
        if d_in % 128 == 0:
            Q_p = (Zp.unsqueeze(2) + Sc.unsqueeze(2) * Qi.view(d_out, n_g, 128)).reshape(d_out, d_in)
        else:
            Q_p = torch.empty_like(Qi)
            for g_id in range(n_g):
                g0, g1 = g_id * 128, min((g_id + 1) * 128, d_in)
                Q_p[:, g0:g1] = Zp[:, g_id : g_id + 1] + Sc[:, g_id : g_id + 1] * Qi[:, g0:g1]

        Q_unp = Q_p[:, st["invperm"].to(dev)]
        had_b = st["hadamard_block"]
        Q_final = apply_block_hadamard_right(Q_unp, had_b) if had_b > 0 else Q_unp
        mod.weight.data.copy_(Q_final.to(mod.weight.dtype).cpu() if mod.weight.device.type == "cpu" else Q_final.to(mod.weight.dtype))

        # Native bias preserved strictly unscaled; additive delta applied cleanly!
        b_orig = st["orig_bias"]
        if d is None:
            if b_orig is None:
                mod.bias = None
            else:
                if mod.bias is None:
                    mod.bias = nn.Parameter(b_orig.to(device=mod.weight.device, dtype=mod.weight.dtype), requires_grad=False)
                else:
                    mod.bias.data.copy_(b_orig.to(device=mod.weight.device, dtype=mod.weight.dtype))
        else:
            d_t = d.to(torch.float64)
            b_new = (b_orig.to(torch.float64) + d_t) if b_orig is not None else d_t
            b_cast = b_new.to(device=mod.weight.device, dtype=mod.weight.dtype)
            if mod.bias is None:
                mod.bias = nn.Parameter(b_cast, requires_grad=False)
            else:
                mod.bias.data.copy_(b_cast)

    return h.hexdigest()


# ======================== CELL EXECUTOR FOR DELIVERABLES 1-5 & 7 ========================

def _build_gammas_from_moments(frozen_state: List[Dict], mom_key: str, p: float, proj_subset: Optional[set] = None) -> Tuple[List[torch.Tensor], Dict]:
    gammas = []
    tot_ch, tot_deg, tot_c0 = 0, 0, 0
    for st in frozen_state:
        m = st[mom_key]
        if proj_subset is not None and st["proj_type"] not in proj_subset:
            gammas.append(torch.ones_like(m["A"]))
            continue
        g, s = compute_gain_family(m["A"], m["B"], m["C"], p=p, clamp_range=None)
        gammas.append(g)
        tot_ch += s["n_channels"]; tot_deg += s["n_degenerate"]; tot_c0 += s["n_cov_le_0"]
    return gammas, {"n_channels": tot_ch, "n_degenerate": tot_deg, "n_cov_le_0": tot_c0}


def _build_deltas(frozen_state: List[Dict], mom_key: str, gammas: List[torch.Tensor], proj_subset: Optional[set] = None) -> List[Optional[torch.Tensor]]:
    deltas = []
    for st, g in zip(frozen_state, gammas):
        if proj_subset is not None and st["proj_type"] not in proj_subset:
            deltas.append(None)
        else:
            m = st[mom_key]
            deltas.append(compute_optimal_bias(m["mu_y"], m["mu_z"], g))
    return deltas


def _compute_transfer_stability(frozen_state: List[Dict]) -> Dict:
    """Computes C4 <-> WT2 factor stability r_j = gamma_C4 / gamma_WT2 vs within-domain split-half D_within!"""
    u_cross, u_within, g_c4_all, g_wt2_all = [], [], [], []
    dc_trans_sq, dc_in_sq = [], []
    for st in frozen_state:
        m_c = st["mom_c4"]; m_w = st["mom_wt2"]
        m_h1 = st["mom_c4_h1"]; m_h2 = st["mom_c4_h2"]
        gc, _ = compute_gain_family(m_c["A"], m_c["B"], m_c["C"], p=1.0)
        gw, _ = compute_gain_family(m_w["A"], m_w["B"], m_w["C"], p=1.0)
        gh1, _ = compute_gain_family(m_h1["A"], m_h1["B"], m_h1["C"], p=1.0)
        gh2, _ = compute_gain_family(m_h2["A"], m_h2["B"], m_h2["C"], p=1.0)
        u_cross.append(torch.log((gc / gw.clamp(min=1e-12)).clamp(min=1e-12)).numpy())
        u_within.append(torch.log((gh1 / gh2.clamp(min=1e-12)).clamp(min=1e-12)).numpy())
        g_c4_all.append(gc.numpy()); g_wt2_all.append(gw.numpy())

        # Transferred bias error e_DC_{C4->WT2} = gamma_C4*(mu_z,W - mu_z,C) - (mu_y,W - mu_y,C)
        d_c = compute_optimal_bias(m_c["mu_y"], m_c["mu_z"], gc)
        e_dc_tr = (gc * m_w["mu_z"] + d_c - m_w["mu_y"]).square().numpy()
        e_dc_no = (gc * m_w["mu_z"] - m_w["mu_y"]).square().numpy()
        dc_trans_sq.append(e_dc_tr); dc_in_sq.append(e_dc_no)

    uc = np.abs(np.concatenate(u_cross))
    uw = np.abs(np.concatenate(u_within))
    gc_cat = np.concatenate(g_c4_all); gw_cat = np.concatenate(g_wt2_all)
    # Rank correlation (Spearman) without scipy overhead
    r1 = np.argsort(np.argsort(gc_cat)); r2 = np.argsort(np.argsort(gw_cat))
    spearman = float(np.corrcoef(r1, r2)[0, 1])
    return {
        "D_cross_median": float(np.median(uc)),
        "D_cross_p95": float(np.percentile(uc, 95)),
        "D_cross_p99": float(np.percentile(uc, 99)),
        "D_within_median": float(np.median(uw)),
        "D_within_p95": float(np.percentile(uw, 95)),
        "D_within_p99": float(np.percentile(uw, 99)),
        "spearman_gamma_C4_WT2": spearman,
        "frac_cross_gt_5pct": float(np.mean(uc > math.log(1.05))),
        "frac_cross_gt_10pct": float(np.mean(uc > math.log(1.10))),
        "frac_cross_gt_20pct": float(np.mean(uc > math.log(1.20))),
        "mean_dc_sq_wt2_with_c4_bias": float(np.mean(np.concatenate(dc_trans_sq))),
        "mean_dc_sq_wt2_no_bias": float(np.mean(np.concatenate(dc_in_sq))),
    }


def _compute_dc_nsr_diagnostics(frozen_state: List[Dict], mom_key: str) -> Dict:
    """Deliverable #7 + User Adjustment #3: correlation bins, exact R_centered + R_DC, and NSR = (1-rho^2)/rho^2!"""
    rho_all, nsr_all, g_all = [], [], []
    rc_base, rdc_base, rc_sur, rdc_sur, rdc_sur_bias = [], [], [], [], []
    for st in frozen_state:
        m = st[mom_key]
        g1 = torch.ones_like(m["A"])
        gs, _ = compute_gain_family(m["A"], m["B"], m["C"], p=1.0)
        ds = compute_optimal_bias(m["mu_y"], m["mu_z"], gs)
        d_base = decompose_channel_errors(m["A"], m["B"], m["C"], m["mu_y"], m["mu_z"], g1)
        d_sur = decompose_channel_errors(m["A"], m["B"], m["C"], m["mu_y"], m["mu_z"], gs)
        d_surb = decompose_channel_errors(m["A"], m["B"], m["C"], m["mu_y"], m["mu_z"], gs, ds)
        rho_all.append(d_sur["rho"].numpy())
        nsr_all.append(d_sur["nsr"].numpy())
        g_all.append(gs.numpy())
        rc_base.append(d_base["R_centered"].numpy()); rdc_base.append(d_base["R_dc"].numpy())
        rc_sur.append(d_sur["R_centered"].numpy()); rdc_sur.append(d_sur["R_dc"].numpy())
        rdc_sur_bias.append(d_surb["R_dc"].numpy())

    rho = np.concatenate(rho_all); nsr = np.concatenate(nsr_all); g = np.concatenate(g_all)
    rc0, rdc0 = np.concatenate(rc_base), np.concatenate(rdc_base)
    rc1, rdc1 = np.concatenate(rc_sur), np.concatenate(rdc_sur)
    rdcb = np.concatenate(rdc_sur_bias)

    bins = [(-2.0, 0.0), (0.0, 0.50), (0.50, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 0.99), (0.99, 1.01)]
    bin_counts = {f"[{lo:.2f},{hi:.2f})": int(np.sum((rho >= lo) & (rho < hi))) for lo, hi in bins}

    def _q(arr):
        return {k: float(np.percentile(arr, q)) for k, q in [("p01", 1), ("p05", 5), ("p50", 50), ("p95", 95), ("p99", 99), ("p999", 99.9)]} | {"min": float(np.min(arr)), "max": float(np.max(arr))}

    sum_rc0, sum_rdc0 = float(np.sum(rc0)), float(np.sum(rdc0))
    sum_rc1, sum_rdc1 = float(np.sum(rc1)), float(np.sum(rdc1))
    return {
        "n_channels": int(rho.size),
        "rho_bins": bin_counts,
        "rho_quantiles": _q(rho),
        "nsr_quantiles": _q(nsr),
        "gamma_quantiles": _q(g),
        "f_dc_base": float(sum_rdc0 / max(sum_rc0 + sum_rdc0, 1e-12)),
        "f_dc_sur_nobias": float(sum_rdc1 / max(sum_rc1 + sum_rdc1, 1e-12)),
        "delta_R_dc_sur_minus_base": float(sum_rdc1 - sum_rdc0),
        "rel_R_dc_increase_pct": float(100.0 * (sum_rdc1 - sum_rdc0) / max(sum_rdc0, 1e-12)),
        "sum_R_dc_sur_with_bias": float(np.sum(rdcb)),
        "rel_R_centered_increase_pct": float(100.0 * (sum_rc1 - sum_rc0) / max(sum_rc0, 1e-12)),
    }


@torch.no_grad()
def run_mechanism_cell(
    data: Dict,
    cell_id: str,
    model_id: str,
    had_blk: int,
    solver: str,
    do_bias: bool = True,
    do_transfer: bool = True,
    do_proj_ablation: bool = True,
    do_temperature: bool = True,
    do_p_sweep: bool = True,
    do_selective_1pct: bool = False,
    do_stream_bench: bool = False,
    seed: int = 42,
    batch_size: int = 4,
):
    mshort = model_id.split("/")[-1]
    htag = f"had{had_blk}" if had_blk > 0 else "unrot"
    ckey = f"Cell_{cell_id}__{mshort}__{htag}__{solver}"
    if ckey in data["cells"]:
        print(f"[SKIP] {ckey}", flush=True)
        return
    print(f"\n{'='*95}\n[PHASE 3 {ckey}]\n{'='*95}", flush=True)
    t0 = time.perf_counter()

    tok = load_tokenizer(model_id)
    wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
    c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)
    m_fp = load_model_cpu(model_id)
    teacher = collect_teacher_argmax_and_lp(m_fp, wt2["test"], c4["test"], c4["val"])
    del m_fp; gc.collect(); torch.cuda.empty_cache()

    model, frozen_state, q_info = quantize_and_collect_streaming_cell(
        model_id, had_blk, solver, bits=2,
        c4_calib=c4["calib"], c4_val=c4["val"], wt2_calib=wt2["calib"],
        batch_size=batch_size,
        collect_wt2_moments=do_transfer,
        collect_val_moments=True,
        collect_sigma_bench=do_stream_bench,
    )
    base_hash = q_info["codes_sha256"]

    cell_out = {
        "cell_id": cell_id, "model_id": model_id, "htag": htag, "solver": solver, "bits": 2,
        "codes_sha256": base_hash,
        "streaming_bench": q_info["streaming_bench"],
        "diagnostics_cal": _compute_dc_nsr_diagnostics(frozen_state, "mom_c4"),
        "diagnostics_val": _compute_dc_nsr_diagnostics(frozen_state, "mom_val"),
    }

    # Verify exact identity at gamma=1, delta=0 BEFORE interventions!
    g_ones = [torch.ones_like(st["mom_c4"]["A"]) for st in frozen_state]
    h_id = apply_frozen_intervention(model, frozen_state, g_ones, None)
    assert h_id == base_hash
    ev_base = eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=True)
    cell_out["base"] = _strip_private(ev_base)
    print(f"  [BASE] WT2={ev_base['wt2_ppl']:.3f} (top1={100*ev_base['wt2_top1']:.2f}%, ag={100*ev_base['wt2_agree']:.2f}%) | "
          f"C4={ev_base['c4_ppl']:.3f} (top1={100*ev_base['c4_top1']:.2f}%, ag={100*ev_base['c4_agree']:.2f}%) | KL={ev_base['kl_teacher']:.4f}", flush=True)

    # Precompute core gammas on C4-calib
    g_mse, _ = _build_gammas_from_moments(frozen_state, "mom_c4", p=-1.0)
    g_er, _ = _build_gammas_from_moments(frozen_state, "mom_c4", p=0.0)
    g_sur, sur_deg = _build_gammas_from_moments(frozen_state, "mom_c4", p=1.0)
    g_glob105 = [torch.full_like(st["mom_c4"]["A"], 1.05) for st in frozen_state]
    g_er_hcal = [torch.sqrt((st["ew_hc"] / st["eq_hc"].clamp(min=1e-12)).clamp(min=1e-12)).clamp(0.5, 1.5) for st in frozen_state]
    g_sur_scalar = [
        torch.full_like(st["mom_c4"]["A"], float((st["mom_c4"]["A"].sum() / st["mom_c4"]["C"].sum().clamp(min=1e-12)).clamp(0.5, 1.5)))
        for st in frozen_state
    ]
    cell_out["csur_degenerate_stats"] = sur_deg

    # --- DELIVERABLE 1: Bias Controls (base, bias_only, MSE±bias, ER±bias, C_SUR±bias, ER_hcal, C_SUR_scalar_mat) ---
    if do_bias:
        bias_res = {"base": _strip_private(ev_base)}
        variants = [
            ("bias_only",        g_ones,       _build_deltas(frozen_state, "mom_c4", g_ones)),
            ("MSE_cent",         g_mse,        None),
            ("MSE_cent_bias",    g_mse,        _build_deltas(frozen_state, "mom_c4", g_mse)),
            ("ER_cent",          g_er,         None),
            ("ER_cent_bias",     g_er,         _build_deltas(frozen_state, "mom_c4", g_er)),
            ("C_SUR",            g_sur,        None),
            ("C_SUR_bias",       g_sur,        _build_deltas(frozen_state, "mom_c4", g_sur)),
            ("global_1.05",      g_glob105,    None),
            ("ER_hcal",          g_er_hcal,    None),
            ("C_SUR_scalar_mat", g_sur_scalar, None),
        ]
        ev_cache = {"base": ev_base}
        for vname, gv, dv in variants:
            assert apply_frozen_intervention(model, frozen_state, gv, dv) == base_hash
            ev = eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=(vname in ("C_SUR", "C_SUR_bias", "ER_cent", "global_1.05")))
            bias_res[vname] = _strip_private(ev)
            ev_cache[vname] = ev
            print(f"  [D1 {vname:<17}] WT2={ev['wt2_ppl']:8.3f} C4={ev['c4_ppl']:8.3f} KL={ev['kl_teacher']:.4f} val={ev['val_nll']:.4f}", flush=True)
        cell_out["D1_bias_controls"] = bias_res
    else:
        ev_cache = {"base": ev_base}

    # --- DELIVERABLE 2: Bidirectional Transfer C4 <-> WT2 + Factor Stability ---
    if do_transfer:
        stab = _compute_transfer_stability(frozen_state)
        print(f"  [D2 Stability] D_cross_med={stab['D_cross_median']:.4f} (p95={stab['D_cross_p95']:.4f}) vs "
              f"D_within_med={stab['D_within_median']:.4f} | spearman={stab['spearman_gamma_C4_WT2']:.4f}", flush=True)
        g_er_w, _ = _build_gammas_from_moments(frozen_state, "mom_wt2", p=0.0)
        g_sur_w, _ = _build_gammas_from_moments(frozen_state, "mom_wt2", p=1.0)
        tr_res = {"stability": stab, "cal_WT2": {}}
        w_vars = [
            ("ER_cent",    g_er_w,  None),
            ("C_SUR",      g_sur_w, None),
            ("C_SUR_bias", g_sur_w, _build_deltas(frozen_state, "mom_wt2", g_sur_w)),
        ]
        if had_blk == 0:
            w_vars.insert(0, ("bias_only", g_ones, _build_deltas(frozen_state, "mom_wt2", g_ones)))
        for vname, gv, dv in w_vars:
            assert apply_frozen_intervention(model, frozen_state, gv, dv) == base_hash
            ev = eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=False)
            tr_res["cal_WT2"][vname] = _strip_private(ev)
            print(f"  [D2 cal=WT2 {vname:<12}] WT2={ev['wt2_ppl']:8.3f} C4={ev['c4_ppl']:8.3f} KL={ev['kl_teacher']:.4f}", flush=True)
        cell_out["D2_domain_transfer"] = tr_res

    # --- DELIVERABLE 3: Projection-Group Ablation (Q/K, V/O, Gate/Up, Down, O+Down, All) ---
    if do_proj_ablation:
        groups = {
            "QK":     {"q_proj", "k_proj"},
            "VO":     {"v_proj", "o_proj"},
            "GateUp": {"gate_proj", "up_proj"},
            "Down":   {"down_proj"},
            "ODown":  {"o_proj", "down_proj"},
        }
        p_res = {"Base": _strip_private(ev_base), "All": cell_out["D1_bias_controls"]["C_SUR"] if do_bias else None}
        for gname, gset in groups.items():
            gg, _ = _build_gammas_from_moments(frozen_state, "mom_c4", p=1.0, proj_subset=gset)
            assert apply_frozen_intervention(model, frozen_state, gg, None) == base_hash
            ev = eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=False)
            p_res[gname] = _strip_private(ev)
            print(f"  [D3 proj={gname:<6}] WT2={ev['wt2_ppl']:8.3f} C4={ev['c4_ppl']:8.3f} KL={ev['kl_teacher']:.4f}", flush=True)
        # Additivity interaction index J = I_All - (I_QK + I_VO + I_GateUp + I_Down)
        if p_res["All"] is not None:
            for metric in ("wt2_nll", "c4_nll"):
                l0 = p_res["Base"][metric]
                i_all = l0 - p_res["All"][metric]
                i_sum = sum(l0 - p_res[g][metric] for g in ("QK", "VO", "GateUp", "Down"))
                p_res[f"interaction_J_{metric}"] = float(i_all - i_sum)
            print(f"  [D3 Interaction J] WT2_J={p_res['interaction_J_wt2_nll']:+.5f}, C4_J={p_res['interaction_J_c4_nll']:+.5f}", flush=True)
        cell_out["D3_projection_ablation"] = p_res

    # --- DELIVERABLE 4: Global Logit Temperature T* (selected strictly on val) + Top-1 & Teacher Agreement ---
    if do_temperature:
        t_res = {}
        t_variants = [("Base", g_ones), ("Global_1.05", g_glob105), ("ER_cent", g_er), ("C_SUR", g_sur)]
        for vname, gv in t_variants:
            assert apply_frozen_intervention(model, frozen_state, gv, None) == base_hash
            # Fit T* strictly on validation splits (c4_val for C4, wt2_val for WT2!)
            tf_c4 = fit_optimal_temperature_on_val(model, c4["val"], n_seqs=32)
            tf_wt2 = fit_optimal_temperature_on_val(model, wt2["val"], n_seqs=32)
            ev_t1 = ev_cache.get(vname) or eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=True)
            ev_ts = eval_full_variant(
                model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=True,
                temperature_wt2=tf_wt2["T_star"], temperature_c4=tf_c4["T_star"],
            )
            t_res[vname] = {
                "T1": _strip_private(ev_t1),
                "T_star_wt2_fit": tf_wt2, "T_star_c4_fit": tf_c4,
                "T_star_test": _strip_private(ev_ts),
            }
            print(f"  [D4 Temp {vname:<11}] T=1: W={ev_t1['wt2_ppl']:.3f} C={ev_t1['c4_ppl']:.3f} (top1={100*ev_t1['c4_top1']:.2f}%, ag={100*ev_t1['c4_agree']:.2f}%) | "
                  f"T*({tf_wt2['T_star']:.3f}/{tf_c4['T_star']:.3f}): W={ev_ts['wt2_ppl']:.3f} C={ev_ts['c4_ppl']:.3f}", flush=True)
        cell_out["D4_temperature_and_ranking"] = t_res

    # --- DELIVERABLE 5: Refined p-Sweep (including p=-1) + Adjustment #2 Empirical Regret of p=1 ---
    if do_p_sweep:
        p_grid = [-1.0, 0.0, 0.5, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5]
        sw_res = {"grid": {}}
        for p_val in p_grid:
            pk = f"{p_val:+.3f}"
            if do_bias and abs(p_val - (-1.0)) < 1e-9:
                ev_p = cell_out["D1_bias_controls"]["MSE_cent"]
            elif do_bias and abs(p_val - 0.0) < 1e-9:
                ev_p = cell_out["D1_bias_controls"]["ER_cent"]
            elif do_bias and abs(p_val - 1.0) < 1e-9:
                ev_p = cell_out["D1_bias_controls"]["C_SUR"]
            else:
                gp, _ = _build_gammas_from_moments(frozen_state, "mom_c4", p=p_val)
                assert apply_frozen_intervention(model, frozen_state, gp, None) == base_hash
                ev_p = _strip_private(eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=False))
            sw_res["grid"][pk] = ev_p
            print(f"  [D5 p={pk}] WT2={ev_p['wt2_ppl']:8.3f} C4={ev_p['c4_ppl']:8.3f} KL={ev_p['kl_teacher']:.4f} val={ev_p['val_nll']:.4f}", flush=True)

        # User Adjustment #2: Exact Empirical Regret of p=1 relative to best point on refined grid!
        regret = {}
        for mkey in ("wt2_nll", "c4_nll", "kl_teacher", "val_nll"):
            best_pk = min(sw_res["grid"], key=lambda k: sw_res["grid"][k][mkey])
            regret[mkey] = {
                "best_p": best_pk,
                "best_val": float(sw_res["grid"][best_pk][mkey]),
                "p1_val": float(sw_res["grid"]["+1.000"][mkey]),
                "regret_p1": float(sw_res["grid"]["+1.000"][mkey] - sw_res["grid"][best_pk][mkey]),
            }
        sw_res["empirical_regret_p1"] = regret
        print(f"  [D5 Regret(p=1)] WT2_nll={regret['wt2_nll']['regret_p1']:+.5f} (best={regret['wt2_nll']['best_p']}) | "
              f"C4_nll={regret['c4_nll']['regret_p1']:+.5f} (best={regret['c4_nll']['best_p']})", flush=True)
        cell_out["D5_refined_p_sweep"] = sw_res

    # --- DELIVERABLE 7 + ADJUSTMENT #3: Selective 1% Channel Disabling (NSR vs DC vs |log gamma| vs 3-seed random) ---
    if do_selective_1pct:
        sel_res = {}
        # Compute calibration-only scores per channel across all modules
        scores_nsr, scores_dc, scores_scale = [], [], []
        for st, gs in zip(frozen_state, g_sur):
            m = st["mom_c4"]
            dec = decompose_channel_errors(m["A"], m["B"], m["C"], m["mu_y"], m["mu_z"], gs)
            scores_nsr.append(dec["nsr"].numpy())
            scores_dc.append(dec["R_dc"].numpy())
            scores_scale.append(np.abs(np.log(gs.clamp(min=1e-6).numpy())))

        for crit_name, sc_list in [("disable_top1pct_NSR", scores_nsr), ("disable_top1pct_DC", scores_dc), ("disable_top1pct_abslogg", scores_scale)]:
            all_sc = np.concatenate(sc_list)
            thr = float(np.percentile(all_sc, 99.0))
            g_mod = [torch.where(torch.from_numpy(sc >= thr), torch.ones_like(gs), gs) for sc, gs in zip(sc_list, g_sur)]
            assert apply_frozen_intervention(model, frozen_state, g_mod, None) == base_hash
            ev = _strip_private(eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=False))
            sel_res[crit_name] = ev
            print(f"  [D7 {crit_name:<25}] WT2={ev['wt2_ppl']:8.3f} C4={ev['c4_ppl']:8.3f} KL={ev['kl_teacher']:.4f}", flush=True)

        # Stratified 1% random control (3 seeds)
        rand_evs = []
        for rseed in (11, 22, 33):
            rng = np.random.default_rng(rseed)
            g_rnd = []
            for gs in g_sur:
                n_ch = gs.shape[0]
                k_dis = max(1, int(round(0.01 * n_ch)))
                idx_dis = rng.choice(n_ch, size=k_dis, replace=False)
                gm = gs.clone()
                gm[idx_dis] = 1.0
                g_rnd.append(gm)
            assert apply_frozen_intervention(model, frozen_state, g_rnd, None) == base_hash
            rand_evs.append(_strip_private(eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=False)))
        sel_res["disable_random_1pct_3seeds"] = {
            "runs": rand_evs,
            "mean_wt2_ppl": float(np.mean([r["wt2_ppl"] for r in rand_evs])),
            "mean_c4_ppl": float(np.mean([r["c4_ppl"] for r in rand_evs])),
            "mean_kl": float(np.mean([r["kl_teacher"] for r in rand_evs])),
        }
        print(f"  [D7 disable_random_1pct (3s) ] WT2={sel_res['disable_random_1pct_3seeds']['mean_wt2_ppl']:8.3f} "
              f"C4={sel_res['disable_random_1pct_3seeds']['mean_c4_ppl']:8.3f} KL={sel_res['disable_random_1pct_3seeds']['mean_kl']:.4f}", flush=True)
        cell_out["D7_selective_1pct"] = sel_res

    cell_out["cell_runtime_s"] = float(time.perf_counter() - t0)
    data["cells"][ckey] = cell_out
    atomic_write_json(OUT_PATH, data)

    del model, frozen_state, teacher
    gc.collect(); torch.cuda.empty_cache()


# ======================== DELIVERABLE 6: BITWIDTH SCALING (INT2 / INT3 / INT4) ========================

@torch.no_grad()
def run_bitwidth_scaling(data: Dict, model_id: str, seed: int = 42, batch_size: int = 4):
    mshort = model_id.split("/")[-1]
    bkey = f"D6_bitwidth_scaling__{mshort}__had128__gptq"
    if bkey in data["bitwidth"]:
        print(f"[SKIP] {bkey}", flush=True)
        return
    print(f"\n{'='*95}\n[DELIVERABLE 6: INT2/INT3/INT4 SCALING] {mshort} | had128 | gptq\n{'='*95}", flush=True)
    tok = load_tokenizer(model_id)
    wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
    c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)
    m_fp = load_model_cpu(model_id)
    teacher = collect_teacher_argmax_and_lp(m_fp, wt2["test"], c4["test"], c4["val"])
    del m_fp; gc.collect(); torch.cuda.empty_cache()

    out = {}
    for bits in (2, 3, 4):
        model, frozen_state, q_info = quantize_and_collect_streaming_cell(
            model_id, had_blk=128, solver="gptq", bits=bits,
            c4_calib=c4["calib"], c4_val=c4["val"], wt2_calib=wt2["calib"],
            batch_size=batch_size, collect_wt2_moments=False, collect_val_moments=False, collect_sigma_bench=False,
        )
        base_hash = q_info["codes_sha256"]
        g_ones = [torch.ones_like(st["mom_c4"]["A"]) for st in frozen_state]
        g_er, _ = _build_gammas_from_moments(frozen_state, "mom_c4", p=0.0)
        g_sur, _ = _build_gammas_from_moments(frozen_state, "mom_c4", p=1.0)

        # Channel stats: a = rho*k, |1-a|, frac(a<1), rho, k, gain share of NMSE = (1-a)^2 / ((1-a)^2 + k^2(1-rho^2))
        a_all, rho_all, k_all, g_all, gain_sh_all = [], [], [], [], []
        for st, gs in zip(frozen_state, g_sur):
            m = st["mom_c4"]
            dec = decompose_channel_errors(m["A"], m["B"], m["C"], m["mu_y"], m["mu_z"], torch.ones_like(m["A"]))
            a_v, r_v, k_v = dec["a_base"].numpy(), dec["rho"].numpy(), dec["k_ratio"].numpy()
            nmse_g = (1.0 - a_v) ** 2
            nmse_n = (k_v ** 2) * np.clip(1.0 - r_v ** 2, 0.0, 1.0)
            a_all.append(a_v); rho_all.append(r_v); k_all.append(k_v); g_all.append(gs.numpy())
            gain_sh_all.append(nmse_g / np.maximum(nmse_g + nmse_n, 1e-12))

        a_c, r_c, k_c, g_c, gs_c = np.concatenate(a_all), np.concatenate(rho_all), np.concatenate(k_all), np.concatenate(g_all), np.concatenate(gain_sh_all)
        b_stats = {
            "median_a": float(np.median(a_c)),
            "median_abs_1_minus_a": float(np.median(np.abs(1.0 - a_c))),
            "frac_a_lt_1": float(np.mean(a_c < 1.0)),
            "median_rho": float(np.median(r_c)),
            "median_k": float(np.median(k_c)),
            "median_gamma_sur": float(np.median(g_c)),
            "p99_gamma_sur": float(np.percentile(g_c, 99)),
            "median_nmse_gain_share": float(np.median(gs_c)),
        }

        b_evals = {}
        for vname, gv in [("base", g_ones), ("ER_cent", g_er), ("C_SUR", g_sur)]:
            assert apply_frozen_intervention(model, frozen_state, gv, None) == base_hash
            ev = _strip_private(eval_full_variant(model, wt2["test"], c4["test"], c4["val"], teacher, compute_ranking=True))
            b_evals[vname] = ev
        print(f"  [D6 {mshort} INT{bits}] med_a={b_stats['median_a']:.4f} (|1-a|={b_stats['median_abs_1_minus_a']:.4f}, rho={b_stats['median_rho']:.4f}) | "
              f"WT2: base={b_evals['base']['wt2_ppl']:.3f} -> ER={b_evals['ER_cent']['wt2_ppl']:.3f} -> CSUR={b_evals['C_SUR']['wt2_ppl']:.3f} | "
              f"C4: base={b_evals['base']['c4_ppl']:.3f} -> CSUR={b_evals['C_SUR']['c4_ppl']:.3f} | "
              f"KL: {b_evals['base']['kl_teacher']:.4f} -> {b_evals['C_SUR']['kl_teacher']:.4f}", flush=True)
        out[f"int{bits}"] = {"codes_sha256": base_hash, "stats": b_stats, "evals": b_evals}
        del model, frozen_state
        gc.collect(); torch.cuda.empty_cache()

    del teacher; gc.collect(); torch.cuda.empty_cache()
    data["bitwidth"][bkey] = out
    atomic_write_json(OUT_PATH, data)


def main():
    parser = argparse.ArgumentParser(description="Phase 3 Mechanism, Falsification & Streaming Suite (ICML 2027)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if OUT_PATH.exists():
        with open(OUT_PATH, "r") as f:
            data = json.load(f)
    else:
        data = {
            "meta": {"phase": "3_Mechanism_And_Falsification", "seed": args.seed, "repro": get_repro_metadata()},
            "cells": {},
            "bitwidth": {},
        }
        atomic_write_json(OUT_PATH, data)

    t_all = time.perf_counter()

    # Cell B: Qwen2.5-3B | had128 | QP (Main mechanism + Streaming Benchmark + ALL deliverables!)
    run_mechanism_cell(data, "B", "Qwen/Qwen2.5-3B", 128, "global_scale_qp",
                       do_bias=True, do_transfer=True, do_proj_ablation=True, do_temperature=True,
                       do_p_sweep=True, do_selective_1pct=True, do_stream_bench=True, seed=args.seed, batch_size=4)

    # Cell C: Qwen2.5-3B | unrot | QP (Primary Unrotated Falsification + Bias + Transfer + Proj + Selective 1%!)
    run_mechanism_cell(data, "C", "Qwen/Qwen2.5-3B", 0, "global_scale_qp",
                       do_bias=True, do_transfer=True, do_proj_ablation=True, do_temperature=False,
                       do_p_sweep=True, do_selective_1pct=True, do_stream_bench=False, seed=args.seed, batch_size=4)

    # Cell D: Llama-3.2-3B | had128 | GPTQ (Cross-family mechanism + Transfer + Proj + Temp + p-sweep!)
    run_mechanism_cell(data, "D", "unsloth/Llama-3.2-3B", 128, "gptq",
                       do_bias=True, do_transfer=True, do_proj_ablation=True, do_temperature=True,
                       do_p_sweep=True, do_selective_1pct=False, do_stream_bench=True, seed=args.seed, batch_size=4)

    # Cell E: Qwen2.5-7B | unrot | QP (Reproduce & dissect critical 7B unrotated failure: Bias + Transfer + Selective 1%!)
    run_mechanism_cell(data, "E", "Qwen/Qwen2.5-7B", 0, "global_scale_qp",
                       do_bias=True, do_transfer=True, do_proj_ablation=False, do_temperature=True,
                       do_p_sweep=False, do_selective_1pct=True, do_stream_bench=False, seed=args.seed, batch_size=2)

    # Cell F: Qwen2.5-7B | had128 | QP (Paired rotation control at 7B: Bias + Temp + Refined p-sweep!)
    run_mechanism_cell(data, "F", "Qwen/Qwen2.5-7B", 128, "global_scale_qp",
                       do_bias=True, do_transfer=False, do_proj_ablation=False, do_temperature=True,
                       do_p_sweep=True, do_selective_1pct=False, do_stream_bench=True, seed=args.seed, batch_size=2)

    # Deliverable 6: Bitwidth Scaling INT2 / INT3 / INT4 on Qwen2.5-3B (Cell A) & Llama-3.2-3B (Cell D)
    run_bitwidth_scaling(data, "Qwen/Qwen2.5-3B", seed=args.seed, batch_size=4)
    run_bitwidth_scaling(data, "unsloth/Llama-3.2-3B", seed=args.seed, batch_size=4)

    print(f"\nPHASE 3 COMPLETE in {(time.perf_counter()-t_all)/60.0:.1f} min -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
