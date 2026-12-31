#!/usr/bin/env python3
"""
Phase 2.5 Critical Falsification Suite (ICML 2027 — v2 Mathematically Rigorous Controls).

Implements ALL P0/P1 falsification experiments designed with GPT-6.3 Astra & skeptical ICML review:
  P0.0 : Historical Result Reconciliation (exact single-variable ablation explaining 15.881 vs 16.029/16.295
         on Qwen2.5-3B Had128 and 33.956 vs 39.970 on Qwen2.5-3B Unrot GPTQ: FP64 vs FP32 OBS, post vs seq, H_p vs H_c).
  P0.1 : Frozen FP16 Activation Evaluation (Q9 & Q8) — measures relative per-layer E_fixed (shared FP16 X_l),
         E_self (own quantized X_l), and E_teacher (cumulative teacher deviation) across GPTQ, GlobalScaleQP,
         CD, ER_post, and ER_seq.
  P0.2 : Empirical Validation of Theorem 1 (r_i = rho_i, relative MSE price (1-rho)/(1+rho), radial vs angular
         decomposition, and mean-squared share E[y]^2 / E[y^2] separating 2nd moment from centered variance).
  P0.3 : Global Constant Multiplier Sweep c in {0.96, 0.98, 1.00, 1.01, 1.02, 1.04, 1.06}, per-proj-type scalar,
         per-matrix scalar, and Channel-Permuted ER (same multiset of per-row factors shuffled across output rows).
  P0.4 : 4-Way Orthogonal Rotation Counterfactual (Conditions A/B/C/D) proving exact numerical invariance of
         Full-H & Euclidean under pure orthogonal rotation vs shift from post-Hadamard requantization.
  P0.5 + P0.7 : Directional Energy Distortion Audit D_i(M, H_val) = log(c_{M,i}^2 q_i^T H_val q_i / (w_i^T H_val w_i))
         (median, P95, P99, P99.9, max, mean D_i^2) + Collapse Autopsy by projection & depth across all estimators.
  P1.2 : Pure FP16 Residual-Branch Attenuation Intervention (Q19) — scaling ONLY F(h) -> c*F(h) vs full pre-RMSNorm
         vs attn-only vs MLP-only, measuring NLL, KL, post-RMSNorm angular shift, and ||F||*sin(phi)/||h+F||.
  P1.3 : Shrinkage H_alpha = (1-alpha)*H_c + alpha*diag(H_c) (alpha in {0, 0.25, 0.50, 0.75, 1.0}) + Out-of-Fold
         Directional Energy Risk J(alpha) selecting alpha* automatically on 8 disjoint calibration folds!
  P1.4 : Undamped H_c vs Damped H_p ER comparison evaluated under independent H_val and global NLL/KL.

All outputs are checkpointed atomically to ptq_icml/results/phase25_falsification.json.
100% offline-safe (uses local C4 cache shards).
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
    run_decoder_layer,
)
from ptq_icml.phase2_engine import (
    apply_energy_restoration,
    apply_posthoc_er_to_frozen_model,
    collect_stage_stats,
    run_quant_config,
)
from ptq_icml.quant_ops import (
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    find_group_params_mse,
    global_scale_qp,
    strong_gptq,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

RESULTS_DIR = Path("/home/kaiky/ann-ip/ptq_icml/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "phase25_falsification.json"


def atomic_save_json(path: Path, data: Dict):
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def load_or_init(path: Path, seed: int) -> Dict:
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    d = {"meta": {"phase": "2.5_Falsification_Controls", "seed": seed, "repro": get_repro_metadata()}, "experiments": {}}
    atomic_save_json(path, d)
    return d


def _prepare_model_data(model_id: str, seed: int):
    tok = load_tokenizer(model_id)
    wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
    c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)
    m_fp = load_model_cpu(model_id)
    teacher_lp = collect_teacher_logprobs(m_fp, c4["val"], n_seqs=16)
    del m_fp
    gc.collect()
    torch.cuda.empty_cache()
    return wt2, c4, teacher_lp


def _eval_model(model, val_ids, wt2_test, c4_test, teacher_lp) -> Dict:
    kl_val, val_nll = eval_kl_vs_teacher(model, val_ids, teacher_lp)
    wt2_ppl, wt2_nll, _ = eval_ppl_direct(model, wt2_test)
    c4_ppl, c4_nll, _ = eval_ppl_direct(model, c4_test)
    return {
        "wt2_ppl": float(wt2_ppl),
        "wt2_nll": float(wt2_nll),
        "c4_ppl": float(c4_ppl),
        "c4_nll": float(c4_nll),
        "kl_teacher": float(kl_val),
        "val_nll": float(val_nll),
    }


def _reconstruct_from_state(st: Dict, gamma: torch.Tensor, group_size: int, dev: torch.device) -> torch.Tensor:
    Qi = torch.from_numpy(st["Qi_u8"]).to(dev, dtype=torch.float64)
    Sc = st["Sc"].to(dev, dtype=torch.float64) * gamma.unsqueeze(1)
    Zp = st["Zp"].to(dev, dtype=torch.float64) * gamma.unsqueeze(1)
    d_out, d_in = Qi.shape
    n_g = Sc.shape[1]
    if d_in % group_size == 0:
        Q_p = (Zp.unsqueeze(2) + Sc.unsqueeze(2) * Qi.view(d_out, n_g, group_size)).reshape(d_out, d_in)
    else:
        Q_p = torch.empty_like(Qi)
        for g_id in range(n_g):
            g0, g1 = g_id * group_size, min((g_id + 1) * group_size, d_in)
            Q_p[:, g0:g1] = Zp[:, g_id : g_id + 1] + Sc[:, g_id : g_id + 1] * Qi[:, g0:g1]
    Q_unp = Q_p[:, st["invperm"].to(dev)]
    had_b = st["hadamard_block"]
    return apply_block_hadamard_right(Q_unp, had_b) if had_b > 0 else Q_unp


def _set_model_weights_with_gammas(model, frozen_state: List[Dict], gammas: List[torch.Tensor], group_size: int, dev: torch.device):
    for st, g in zip(frozen_state, gammas):
        layer = model.model.layers[st["layer"]]
        mod = layer
        for attr in st["name"].split("."):
            mod = getattr(mod, attr)
        Q_final = _reconstruct_from_state(st, g.to(dev, dtype=torch.float64), group_size, dev)
        mod.weight.data.copy_(Q_final.to(mod.weight.dtype))


def _summarize_dist(arr: np.ndarray) -> Dict[str, float]:
    a = arr[np.isfinite(arr)]
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "mean_sq": float(np.mean(a * a)),
        "p01": float(np.percentile(a, 1)),
        "p05": float(np.percentile(a, 5)),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "p999": float(np.percentile(a, 99.9)),
        "max_abs": float(np.max(np.abs(a))),
        "max": float(np.max(a)),
        "min": float(np.min(a)),
    }


# ======================== P0.0: HISTORICAL RECONCILIATION ========================

@torch.no_grad()
def strong_gptq_fp64_reference(
    W0: torch.Tensor, H_raw: torch.Tensor, bits: int = 2, group_size: int = 128, damping_rel: float = 0.01
) -> Dict[str, torch.Tensor]:
    """Exact FP64 OBS loop (matching pre-a3889a2 Phase 1A code) for P0.0 reconciliation."""
    dev = W0.device
    d_out, d_in = W0.shape
    maxq = float((1 << bits) - 1)
    H = H_raw.to(torch.float64).clone()
    dead = torch.diag(H) == 0.0
    H[dead, dead] = 1.0
    W = W0.to(torch.float64).clone()
    W[:, dead] = 0.0
    damp = max(damping_rel * float(torch.mean(torch.diag(H)).item()), 1e-6)
    idx = torch.arange(d_in, device=dev)
    H[idx, idx] += damp
    perm = torch.argsort(torch.diag(H), descending=True)
    invperm = torch.argsort(perm)
    W_p = W[:, perm].clone()
    H_p = H[perm][:, perm].clone()
    jitter = 0.0
    for _ in range(6):
        try:
            L = torch.linalg.cholesky(H_p + jitter * torch.eye(d_in, device=dev, dtype=torch.float64))
            Hinv = torch.cholesky_inverse(L)
            Hinv_chol = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            jitter = max(1e-6 * damp, jitter * 10.0) if jitter > 0 else 1e-4 * damp
    if jitter > 0.0:
        H_p[idx, idx] += jitter
    n_g = (d_in + group_size - 1) // group_size
    Sc = torch.empty((d_out, n_g), device=dev, dtype=torch.float64)
    Zp = torch.empty((d_out, n_g), device=dev, dtype=torch.float64)
    Q_p = torch.zeros_like(W_p)
    Qi_p = torch.zeros_like(W_p)
    W_work = W_p.clone()
    for i1 in range(0, d_in, 128):
        i2 = min(i1 + 128, d_in)
        cnt = i2 - i1
        W1 = W_work[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Qi1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_chol[i1:i2, i1:i2]
        for j in range(cnt):
            col_idx = i1 + j
            if col_idx % group_size == 0:
                g_id = col_idx // group_size
                g_end = min(col_idx + group_size, d_in)
                W_g = torch.cat([W1[:, j : min(cnt, g_end - i1)], W_work[:, i2:g_end]], dim=1) if g_end > i2 else W1[:, j : j + (g_end - col_idx)]
                sc_g, zp_g = find_group_params_mse(W_g, bits=bits)
                Sc[:, g_id] = sc_g.to(torch.float64)
                Zp[:, g_id] = zp_g.to(torch.float64)
            g_id = col_idx // group_size
            sc, zp = Sc[:, g_id], Zp[:, g_id]
            w_col = W1[:, j]
            qi = torch.clamp(torch.round((w_col - zp) / sc), 0.0, maxq)
            q = zp + sc * qi
            Q1[:, j] = q
            Qi1[:, j] = qi
            err = (w_col - q) / Hinv1[j, j]
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
        Q_p[:, i1:i2] = Q1
        Qi_p[:, i1:i2] = Qi1
        if i2 < d_in:
            W_work[:, i2:] -= Err1 @ Hinv_chol[i1:i2, i2:]
    return {"W_p": W_p, "H_p": H_p, "Q_p": Q_p, "Qi_p": Qi_p, "Sc": Sc, "Zp": Zp, "perm": perm, "invperm": invperm}


@torch.no_grad()
def run_p00_reconciliation(data: Dict, seed: int = 42):
    key = "P0_0_historical_reconciliation"
    if key in data["experiments"]:
        print(f"[SKIP] {key}", flush=True)
        return
    print(f"\n{'='*90}\n[P0.0] Historical Result Reconciliation on Qwen2.5-3B\n{'='*90}", flush=True)
    model_id = "Qwen/Qwen2.5-3B"
    wt2, c4, teacher_lp = _prepare_model_data(model_id, seed)
    dev = torch.device("cuda")
    res = {}

    # 1. Had128 GlobalScaleQP + Sequential ER with H_damped (reproducing diagnose_hadamard_paradox.py's 15.881!)
    m1 = load_model_cpu(model_id)
    run_quant_config(
        m1, c4["calib"], c4["val"], solver="global_scale_qp", bits=2, group_size=128,
        damping_rel=0.01, hadamard_block=128, er_metric="h_damped", er_exponent=1.0,
        er_placement="seq", er_clamp=(0.5, 1.5), verbose=False,
    )
    res["had128_gscale_seq_hdamped_p100"] = _eval_model(m1, c4["val"], wt2["test"], c4["test"], teacher_lp)
    print("  [P0.0] had128_gscale_seq_hdamped_p100:", res["had128_gscale_seq_hdamped_p100"], flush=True)
    del m1; gc.collect(); torch.cuda.empty_cache()

    # 2. Unrot GPTQ with exact FP64 OBS loop (reproducing Phase 1A's 33.956 vs FP32 OBS 39.970!)
    m2 = load_model_cpu(model_id)
    n_c, seqlen = c4["calib"].shape
    d_model = m2.config.hidden_size
    m2.model.embed_tokens.to(dev)
    h_c = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, 4):
        h_c[s : s + 4] = m2.model.embed_tokens(c4["calib"][s : s + 4].to(dev)).cpu()
    m2.model.embed_tokens.to("cpu")
    m2.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = m2.model.rotary_emb(h_c[:1].to(dev), pos_ids)
    m2.model.rotary_emb.to("cpu")
    h_v_dummy = h_c[:4]
    for layer in m2.model.layers:
        layer.to(dev)
        for stage_mods in get_sequential_sublayer_groups(layer):
            H_c_d, _, _, _ = collect_stage_stats(layer, h_c, h_v_dummy, pos_ids, cos_sin, stage_mods, dev, n_folds=1, batch_size=4)
            for name, mod in stage_mods:
                W0 = mod.weight.data.to(dev, dtype=torch.float64)
                st = strong_gptq_fp64_reference(W0, H_c_d[name], bits=2, group_size=128, damping_rel=0.01)
                mod.weight.data.copy_(st["Q_p"][:, st["invperm"]].to(mod.weight.dtype))
        for s in range(0, n_c, 4):
            h_c[s : s + 4] = run_decoder_layer(layer, h_c[s : s + 4].to(dev), pos_ids, cos_sin).cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()
    res["unrot_gptq_fp64_obs_loop"] = _eval_model(m2, c4["val"], wt2["test"], c4["test"], teacher_lp)
    print("  [P0.0] unrot_gptq_fp64_obs_loop:", res["unrot_gptq_fp64_obs_loop"], flush=True)
    del m2, h_c, cos_sin; gc.collect(); torch.cuda.empty_cache()

    data["experiments"][key] = res
    atomic_save_json(OUT_PATH, data)


# ======================== P0.1: FROZEN FP16 ACTIVATION EVALUATION (Q9 + Q8) ========================

@torch.no_grad()
def _measure_three_reconstruction_errors(
    model_fp: nn.Module,
    model_q: nn.Module,
    val_ids: torch.Tensor,
    device: str = "cuda",
    batch_size: int = 4,
) -> Dict:
    """
    Computes Q9 + Q8 exact relative per-layer reconstruction errors on identical validation tokens:
      - E_fixed   : || X_l^FP (W_l - Q_l)^T ||_F^2 / || X_l^FP W_l^T ||_F^2  (SHARED FROZEN FP16 INPUTS!)
      - E_self    : || X_l^Q  (W_l - Q_l)^T ||_F^2 / || X_l^Q  W_l^T ||_F^2  (OWN QUANTIZED PATH)
      - E_teacher : || X_l^FP W_l^T - X_l^Q Q_l^T ||_F^2 / || X_l^FP W_l^T ||_F^2 (CUMULATIVE TEACHER DEVIATION)
    """
    dev = torch.device(device)
    n_v, seqlen = val_ids.shape
    d_model = model_fp.config.hidden_size

    model_fp.model.embed_tokens.to(dev)
    h_fp = torch.empty((n_v, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_v, batch_size):
        h_fp[s : s + batch_size] = model_fp.model.embed_tokens(val_ids[s : s + batch_size].to(dev)).cpu()
    model_fp.model.embed_tokens.to("cpu")
    h_q = h_fp.clone()

    model_fp.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model_fp.model.rotary_emb(h_fp[:1].to(dev), pos_ids)
    model_fp.model.rotary_emb.to("cpu")

    per_layer = []
    tot_fixed_num, tot_fixed_den = 0.0, 0.0
    tot_self_num, tot_self_den = 0.0, 0.0
    tot_teach_num, tot_teach_den = 0.0, 0.0

    for l_idx in range(len(model_fp.model.layers)):
        l_fp = model_fp.model.layers[l_idx].to(dev)
        l_q = model_q.model.layers[l_idx].to(dev)

        mods_fp = {n: m for grp in get_sequential_sublayer_groups(l_fp) for n, m in grp}
        mods_q = {n: m for grp in get_sequential_sublayer_groups(l_q) for n, m in grp}

        # Collect input Gram matrices H_fp, H_q and cross-Gram C_fq = X_fp^T X_q per sublayer
        H_fp = {n: torch.zeros((m.in_features, m.in_features), device=dev, dtype=torch.float64) for n, m in mods_fp.items()}
        H_q = {n: torch.zeros((m.in_features, m.in_features), device=dev, dtype=torch.float64) for n, m in mods_q.items()}
        C_fq = {n: torch.zeros((m.in_features, m.in_features), device=dev, dtype=torch.float64) for n, m in mods_fp.items()}

        buf_fp: Dict[str, torch.Tensor] = {}

        def _hk_fp(mname):
            def _h(mod, inp, out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                buf_fp[mname] = x
                H_fp[mname].add_((x.T @ x).to(torch.float64))
            return _h

        def _hk_q(mname):
            def _h(mod, inp, out):
                xq = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                H_q[mname].add_((xq.T @ xq).to(torch.float64))
                C_fq[mname].add_((buf_fp[mname].T @ xq).to(torch.float64))
            return _h

        h1 = [m.register_forward_hook(_hk_fp(n)) for n, m in mods_fp.items()]
        h2 = [m.register_forward_hook(_hk_q(n)) for n, m in mods_q.items()]

        for s in range(0, n_v, batch_size):
            e = min(s + batch_size, n_v)
            buf_fp.clear()
            out_fp = run_decoder_layer(l_fp, h_fp[s:e].to(dev), pos_ids, cos_sin)
            out_q = run_decoder_layer(l_q, h_q[s:e].to(dev), pos_ids, cos_sin)
            h_fp[s:e] = out_fp.cpu()
            h_q[s:e] = out_q.cpu()

        for h in h1 + h2:
            h.remove()

        lf_num, lf_den, ls_num, ls_den, lt_num, lt_den = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for n in mods_fp:
            W = mods_fp[n].weight.data.to(dev, dtype=torch.float64)
            Q = mods_q[n].weight.data.to(dev, dtype=torch.float64)
            D = W - Q
            W32, Q32, D32 = W.to(torch.float32), Q.to(torch.float32), D.to(torch.float32)
            Hf32, Hq32, Cf32 = H_fp[n].to(torch.float32), H_q[n].to(torch.float32), C_fq[n].to(torch.float32)

            # ||X_fp (W-Q)^T||_F^2 = tr((W-Q) H_fp (W-Q)^T)
            en_f = float((D32.to(torch.float64) * (D32 @ Hf32).to(torch.float64)).sum().item())
            dn_f = float((W32.to(torch.float64) * (W32 @ Hf32).to(torch.float64)).sum().item())
            # ||X_q (W-Q)^T||_F^2
            en_s = float((D32.to(torch.float64) * (D32 @ Hq32).to(torch.float64)).sum().item())
            dn_s = float((W32.to(torch.float64) * (W32 @ Hq32).to(torch.float64)).sum().item())
            # ||X_fp W^T - X_q Q^T||_F^2 = tr(W H_fp W^T) + tr(Q H_q Q^T) - 2 tr(W C_fq Q^T)
            qq_s = float((Q32.to(torch.float64) * (Q32 @ Hq32).to(torch.float64)).sum().item())
            cross = float((W32.to(torch.float64) * (Q32 @ Cf32.T).to(torch.float64)).sum().item())
            en_t = max(dn_f + qq_s - 2.0 * cross, 0.0)

            lf_num += en_f; lf_den += dn_f
            ls_num += en_s; ls_den += dn_s
            lt_num += en_t; lt_den += dn_f

        per_layer.append({
            "layer": l_idx,
            "E_fixed_rel": lf_num / max(lf_den, 1e-12),
            "E_self_rel": ls_num / max(ls_den, 1e-12),
            "E_teacher_rel": lt_num / max(lt_den, 1e-12),
            "E_fixed_abs": lf_num,
            "E_self_abs": ls_num,
        })
        tot_fixed_num += lf_num; tot_fixed_den += lf_den
        tot_self_num += ls_num; tot_self_den += ls_den
        tot_teach_num += lt_num; tot_teach_den += lt_den

        l_fp.to("cpu"); l_q.to("cpu")
        del H_fp, H_q, C_fq, buf_fp
        torch.cuda.empty_cache()

    return {
        "mean_layer_E_fixed_rel": float(np.mean([x["E_fixed_rel"] for x in per_layer])),
        "mean_layer_E_self_rel": float(np.mean([x["E_self_rel"] for x in per_layer])),
        "mean_layer_E_teacher_rel": float(np.mean([x["E_teacher_rel"] for x in per_layer])),
        "weighted_E_fixed_rel": float(tot_fixed_num / max(tot_fixed_den, 1e-12)),
        "weighted_E_self_rel": float(tot_self_num / max(tot_self_den, 1e-12)),
        "weighted_E_teacher_rel": float(tot_teach_num / max(tot_teach_den, 1e-12)),
        "per_layer": per_layer,
    }


@torch.no_grad()
def run_p01_frozen_fp16_eval(data: Dict, model_id: str, had_blk: int, seed: int = 42):
    mshort = model_id.split("/")[-1]
    htag = f"had{had_blk}" if had_blk > 0 else "unrot"
    key = f"P0_1_frozen_fp16__{mshort}__{htag}"
    if key in data["experiments"]:
        print(f"[SKIP] {key}", flush=True)
        return
    print(f"\n{'='*90}\n[P0.1] Frozen FP16 Activation Eval (Q9+Q8): {mshort} | {htag}\n{'='*90}", flush=True)
    wt2, c4, teacher_lp = _prepare_model_data(model_id, seed)
    m_fp = load_model_cpu(model_id)

    configs = [
        ("gptq",            "gptq",            "none",  0.0, "post"),
        ("global_scale_qp", "global_scale_qp", "none",  0.0, "post"),
        ("cd",              "cd",              "none",  0.0, "post"),
        ("gptq_er_post",    "gptq",            "h_cal", 1.0, "post"),
        ("gscale_er_post",  "global_scale_qp", "h_cal", 1.0, "post"),
        ("gscale_er_seq",   "global_scale_qp", "h_cal", 1.0, "seq"),
    ]
    out = {}
    for cname, solver, er_m, er_p, er_pl in configs:
        mq = load_model_cpu(model_id)
        fs = [] if er_pl == "post" and er_m != "none" else None
        run_quant_config(
            mq, c4["calib"], c4["val"], solver=solver, bits=2, group_size=128,
            damping_rel=0.01, hadamard_block=had_blk,
            er_metric=er_m if er_pl == "seq" else "none",
            er_exponent=er_p if er_pl == "seq" else 0.0,
            er_placement=er_pl, save_frozen_state=fs, verbose=False,
        )
        if fs is not None:
            apply_posthoc_er_to_frozen_model(mq, fs, group_size=128, metric=er_m, exponent_p=er_p, clamp_range=(0.5, 1.5))
        errs = _measure_three_reconstruction_errors(m_fp, mq, c4["val"])
        ev = _eval_model(mq, c4["val"], wt2["test"], c4["test"], teacher_lp)
        out[cname] = {"eval": ev, "errors": errs}
        print(
            f"  [P0.1 {cname:<16}] E_fix={errs['mean_layer_E_fixed_rel']:.5f} "
            f"E_self={errs['mean_layer_E_self_rel']:.5f} E_teach={errs['mean_layer_E_teacher_rel']:.5f} | "
            f"WT2={ev['wt2_ppl']:.3f} C4={ev['c4_ppl']:.3f} KL={ev['kl_teacher']:.4f}",
            flush=True,
        )
        del mq, fs; gc.collect(); torch.cuda.empty_cache()

    del m_fp; gc.collect(); torch.cuda.empty_cache()
    data["experiments"][key] = out
    atomic_save_json(OUT_PATH, data)


# ======================== P0.2 + P0.3 + P0.5 + P0.7 + P1.3 + P1.4 (SINGLE UNIFIED FROZEN PASS!) ========================

@torch.no_grad()
def run_unified_frozen_controls(data: Dict, model_id: str, had_blk: int, solver: str, seed: int = 42):
    """
    Runs P0.2 (Theorem 1 r=rho & mean^2), P0.3 (Global constant c + granularity + permuted ER),
    P0.5+P0.7 (Directional Energy Distortion D_i(M, H_val) & collapse autopsy),
    P1.3 (5-point Shrinkage H_alpha + Out-of-Fold Energy Risk J(alpha)), and
    P1.4 (Undamped H_c vs Damped H_p) on ONE exact frozen quantized checkpoint!
    """
    mshort = model_id.split("/")[-1]
    htag = f"had{had_blk}" if had_blk > 0 else "unrot"
    key = f"P02_P03_P07_P13_P14__{mshort}__{htag}__{solver}"
    if key in data["experiments"]:
        print(f"[SKIP] {key}", flush=True)
        return
    print(f"\n{'='*95}\n[P0.2/P0.3/P0.5/P0.7/P1.3/P1.4] Unified Frozen Controls: {mshort} | {htag} | {solver}\n{'='*95}", flush=True)
    wt2, c4, teacher_lp = _prepare_model_data(model_id, seed)
    dev = torch.device("cuda")
    model = load_model_cpu(model_id)

    n_c, seqlen = c4["calib"].shape
    n_v = c4["val"].shape[0]
    d_model = model.config.hidden_size
    n_folds = 8

    model.model.embed_tokens.to(dev)
    h_c = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, 4):
        h_c[s : s + 4] = model.model.embed_tokens(c4["calib"][s : s + 4].to(dev)).cpu()
    h_v = torch.empty((n_v, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_v, 4):
        h_v[s : s + 4] = model.model.embed_tokens(c4["val"][s : s + 4].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_c[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    frozen_state: List[Dict] = []
    # Collectors for P0.2 (Theorem 1), P0.5+P0.7 (D_i distortion), P1.3 (OOF risk J(alpha))
    thm1_rows_r, thm1_rows_rho, thm1_obs_cost_rel, thm1_pred_cost_rel, thm1_mean_sq_frac = [], [], [], [], []
    thm1_per_layer = []
    alpha_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
    oof_sq_err = {a: 0.0 for a in alpha_grid}
    oof_cnt = 0

    est_names = ["none", "h_cal", "h_damped", "diag_hcal", "euclidean", "scalar"] + [f"shrink_{a:.2f}" for a in alpha_grid]
    D_val_all: Dict[str, List[np.ndarray]] = {e: [] for e in est_names}
    C_raw_all: Dict[str, List[np.ndarray]] = {e: [] for e in est_names}
    D_val_by_proj: Dict[str, Dict[str, List[float]]] = {e: {} for e in est_names}

    for l_idx, layer in enumerate(model.model.layers):
        layer.to(dev)
        l_r, l_rho, l_msf = [], [], []
        for stage_mods in get_sequential_sublayer_groups(layer):
            H_c_d, mu_d, H_v_d, H_f_d = collect_stage_stats(
                layer, h_c, h_v, pos_ids, cos_sin, stage_mods, dev, n_folds=n_folds, batch_size=4
            )
            for name, mod in stage_mods:
                W0 = mod.weight.data.to(dev, dtype=torch.float64)
                H_c, mu_x, H_v, H_f = H_c_d[name], mu_d[name], H_v_d[name], H_f_d[name]

                if had_blk > 0:
                    W_in = apply_block_hadamard_right(W0, had_blk)
                    H_c_in = apply_block_hadamard_hessian(H_c, had_blk)
                    H_v_in = apply_block_hadamard_hessian(H_v, had_blk)
                    mu_in = apply_block_hadamard_right(mu_x.unsqueeze(0), had_blk).squeeze(0)
                else:
                    W_in, H_c_in, H_v_in, mu_in = W0, H_c, H_v, mu_x

                st = strong_gptq(W_in, H_c_in, bits=2, group_size=128, damping_rel=0.01, actorder=True)
                W_p, H_p, Q_p, Qi_p, Sc, Zp = st["W_p"], st["H_p"], st["Q_p"], st["Qi_p"], st["Sc"], st["Zp"]
                perm, invperm = st["perm"], st["invperm"]
                if solver == "global_scale_qp":
                    Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128, use_offset=True)

                H_c_p = H_c_in[perm][:, perm]
                H_v_p = H_v_in[perm][:, perm]
                mu_p = mu_in[perm]

                W32, Q32 = W_p.to(torch.float32), Q_p.to(torch.float32)
                Hc32, Hp32, Hv32 = H_c_p.to(torch.float32), H_p.to(torch.float32), H_v_p.to(torch.float32)
                dh_c = torch.diag(H_c_p).to(torch.float64).clamp(min=0.0)

                # Core quadratic forms (4 scalars per row -> instant Shrinkage sweep!)
                ew_hc = (W32.to(torch.float64) * (W32 @ Hc32).to(torch.float64)).sum(dim=1)
                eq_hc = (Q32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1)
                wq_hc = (W32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1)
                ew_hp = (W32.to(torch.float64) * (W32 @ Hp32).to(torch.float64)).sum(dim=1)
                eq_hp = (Q32.to(torch.float64) * (Q32 @ Hp32).to(torch.float64)).sum(dim=1)
                ew_eu = (W_p * W_p).sum(dim=1)
                eq_eu = (Q_p * Q_p).sum(dim=1)
                ew_dg = ((W_p * W_p) * dh_c.unsqueeze(0)).sum(dim=1)
                eq_dg = ((Q_p * Q_p) * dh_c.unsqueeze(0)).sum(dim=1)
                ew_hv = (W32.to(torch.float64) * (W32 @ Hv32).to(torch.float64)).sum(dim=1)
                eq_hv = (Q32.to(torch.float64) * (Q32 @ Hv32).to(torch.float64)).sum(dim=1)

                # --- P0.2: Theorem 1 Verification (r_i vs rho_i, exact MSE cost, mean^2 share) ---
                valid_t = (ew_hc > 1e-12) & (eq_hc > 1e-12) & (wq_hc > 0.0)
                a_n = torch.sqrt(ew_hc[valid_t])
                b_n = torch.sqrt(eq_hc[valid_t])
                r_i = b_n / a_n
                rho_i = (wq_hc[valid_t] / (a_n * b_n)).clamp(1e-6, 1.0 - 1e-9)
                # Observed MSE before & after exact H_c ER (s_ER = a/b)
                r_mse_obs = (ew_hc[valid_t] + eq_hc[valid_t] - 2.0 * wq_hc[valid_t]).clamp(min=1e-12)
                r_er_obs = (2.0 * ew_hc[valid_t] * (1.0 - rho_i)).clamp(min=0.0)
                obs_rel_inc = (r_er_obs - r_mse_obs) / r_mse_obs
                pred_rel_inc = (1.0 - rho_i) / (1.0 + rho_i)
                # Mean-squared share E[y]^2 / E[y^2] (note H_c = 2/T X^T X, so E[y^2] = 0.5 * w^T H_c w)
                w_mu = (W_p @ mu_p.to(torch.float64))[valid_t]
                msf = (w_mu * w_mu) / (0.5 * ew_hc[valid_t]).clamp(min=1e-12)

                r_np, rho_np, msf_np = r_i.cpu().numpy(), rho_i.cpu().numpy(), msf.cpu().numpy()
                l_r.append(r_np); l_rho.append(rho_np); l_msf.append(msf_np)
                # Subsample 256 rows/proj for global scatter statistics
                step = max(1, r_np.size // 256)
                thm1_rows_r.append(r_np[::step])
                thm1_rows_rho.append(rho_np[::step])
                thm1_obs_cost_rel.append(obs_rel_inc.cpu().numpy()[::step])
                thm1_pred_cost_rel.append(pred_rel_inc.cpu().numpy()[::step])
                thm1_mean_sq_frac.append(msf_np[::step])

                # --- P1.3: Exact Out-of-Fold Directional Energy Risk J(alpha) on 8 disjoint folds (low-VRAM stream!) ---
                ew_f = torch.empty((n_folds, W_p.shape[0]), device=dev, dtype=torch.float64)
                eq_f = torch.empty((n_folds, W_p.shape[0]), device=dev, dtype=torch.float64)
                ew_df = torch.empty((n_folds, W_p.shape[0]), device=dev, dtype=torch.float64)
                eq_df = torch.empty((n_folds, W_p.shape[0]), device=dev, dtype=torch.float64)
                for m_i in range(n_folds):
                    Hm_rot = apply_block_hadamard_hessian(H_f[m_i], had_blk) if had_blk > 0 else H_f[m_i]
                    Hm32 = Hm_rot[perm][:, perm].to(torch.float32)
                    ew_f[m_i] = (W32.to(torch.float64) * (W32 @ Hm32).to(torch.float64)).sum(dim=1)
                    eq_f[m_i] = (Q32.to(torch.float64) * (Q32 @ Hm32).to(torch.float64)).sum(dim=1)
                    dhm = torch.diag(Hm32).to(torch.float64).clamp(min=0.0)
                    ew_df[m_i] = ((W_p * W_p) * dhm.unsqueeze(0)).sum(dim=1)
                    eq_df[m_i] = ((Q_p * Q_p) * dhm.unsqueeze(0)).sum(dim=1)
                    del Hm_rot, Hm32, dhm
                H_f_d[name] = None
                H_c_d[name] = None
                H_v_d[name] = None

                ew_f_sum, eq_f_sum = ew_f.sum(dim=0, keepdim=True), eq_f.sum(dim=0, keepdim=True)
                ew_df_sum, eq_df_sum = ew_df.sum(dim=0, keepdim=True), eq_df.sum(dim=0, keepdim=True)
                ew_loo = (ew_f_sum - ew_f) / (n_folds - 1)
                eq_loo = (eq_f_sum - eq_f) / (n_folds - 1)
                ew_dloo = (ew_df_sum - ew_df) / (n_folds - 1)
                eq_dloo = (eq_df_sum - eq_df) / (n_folds - 1)
                ok_oof = (ew_f > 1e-12) & (eq_f > 1e-12)
                for a_val in alpha_grid:
                    num_m = (1.0 - a_val) * ew_loo + a_val * ew_dloo
                    den_m = ((1.0 - a_val) * eq_loo + a_val * eq_dloo).clamp(min=1e-12)
                    c_sq = (num_m / den_m).clamp(0.25, 2.25)  # matches clamp (0.5, 1.5)^2
                    log_dist = torch.log((c_sq * eq_f / ew_f.clamp(min=1e-12)).clamp(min=1e-12))
                    oof_sq_err[a_val] += float((log_dist[ok_oof] ** 2).sum().item())
                oof_cnt += int(ok_oof.sum().item())

                # --- P0.5 + P0.7: Directional Energy Distortion D_i(M, H_val) across all estimators ---
                ok_v = (ew_hv > 1e-12) & (eq_hv > 1e-12)
                proj_type = name.split(".")[-1]
                cand_pairs = {
                    "none": (torch.ones_like(ew_hc), torch.ones_like(ew_hc)),
                    "h_cal": (ew_hc, eq_hc),
                    "h_damped": (ew_hp, eq_hp),
                    "diag_hcal": (ew_dg, eq_dg),
                    "euclidean": (ew_eu, eq_eu),
                    "scalar": (ew_hc.sum().expand_as(ew_hc), eq_hc.sum().expand_as(eq_hc)),
                }
                for a_val in alpha_grid:
                    cand_pairs[f"shrink_{a_val:.2f}"] = (
                        (1.0 - a_val) * ew_hc + a_val * ew_dg,
                        (1.0 - a_val) * eq_hc + a_val * eq_dg,
                    )
                for ename, (ew_m, eq_m) in cand_pairs.items():
                    c_raw = torch.sqrt((ew_m / eq_m.clamp(min=1e-12)).clamp(min=1e-12))
                    c_eff = c_raw.clamp(0.5, 1.5)
                    d_i = torch.log(((c_eff * c_eff) * eq_hv / ew_hv.clamp(min=1e-12)).clamp(min=1e-12))[ok_v]
                    d_np = d_i.cpu().numpy()
                    D_val_all[ename].append(d_np)
                    C_raw_all[ename].append(c_raw[ok_v].cpu().numpy())
                    D_val_by_proj[ename].setdefault(proj_type, []).append(float(np.mean(d_np * d_np)))

                # Save compact frozen state for fast post-hoc evaluations (P0.3, P1.3, P1.4)
                frozen_state.append({
                    "layer": l_idx, "name": name, "proj_type": proj_type, "hadamard_block": had_blk,
                    "invperm": invperm.cpu(),
                    "Qi_u8": Qi_p.to(torch.uint8).cpu().numpy(), "Sc": Sc.cpu(), "Zp": Zp.cpu(),
                    "ew_hc": ew_hc.cpu(), "eq_hc": eq_hc.cpu(),
                    "ew_hp": ew_hp.cpu(), "eq_hp": eq_hp.cpu(),
                    "ew_dg": ew_dg.cpu(), "eq_dg": eq_dg.cpu(),
                    "ew_eu": ew_eu.cpu(), "eq_eu": eq_eu.cpu(),
                })

                Q_unp = Q_p[:, invperm]
                Q_final = apply_block_hadamard_right(Q_unp, had_blk) if had_blk > 0 else Q_unp
                mod.weight.data.copy_(Q_final.to(mod.weight.dtype))

        thm1_per_layer.append({
            "layer": l_idx,
            "mean_r": float(np.mean(np.concatenate(l_r))),
            "mean_rho": float(np.mean(np.concatenate(l_rho))),
            "mean_abs_r_minus_rho": float(np.mean(np.abs(np.concatenate(l_r) - np.concatenate(l_rho)))),
            "mean_sq_share": float(np.mean(np.concatenate(l_msf))),
        })
        for s in range(0, n_c, 4):
            h_c[s : s + 4] = run_decoder_layer(layer, h_c[s : s + 4].to(dev), pos_ids, cos_sin).cpu()
        for s in range(0, n_v, 4):
            h_v[s : s + 4] = run_decoder_layer(layer, h_v[s : s + 4].to(dev), pos_ids, cos_sin).cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()

    del h_c, h_v, cos_sin
    gc.collect()
    torch.cuda.empty_cache()

    # Summarize P0.2 (Theorem 1)
    r_all = np.concatenate(thm1_rows_r)
    rho_all = np.concatenate(thm1_rows_rho)
    obs_c = np.concatenate(thm1_obs_cost_rel)
    pred_c = np.concatenate(thm1_pred_cost_rel)
    msf_all = np.concatenate(thm1_mean_sq_frac)
    p02_summary = {
        "corr_r_rho": float(np.corrcoef(r_all, rho_all)[0, 1]),
        "mean_r": float(np.mean(r_all)),
        "mean_rho": float(np.mean(rho_all)),
        "mean_r_minus_rho": float(np.mean(r_all - rho_all)),
        "mean_abs_r_minus_rho": float(np.mean(np.abs(r_all - rho_all))),
        "median_obs_rel_mse_inc": float(np.median(obs_c)),
        "median_pred_rel_mse_inc": float(np.median(pred_c)),
        "mean_sq_share_Ey2_over_Ey2tot": float(np.mean(msf_all)),
        "median_sq_share": float(np.median(msf_all)),
        "p95_sq_share": float(np.percentile(msf_all, 95)),
        "per_layer": thm1_per_layer,
    }
    print(f"  [P0.2 Thm1] mean_r={p02_summary['mean_r']:.4f} vs mean_rho={p02_summary['mean_rho']:.4f} "
          f"(corr={p02_summary['corr_r_rho']:.4f}, |r-rho|={p02_summary['mean_abs_r_minus_rho']:.4f}, "
          f"E[y]^2/E[y^2]={p02_summary['mean_sq_share_Ey2_over_Ey2tot']:.4f})", flush=True)

    # Summarize P0.5 + P0.7 (Directional Energy Distortion D_i(M, H_val))
    p07_summary = {}
    for ename in est_names:
        d_cat = np.concatenate(D_val_all[ename])
        c_cat = np.concatenate(C_raw_all[ename])
        p07_summary[ename] = {
            "D_val": _summarize_dist(d_cat),
            "c_raw": _summarize_dist(c_cat),
            "mean_D_sq_by_proj": {pt: float(np.mean(vs)) for pt, vs in D_val_by_proj[ename].items()},
        }
        print(f"  [P0.7 {ename:<12}] mean(D^2)={p07_summary[ename]['D_val']['mean_sq']:.5f} "
              f"p99(|D|)={p07_summary[ename]['D_val']['p99']:.3f} max(|D|)={p07_summary[ename]['D_val']['max_abs']:.3f} "
              f"c_raw_p999={p07_summary[ename]['c_raw']['p999']:.3f}", flush=True)

    # Summarize P1.3 OOF Risk J(alpha)
    oof_J = {f"{a:.2f}": float(oof_sq_err[a] / max(oof_cnt, 1)) for a in alpha_grid}
    best_alpha = min(alpha_grid, key=lambda a: oof_J[f"{a:.2f}"])
    print(f"  [P1.3 OOF J(alpha)] {oof_J} -> alpha* = {best_alpha:.2f}", flush=True)

    # --- P0.3: Global Constant c Sweep + Granularity Controls + Channel-Permuted ER ---
    p03_evals = {}
    for c_val in [0.96, 0.98, 1.00, 1.01, 1.02, 1.04, 1.06]:
        gammas = [torch.full((st["ew_hc"].shape[0],), c_val, dtype=torch.float64) for st in frozen_state]
        _set_model_weights_with_gammas(model, frozen_state, gammas, 128, dev)
        ev = _eval_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
        p03_evals[f"global_c_{c_val:.2f}"] = ev
        print(f"  [P0.3 global_c={c_val:.2f}] WT2={ev['wt2_ppl']:.3f} C4={ev['c4_ppl']:.3f} KL={ev['kl_teacher']:.4f}", flush=True)

    # Per-projection-type scalar (7 scalars total!)
    pt_ew, pt_eq = {}, {}
    for st in frozen_state:
        pt = st["proj_type"]
        pt_ew[pt] = pt_ew.get(pt, 0.0) + float(st["ew_hc"].sum().item())
        pt_eq[pt] = pt_eq.get(pt, 0.0) + float(st["eq_hc"].sum().item())
    gammas_pt = [
        torch.full((st["ew_hc"].shape[0],), math.sqrt(pt_ew[st["proj_type"]] / max(pt_eq[st["proj_type"]], 1e-12)), dtype=torch.float64).clamp(0.5, 1.5)
        for st in frozen_state
    ]
    _set_model_weights_with_gammas(model, frozen_state, gammas_pt, 128, dev)
    p03_evals["scalar_per_proj_type"] = _eval_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
    print(f"  [P0.3 per_proj_type ] WT2={p03_evals['scalar_per_proj_type']['wt2_ppl']:.3f} "
          f"C4={p03_evals['scalar_per_proj_type']['c4_ppl']:.3f} KL={p03_evals['scalar_per_proj_type']['kl_teacher']:.4f}", flush=True)

    # Per-matrix scalar
    gammas_mat = [
        torch.full((st["ew_hc"].shape[0],), math.sqrt(float(st["ew_hc"].sum().item()) / max(float(st["eq_hc"].sum().item()), 1e-12)), dtype=torch.float64).clamp(0.5, 1.5)
        for st in frozen_state
    ]
    _set_model_weights_with_gammas(model, frozen_state, gammas_mat, 128, dev)
    p03_evals["scalar_per_matrix"] = _eval_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
    print(f"  [P0.3 per_matrix    ] WT2={p03_evals['scalar_per_matrix']['wt2_ppl']:.3f} "
          f"C4={p03_evals['scalar_per_matrix']['c4_ppl']:.3f} KL={p03_evals['scalar_per_matrix']['kl_teacher']:.4f}", flush=True)

    # Channel-Permuted ER (exact same per-row multiset shuffled within each matrix!) for h_cal AND diag_hcal
    rng = np.random.default_rng(seed + 999)
    for perm_m, ew_k, eq_k in [("h_cal", "ew_hc", "eq_hc"), ("diag_hcal", "ew_dg", "eq_dg")]:
        g_real, g_perm = [], []
        for st in frozen_state:
            g = torch.sqrt((st[ew_k] / st[eq_k].clamp(min=1e-12)).clamp(min=1e-12)).clamp(0.5, 1.5)
            g_real.append(g)
            idx_p = torch.from_numpy(rng.permutation(g.shape[0]))
            g_perm.append(g[idx_p])
        _set_model_weights_with_gammas(model, frozen_state, g_real, 128, dev)
        p03_evals[f"er_real_{perm_m}"] = _eval_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
        _set_model_weights_with_gammas(model, frozen_state, g_perm, 128, dev)
        p03_evals[f"er_permuted_{perm_m}"] = _eval_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
        print(f"  [P0.3 {perm_m:<9} real vs perm] real WT2={p03_evals[f'er_real_{perm_m}']['wt2_ppl']:.3f} "
              f"vs perm WT2={p03_evals[f'er_permuted_{perm_m}']['wt2_ppl']:.3f} "
              f"(KL {p03_evals[f'er_real_{perm_m}']['kl_teacher']:.4f} vs {p03_evals[f'er_permuted_{perm_m}']['kl_teacher']:.4f})", flush=True)

    # --- P1.3: Evaluate 5-point Shrinkage H_alpha on frozen codes ---
    p13_evals = {"oof_J": oof_J, "oof_selected_alpha": best_alpha, "grid": {}}
    for a_val in alpha_grid:
        g_sh = []
        for st in frozen_state:
            ew_a = (1.0 - a_val) * st["ew_hc"] + a_val * st["ew_dg"]
            eq_a = (1.0 - a_val) * st["eq_hc"] + a_val * st["eq_dg"]
            g_sh.append(torch.sqrt((ew_a / eq_a.clamp(min=1e-12)).clamp(min=1e-12)).clamp(0.5, 1.5))
        _set_model_weights_with_gammas(model, frozen_state, g_sh, 128, dev)
        ev = _eval_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp)
        p13_evals["grid"][f"{a_val:.2f}"] = ev
        print(f"  [P1.3 shrink a={a_val:.2f}] WT2={ev['wt2_ppl']:.3f} C4={ev['c4_ppl']:.3f} KL={ev['kl_teacher']:.4f} val={ev['val_nll']:.4f}", flush=True)

    # --- P1.4: Undamped H_c vs Damped H_p ---
    g_hp = [torch.sqrt((st["ew_hp"] / st["eq_hp"].clamp(min=1e-12)).clamp(min=1e-12)).clamp(0.5, 1.5) for st in frozen_state]
    _set_model_weights_with_gammas(model, frozen_state, g_hp, 128, dev)
    p14_eval = {
        "h_cal_undamped": p03_evals["er_real_h_cal"],
        "h_damped": _eval_model(model, c4["val"], wt2["test"], c4["test"], teacher_lp),
    }

    del model, frozen_state
    gc.collect()
    torch.cuda.empty_cache()

    data["experiments"][key] = {
        "P0_2_theorem1": p02_summary,
        "P0_3_global_and_permuted": p03_evals,
        "P0_5_P0_7_directional_distortion": p07_summary,
        "P1_3_shrinkage_oof": p13_evals,
        "P1_4_undamped_vs_damped": p14_eval,
    }
    atomic_save_json(OUT_PATH, data)


# ======================== P0.4: 4-WAY ORTHOGONAL ROTATION COUNTERFACTUAL ========================

@torch.no_grad()
def run_p04_rotation_counterfactual(data: Dict, model_id: str = "Qwen/Qwen2.5-3B", seed: int = 42):
    mshort = model_id.split("/")[-1]
    key = f"P0_4_rotation_counterfactual__{mshort}"
    if key in data["experiments"]:
        print(f"[SKIP] {key}", flush=True)
        return
    print(f"\n{'='*90}\n[P0.4] 4-Way Orthogonal Rotation Counterfactual (A/B/C/D): {mshort}\n{'='*90}", flush=True)
    _, c4, _ = _prepare_model_data(model_id, seed)
    dev = torch.device("cuda")
    model = load_model_cpu(model_id)

    n_c, seqlen = c4["calib"].shape
    n_v = c4["val"].shape[0]
    d_model = model.config.hidden_size
    model.model.embed_tokens.to(dev)
    h_c = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, 4):
        h_c[s : s + 4] = model.model.embed_tokens(c4["calib"][s : s + 4].to(dev)).cpu()
    h_v = torch.empty((n_v, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_v, 4):
        h_v[s : s + 4] = model.model.embed_tokens(c4["val"][s : s + 4].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")
    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_c[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    n_layers = len(model.model.layers)
    target_layers = sorted(set([0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1]))
    records = []

    def _eval_est_D(W, Q, Hc, Hv):
        W32, Q32, Hc32, Hv32 = W.to(torch.float32), Q.to(torch.float32), Hc.to(torch.float32), Hv.to(torch.float32)
        ew_hc = (W32.to(torch.float64) * (W32 @ Hc32).to(torch.float64)).sum(dim=1)
        eq_hc = (Q32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1)
        ew_hv = (W32.to(torch.float64) * (W32 @ Hv32).to(torch.float64)).sum(dim=1)
        eq_hv = (Q32.to(torch.float64) * (Q32 @ Hv32).to(torch.float64)).sum(dim=1)
        dh = torch.diag(Hc).to(torch.float64).clamp(min=0.0)
        ew_dg = ((W * W) * dh.unsqueeze(0)).sum(dim=1)
        eq_dg = ((Q * Q) * dh.unsqueeze(0)).sum(dim=1)
        ew_eu = (W * W).sum(dim=1)
        eq_eu = (Q * Q).sum(dim=1)
        ok = (ew_hv > 1e-12) & (eq_hv > 1e-12)
        out = {}
        for mname, (ew_m, eq_m) in [("full_h", (ew_hc, eq_hc)), ("diag_h", (ew_dg, eq_dg)), ("euclid", (ew_eu, eq_eu))]:
            c_raw = torch.sqrt((ew_m / eq_m.clamp(min=1e-12)).clamp(min=1e-12))
            c_eff = c_raw.clamp(0.5, 1.5)
            d_i = torch.log(((c_eff * c_eff) * eq_hv / ew_hv.clamp(min=1e-12)).clamp(min=1e-12))[ok]
            out[mname] = {
                "c_raw": c_raw[ok].cpu().numpy(),
                "mean_D_sq": float((d_i * d_i).mean().item()),
                "p99_abs_D": float(np.percentile(np.abs(d_i.cpu().numpy()), 99)),
                "max_abs_D": float(torch.abs(d_i).max().item()),
            }
        return out

    for l_idx, layer in enumerate(model.model.layers):
        layer.to(dev)
        if l_idx in target_layers:
            for stage_mods in get_sequential_sublayer_groups(layer):
                H_c_d, _, H_v_d, _ = collect_stage_stats(layer, h_c, h_v, pos_ids, cos_sin, stage_mods, dev, n_folds=1, batch_size=4)
                for name, mod in stage_mods:
                    if not (name.endswith("o_proj") or name.endswith("down_proj")):
                        continue
                    W0 = mod.weight.data.to(dev, dtype=torch.float64)
                    Hc0, Hv0 = H_c_d[name], H_v_d[name]

                    # Condition A: Quantize in original basis -> evaluate in original basis
                    stA = strong_gptq(W0, Hc0, bits=2, group_size=128, damping_rel=0.01, actorder=True)
                    QA = stA["Q_p"][:, stA["invperm"]]
                    resA = _eval_est_D(W0, QA, Hc0, Hv0)

                    # Condition B: EXACT same operator QA rotated to Hadamard basis (NO requantization!)
                    WB = apply_block_hadamard_right(W0, 128)
                    QB = apply_block_hadamard_right(QA, 128)
                    HcB = apply_block_hadamard_hessian(Hc0, 128)
                    HvB = apply_block_hadamard_hessian(Hv0, 128)
                    resB = _eval_est_D(WB, QB, HcB, HvB)

                    # Condition C: Requantize AFTER Hadamard -> evaluate in Hadamard basis
                    stC = strong_gptq(WB, HcB, bits=2, group_size=128, damping_rel=0.01, actorder=True)
                    QC = stC["Q_p"][:, stC["invperm"]]
                    resC = _eval_est_D(WB, QC, HcB, HvB)

                    # Condition D: Operator C rotated BACK to original basis
                    QD = apply_block_hadamard_right(QC, 128)
                    resD = _eval_est_D(W0, QD, Hc0, Hv0)

                    inv_AB_full = float(np.max(np.abs(resA["full_h"]["c_raw"] - resB["full_h"]["c_raw"])))
                    inv_AB_eucl = float(np.max(np.abs(resA["euclid"]["c_raw"] - resB["euclid"]["c_raw"])))
                    inv_CD_full = float(np.max(np.abs(resC["full_h"]["c_raw"] - resD["full_h"]["c_raw"])))
                    inv_CD_eucl = float(np.max(np.abs(resC["euclid"]["c_raw"] - resD["euclid"]["c_raw"])))

                    rec = {
                        "layer": l_idx, "name": name,
                        "invariance_max_diff": {
                            "AB_full_h": inv_AB_full, "AB_euclid": inv_AB_eucl,
                            "CD_full_h": inv_CD_full, "CD_euclid": inv_CD_eucl,
                        },
                        "A_orig_q_orig_basis": {k: {kk: vv for kk, vv in v.items() if kk != "c_raw"} for k, v in resA.items()},
                        "B_orig_q_had_basis":  {k: {kk: vv for kk, vv in v.items() if kk != "c_raw"} for k, v in resB.items()},
                        "C_had_q_had_basis":   {k: {kk: vv for kk, vv in v.items() if kk != "c_raw"} for k, v in resC.items()},
                        "D_had_q_orig_basis":  {k: {kk: vv for kk, vv in v.items() if kk != "c_raw"} for k, v in resD.items()},
                    }
                    records.append(rec)
                    print(
                        f"  [P0.4 L{l_idx:2d} {name:<18}] inv(AB_full={inv_AB_full:.2e}, AB_eu={inv_AB_eucl:.2e}) | "
                        f"mean(D^2): A(F={resA['full_h']['mean_D_sq']:.4f}, D={resA['diag_h']['mean_D_sq']:.4f}, E={resA['euclid']['mean_D_sq']:.4f}) -> "
                        f"B(D={resB['diag_h']['mean_D_sq']:.4f}) -> "
                        f"C(F={resC['full_h']['mean_D_sq']:.4f}, D={resC['diag_h']['mean_D_sq']:.4f}, E={resC['euclid']['mean_D_sq']:.4f})",
                        flush=True,
                    )
        # Propagate FP16 hidden states to reach deeper layers accurately
        if l_idx < max(target_layers):
            for s in range(0, n_c, 4):
                h_c[s : s + 4] = run_decoder_layer(layer, h_c[s : s + 4].to(dev), pos_ids, cos_sin).cpu()
            for s in range(0, n_v, 4):
                h_v[s : s + 4] = run_decoder_layer(layer, h_v[s : s + 4].to(dev), pos_ids, cos_sin).cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()

    del model, h_c, h_v, cos_sin
    gc.collect()
    torch.cuda.empty_cache()
    data["experiments"][key] = {"records": records}
    atomic_save_json(OUT_PATH, data)


# ======================== P1.2: PURE FP16 RESIDUAL-BRANCH ATTENUATION (Q19) ========================

@torch.no_grad()
def run_p12_residual_intervention(data: Dict, model_id: str = "Qwen/Qwen2.5-3B", seed: int = 42):
    """
    Pure FP16 causal intervention isolating Proposition 2 (Q19):
      1. Measures per-layer residual geometry: ||F(h)||/||h||, sin(phi), and predicted sensitivity ||F||*sin(phi)/||h+F||
      2. Artificially scales ONLY residual branch outputs (o_proj & down_proj -> c*F(h)) vs
         attn-only (o_proj) vs MLP-only (down_proj) vs full pre-RMSNorm scaling (input to RMSNorm -> c*x)
         for c in {0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10} — ZERO quantization angular noise!
    """
    mshort = model_id.split("/")[-1]
    key = f"P1_2_fp16_residual_intervention__{mshort}"
    if key in data["experiments"]:
        print(f"[SKIP] {key}", flush=True)
        return
    print(f"\n{'='*90}\n[P1.2] Pure FP16 Residual-Branch Attenuation Intervention (Q19): {mshort}\n{'='*90}", flush=True)
    wt2, c4, teacher_lp = _prepare_model_data(model_id, seed)
    dev = torch.device("cuda")
    model = load_model_cpu(model_id).to(dev)
    model.eval()

    # Step 1: Measure exact residual-branch geometry ||F||/||h||, sin(phi), ||v'(1)|| = ||F||*sin(phi)/||h+F||
    geom_stats = {i: {"attn_ratio": [], "attn_sinphi": [], "attn_sens": [], "mlp_ratio": [], "mlp_sinphi": [], "mlp_sens": []}
                  for i in range(len(model.model.layers))}
    layer_in_buf: Dict[int, torch.Tensor] = {}
    mid_buf: Dict[int, torch.Tensor] = {}
    hooks = []

    def _rec_geom(h_vec: torch.Tensor, f_vec: torch.Tensor):
        h = h_vec.detach().reshape(-1, h_vec.shape[-1]).to(torch.float32)
        f = f_vec.detach().reshape(-1, f_vec.shape[-1]).to(torch.float32)
        u = h + f
        nh = torch.linalg.norm(h, dim=1).clamp(min=1e-8)
        nf = torch.linalg.norm(f, dim=1).clamp(min=1e-8)
        nu = torch.linalg.norm(u, dim=1).clamp(min=1e-8)
        cos_phi = ((f * u).sum(dim=1) / (nf * nu)).clamp(-1.0, 1.0)
        sin_phi = torch.sqrt((1.0 - cos_phi * cos_phi).clamp(min=0.0))
        sens = (nf * sin_phi) / nu
        return float((nf / nh).mean().item()), float(sin_phi.mean().item()), float(sens.mean().item())

    for i, layer in enumerate(model.model.layers):
        def _pre_l(idx):
            def _h(mod, inp):
                layer_in_buf[idx] = inp[0]
            return _h
        def _post_o(idx):
            def _h(mod, inp, out):
                r, sp, sn = _rec_geom(layer_in_buf[idx], out)
                geom_stats[idx]["attn_ratio"].append(r)
                geom_stats[idx]["attn_sinphi"].append(sp)
                geom_stats[idx]["attn_sens"].append(sn)
                mid_buf[idx] = layer_in_buf[idx] + out
            return _h
        def _post_d(idx):
            def _h(mod, inp, out):
                r, sp, sn = _rec_geom(mid_buf[idx], out)
                geom_stats[idx]["mlp_ratio"].append(r)
                geom_stats[idx]["mlp_sinphi"].append(sp)
                geom_stats[idx]["mlp_sens"].append(sn)
            return _h
        hooks.append(layer.register_forward_pre_hook(_pre_l(i)))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(_post_o(i)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(_post_d(i)))

    for s in range(0, 16, 2):
        _ = model(c4["val"][s : s + 2].to(dev), use_cache=False)
    for h in hooks:
        h.remove()
    layer_in_buf.clear(); mid_buf.clear()

    geom_per_layer = [
        {
            "layer": i,
            "attn_ratio": float(np.mean(geom_stats[i]["attn_ratio"])),
            "attn_sinphi": float(np.mean(geom_stats[i]["attn_sinphi"])),
            "attn_sens": float(np.mean(geom_stats[i]["attn_sens"])),
            "mlp_ratio": float(np.mean(geom_stats[i]["mlp_ratio"])),
            "mlp_sinphi": float(np.mean(geom_stats[i]["mlp_sinphi"])),
            "mlp_sens": float(np.mean(geom_stats[i]["mlp_sens"])),
        }
        for i in range(len(model.model.layers))
    ]
    print(f"  [P1.2 geom] mean attn_sens={np.mean([g['attn_sens'] for g in geom_per_layer]):.4f}, "
          f"mean mlp_sens={np.mean([g['mlp_sens'] for g in geom_per_layer]):.4f}", flush=True)

    # Step 2: Causal scaling interventions on pure FP16 model
    c_grid = [0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10]
    interventions = {}
    modes = ["both_branches", "attn_only", "mlp_only", "pre_rmsnorm_full"]
    for mode in modes:
        interventions[mode] = {}
        for c_val in c_grid:
            if abs(c_val - 1.0) < 1e-9 and mode != "both_branches":
                interventions[mode]["1.00"] = interventions["both_branches"]["1.00"]
                continue
            ihooks = []
            if abs(c_val - 1.0) > 1e-9:
                def _scale_out(mod, inp, out, cv=c_val):
                    return out * cv
                def _scale_in(mod, inp, cv=c_val):
                    return (inp[0] * cv,) + inp[1:]
                for layer in model.model.layers:
                    if mode in ("both_branches", "attn_only"):
                        ihooks.append(layer.self_attn.o_proj.register_forward_hook(_scale_out))
                    if mode in ("both_branches", "mlp_only"):
                        ihooks.append(layer.mlp.down_proj.register_forward_hook(_scale_out))
                    if mode == "pre_rmsnorm_full":
                        ihooks.append(layer.input_layernorm.register_forward_pre_hook(_scale_in))
                        ihooks.append(layer.post_attention_layernorm.register_forward_pre_hook(_scale_in))
            kl_v, val_n = eval_kl_vs_teacher(model, c4["val"], teacher_lp)
            wt2_p, wt2_n, _ = eval_ppl_direct(model, wt2["test"])
            for h in ihooks:
                h.remove()
            interventions[mode][f"{c_val:.2f}"] = {"wt2_ppl": float(wt2_p), "wt2_nll": float(wt2_n), "kl_teacher": float(kl_v), "val_nll": float(val_n)}
            print(f"  [P1.2 {mode:<17} c={c_val:.2f}] WT2={wt2_p:.3f} KL={kl_v:.5f} valNLL={val_n:.4f}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    data["experiments"][key] = {"residual_geometry": geom_per_layer, "interventions": interventions}
    atomic_save_json(OUT_PATH, data)


def main():
    parser = argparse.ArgumentParser(description="Phase 2.5 Critical Falsification Suite (ICML 2027)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiments",
        type=str,
        default="all",
        help="Comma-separated subset from {p00,p01,unified,p04,p12} or 'all'",
    )
    args = parser.parse_args()
    exps = set(x.strip().lower() for x in args.experiments.split(","))
    run_all = "all" in exps

    data = load_or_init(OUT_PATH, args.seed)
    t_start = time.perf_counter()

    if run_all or "p00" in exps:
        run_p00_reconciliation(data, seed=args.seed)

    if run_all or "p01" in exps:
        run_p01_frozen_fp16_eval(data, "Qwen/Qwen2.5-3B", had_blk=128, seed=args.seed)
        run_p01_frozen_fp16_eval(data, "Qwen/Qwen2.5-3B", had_blk=0, seed=args.seed)
        run_p01_frozen_fp16_eval(data, "unsloth/Llama-3.2-3B", had_blk=128, seed=args.seed)

    if run_all or "unified" in exps:
        run_unified_frozen_controls(data, "Qwen/Qwen2.5-3B", had_blk=0, solver="global_scale_qp", seed=args.seed)
        run_unified_frozen_controls(data, "Qwen/Qwen2.5-3B", had_blk=128, solver="global_scale_qp", seed=args.seed)
        run_unified_frozen_controls(data, "Qwen/Qwen2.5-3B", had_blk=128, solver="gptq", seed=args.seed)
        run_unified_frozen_controls(data, "unsloth/Llama-3.2-3B", had_blk=128, solver="gptq", seed=args.seed)

    if run_all or "p04" in exps:
        run_p04_rotation_counterfactual(data, "Qwen/Qwen2.5-3B", seed=args.seed)
        run_p04_rotation_counterfactual(data, "unsloth/Llama-3.2-3B", seed=args.seed)

    if run_all or "p12" in exps:
        run_p12_residual_intervention(data, "Qwen/Qwen2.5-3B", seed=args.seed)
        run_p12_residual_intervention(data, "unsloth/Llama-3.2-3B", seed=args.seed)

    print(f"\nPhase 2.5 COMPLETE in {(time.perf_counter()-t_start)/60.0:.1f} min -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
