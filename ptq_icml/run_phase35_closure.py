#!/usr/bin/env python3
"""
Phase 3.5 Technical Closure Suite (GPT-6.3 Astra Etapa A: A1, A2/D11, A3, A4).

STRICTLY DEVELOPMENT MODELS ONLY (Qwen2.5-3B, Llama-3.2-3B, exploratory Qwen2.5-7B).
Reserved confirmatory models (Llama-3.1-8B, Qwen2.5-14B) are NEVER accessed here.

Blocks (atomic checkpointing after every block -> ptq_icml/results/phase35_closure.json):
  - A1_diagnostics_and_transfer:
      * Qwen2.5-3B unrot QP & had128 QP:
          - Out-of-sample DC diagnostic (fit on mom_c4, evaluate on mom_val) vs oracle_refit_on_eval
            for BOTH ER and C-SUR!
          - Layer & projection-type breakdown of r_j = log(gamma_WT2) - log(gamma_C4)
            (signed median, A-weighted mean, p05/p95, Gate/Up breakdown) + split-half D_within in BOTH C4 and WT2!
          - Matched-per-module random-1% disabling control (3 seeds) matching exact per-module counts
            disabled by global top-1% DC and top-1% NSR on unrot Qwen2.5-3B!
          - Bitwise identity verification torch.equal(W_base_bf16, W_id_bf16) + 5 artifact SHA-256 hashes.
  - A2_D11_swiglu (LAST mechanistic experiment):
      * Qwen2.5-3B had128 QP & Llama-3.2-3B had128 GPTQ:
          - Base, Gate-only, Up-only, Gate+Up, All (exact per-window loss_sums preserved!)
          - Internal interaction J_GU = I_GateUp - I_Gate - I_Up on WT2 & C4 NLL
          - Direct SwiGLU product gain a_{h,j}^{(v)} = Cov(h_fp, h_v)/Var(h_fp) on shared BF16 teacher inputs
            compared against naive linear product a_g * a_u, per layer and overall!
  - A3_qwen7b_confirmatory_dryrun:
      * Full Phase 4 confirmatory codepath (ZERO model.to(dev)!) on Qwen2.5-7B had128 Strong GPTQ (seed=101):
          - Clean isolated `stream_only` VRAM & wall-clock benchmark (explicit torch.cuda.synchronize(), ZERO Sigma)
            verifying < 2 GiB additional VRAM!
          - Bitwise identity torch.equal(W_base_bf16, W_id_bf16) across all 196 projections + 5 SHA-256 hashes!
          - Layer-wise evaluation of Base, Global-1.05, ER-cent, C-SUR on full WT2 & 128 C4 windows,
            saving per-window loss_sums & valid_tokens, Top-1, BF16 teacher agreement, and chunked KL!
  - A4_block_length_audit:
      * Lag-1..8 window NLL autocorrelations + paired_circular_mbb (B=49,999, PCG64, seed=271828)
        sensitivity across block in {1, 4, 8, 16} on Qwen-3B, Llama-3B, and Qwen-7B to justify freezing block=8!
"""

import gc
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
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from ptq_icml.confirmatory_engine import (
    build_c4_document_manifest,
    collect_gptq_hessian_only,
    compute_artifact_hashes,
    compute_kl_from_final_hidden,
    eval_model_layerwise,
    materialize_tokens_from_manifest,
    paired_circular_mbb,
    reconstruct_weight_canonical_chunked,
    strong_gptq_lowmem,
    update_streaming_tiled,
    window_autocorrelations,
)
from ptq_icml.data import (
    get_sequential_sublayer_groups,
    load_c4_splits,
    load_model_cpu,
    load_tokenizer,
    load_wt2_splits,
)
from ptq_icml.metrics import get_repro_metadata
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

OUT_PATH = Path("/home/kaiky/ann-ip/ptq_icml/results/phase35_closure.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


# ======================== EXACT MASKED LAYER FORWARD HELPER ========================

def _build_mask_context(model: nn.Module, h_probe: torch.Tensor, dev: torch.device):
    seqlen = h_probe.shape[1]
    cache_pos = torch.arange(seqlen, device=dev)
    pos_ids = cache_pos.unsqueeze(0)
    model.model.rotary_emb.to(dev)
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
    cm = {"full_attention": create_causal_mask(**mask_kwargs)}
    if getattr(model.model, "has_sliding_layers", False):
        cm["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    return cache_pos, pos_ids, cos_sin, cm


@torch.no_grad()
def _run_layer_exact(layer: nn.Module, hb: torch.Tensor, cache_pos, pos_ids, cos_sin, cm) -> torch.Tensor:
    bsz = hb.shape[0]
    attn_type = getattr(layer, "attention_type", "full_attention")
    mask_full = cm.get(attn_type, cm["full_attention"])
    mask_b = mask_full[:bsz] if (torch.is_tensor(mask_full) and mask_full.shape[0] != bsz) else mask_full
    pos_b = pos_ids.expand(bsz, -1)
    cos_b = (cos_sin[0].expand(bsz, -1, -1), cos_sin[1].expand(bsz, -1, -1))
    out = layer(hb, attention_mask=mask_b, position_ids=pos_b, cache_position=cache_pos, position_embeddings=cos_b)
    return out[0] if isinstance(out, tuple) else out


# ======================== COMPACT QUANTIZE + STREAM COLLECTOR FOR DEV CELLS ========================

@torch.no_grad()
def quantize_dev_cell_with_splits(
    model_id: str,
    had_blk: int,
    solver: str,
    c4_calib: torch.Tensor,
    c4_val: torch.Tensor,
    wt2_calib: torch.Tensor,
    collect_swiglu_product: bool = False,
    batch_size: int = 2,
) -> Tuple[nn.Module, List[Dict], Dict]:
    """
    Canonical dev quantizer + O(d_out) FP64 streaming moments (including BOTH C4 split-halves
    and WT2 split-halves, plus optional exact D11 SwiGLU product-gain streaming!).
    Also verifies bitwise identity torch.equal(W_base_bf16, W_id_bf16) on every projection!
    """
    dev = torch.device("cuda")
    model = load_model_cpu(model_id)
    model.eval()
    d_model = model.config.hidden_size
    n_c, seqlen = c4_calib.shape
    n_w = wt2_calib.shape[0]
    n_v = c4_val.shape[0]

    def _embed(ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty((ids.shape[0], ids.shape[1], d_model), dtype=torch.bfloat16, device="cpu")
        for s in range(0, ids.shape[0], batch_size):
            out[s : s + batch_size] = model.model.embed_tokens(ids[s : s + batch_size].to(dev)).cpu()
        return out

    model.model.embed_tokens.to(dev)
    h_c_quant = _embed(c4_calib)
    h_c_fp = h_c_quant.clone()
    h_w_fp = _embed(wt2_calib)
    h_v_fp = _embed(c4_val)
    model.model.embed_tokens.to("cpu")

    cache_pos, pos_ids, cos_sin, cm = _build_mask_context(model, h_c_quant[:batch_size].to(dev), dev)

    states: List[Dict] = []
    base_weights_for_hash: List[torch.Tensor] = []
    bitwise_all_exact = True
    swiglu_layer_stats: List[Dict] = []

    half_c = n_c // 2
    half_w = n_w // 2

    for l_idx, layer in enumerate(model.model.layers):
        t_l = time.perf_counter()
        layer.to(dev)
        orig_w, orig_b = {}, {}
        all_mods = []
        for grp in get_sequential_sublayer_groups(layer):
            for name, mod in grp:
                all_mods.append((name, mod))
                orig_w[name] = mod.weight.data.clone()
                orig_b[name] = mod.bias.data.clone().cpu() if mod.bias is not None else None

        # Advance BF16 teacher hidden states BEFORE quantizing
        h_c_fp_next = torch.empty_like(h_c_fp)
        for s in range(0, n_c, batch_size):
            h_c_fp_next[s : s + batch_size] = _run_layer_exact(layer, h_c_fp[s : s + batch_size].to(dev), cache_pos, pos_ids, cos_sin, cm).cpu()
        h_w_fp_next = torch.empty_like(h_w_fp)
        for s in range(0, n_w, batch_size):
            h_w_fp_next[s : s + batch_size] = _run_layer_exact(layer, h_w_fp[s : s + batch_size].to(dev), cache_pos, pos_ids, cos_sin, cm).cpu()
        h_v_fp_next = torch.empty_like(h_v_fp)
        for s in range(0, n_v, batch_size):
            h_v_fp_next[s : s + batch_size] = _run_layer_exact(layer, h_v_fp[s : s + batch_size].to(dev), cache_pos, pos_ids, cos_sin, cm).cpu()

        # Quantize sequentially using quantized propagation (identical to Phase 3!)
        layer_q_meta = {}
        for grp in get_sequential_sublayer_groups(layer):
            H_map = collect_gptq_hessian_only(
                layer, h_c_quant, pos_ids, cos_sin, grp, dev, batch_size=batch_size, cache_pos=cache_pos, causal_mask_mapping=cm
            )
            for name, mod in grp:
                W0 = orig_w[name].to(dev, dtype=torch.float64)
                H_raw = H_map[name]
                if had_blk > 0:
                    W_in = apply_block_hadamard_right(W0, had_blk)
                    H_in = apply_block_hadamard_hessian(H_raw, had_blk)
                else:
                    W_in, H_in = W0, H_raw
                res = strong_gptq(W_in, H_in, bits=2, group_size=128, damping_rel=0.01, actorder=True)
                W_p, H_p, Q_p, Qi_p, Sc, Zp = res["W_p"], res["H_p"], res["Q_p"], res["Qi_p"], res["Sc"], res["Zp"]
                perm, invperm = res["perm"], res["invperm"]
                if solver == "global_scale_qp":
                    Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128, use_offset=True)
                elif solver != "strong_gptq":
                    raise ValueError(solver)
                st = {
                    "layer": l_idx,
                    "name": name,
                    "proj_type": name.split(".")[-1],
                    "Qi_u8": Qi_p.to(torch.uint8).cpu().numpy(),
                    "Sc": Sc.to(torch.float64).cpu(),
                    "Zp": Zp.to(torch.float64).cpu(),
                    "perm": perm.to(torch.int32).cpu(),
                    "invperm": invperm.to(torch.int32).cpu(),
                    "hadamard_block": had_blk,
                    "group_size": 128,
                    "orig_bias": orig_b[name],
                }
                W_base = reconstruct_weight_canonical_chunked(st, None, dev, out_dtype=mod.weight.dtype, row_chunk=256)
                W_id = reconstruct_weight_canonical_chunked(st, torch.ones(W0.shape[0], dtype=torch.float64), dev, out_dtype=mod.weight.dtype, row_chunk=256)
                if not torch.equal(W_base, W_id):
                    bitwise_all_exact = False
                mod.weight.data.copy_(W_base)
                st["_Q_bf16"] = W_base
                layer_q_meta[name] = st
                base_weights_for_hash.append(W_base.cpu())
                del W0, W_in, H_in, res, W_p, H_p, Q_p, Qi_p, Sc, Zp, perm, invperm
            del H_map
            torch.cuda.empty_cache()

        # Propagate quantized hidden states
        h_c_q_next = torch.empty_like(h_c_quant)
        for s in range(0, n_c, batch_size):
            h_c_q_next[s : s + batch_size] = _run_layer_exact(layer, h_c_quant[s : s + batch_size].to(dev), cache_pos, pos_ids, cos_sin, cm).cpu()
        h_c_quant = h_c_q_next

        # Restore FP weights for teacher-input streaming
        for name, mod in all_mods:
            mod.weight.data.copy_(orig_w[name])

        def _stream_src(h_src: torch.Tensor, do_halves: bool = False):
            half_n = h_src.shape[0] // 2
            acc_f = {n: StreamingPairMoments(m.out_features, device=dev) for n, m in all_mods}
            acc_h1 = {n: StreamingPairMoments(m.out_features, device=dev) for n, m in all_mods} if do_halves else None
            acc_h2 = {n: StreamingPairMoments(m.out_features, device=dev) for n, m in all_mods} if do_halves else None
            cur_s = [0]
            hooks = []
            for n, m in all_mods:
                W_fp = orig_w[n]
                W_q = layer_q_meta[n]["_Q_bf16"]
                def _make(nm, wf, wq):
                    def _hk(mod, inp, out):
                        x = inp[0].detach()
                        update_streaming_tiled(x, wf, wq, acc_f[nm], token_chunk=128)
                        if do_halves:
                            if cur_s[0] < half_n:
                                update_streaming_tiled(x, wf, wq, acc_h1[nm], token_chunk=128)
                            else:
                                update_streaming_tiled(x, wf, wq, acc_h2[nm], token_chunk=128)
                    return _hk
                hooks.append(m.register_forward_hook(_make(n, W_fp, W_q)))
            for s in range(0, h_src.shape[0], batch_size):
                cur_s[0] = s
                _ = _run_layer_exact(layer, h_src[s : s + batch_size].to(dev), cache_pos, pos_ids, cos_sin, cm)
            for hk in hooks:
                hk.remove()
            rf = {n: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in acc_f[n].finalize().items()} for n, _ in all_mods}
            r1 = {n: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in acc_h1[n].finalize().items()} for n, _ in all_mods} if do_halves else None
            r2 = {n: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in acc_h2[n].finalize().items()} for n, _ in all_mods} if do_halves else None
            return rf, r1, r2

        m_c4, m_c4_h1, m_c4_h2 = _stream_src(h_c_fp, do_halves=True)
        m_wt2, m_wt2_h1, m_wt2_h2 = _stream_src(h_w_fp, do_halves=True)
        m_val, _, _ = _stream_src(h_v_fp, do_halves=False)

        # Optional D11 SwiGLU product-gain diagnostic on shared BF16 teacher inputs!
        if collect_swiglu_product:
            g_name = [n for n, _ in all_mods if n.endswith("gate_proj")][0]
            u_name = [n for n, _ in all_mods if n.endswith("up_proj")][0]
            g_mod = dict(all_mods)[g_name]
            d_inter = g_mod.out_features

            Wg_fp, Wu_fp = orig_w[g_name], orig_w[u_name]
            Wg_q, Wu_q = layer_q_meta[g_name]["_Q_bf16"], layer_q_meta[u_name]["_Q_bf16"]
            gg_sur, _ = compute_gain_family(m_c4[g_name]["A"], m_c4[g_name]["B"], m_c4[g_name]["C"], p=1.0)
            gu_sur, _ = compute_gain_family(m_c4[u_name]["A"], m_c4[u_name]["B"], m_c4[u_name]["C"], p=1.0)
            Wg_sur = reconstruct_weight_canonical_chunked(layer_q_meta[g_name], gg_sur, dev, out_dtype=Wg_fp.dtype, row_chunk=256)
            Wu_sur = reconstruct_weight_canonical_chunked(layer_q_meta[u_name], gu_sur, dev, out_dtype=Wu_fp.dtype, row_chunk=256)

            sw_acc = {v: StreamingPairMoments(d_inter, device=dev) for v in ("Base", "Gate_only", "Up_only", "GateUp")}
            def _sw_hook(mod, inp, out):
                xf = inp[0].detach().reshape(-1, inp[0].shape[-1])
                for xb in xf.split(128, dim=0):
                    g_fp = F.linear(xb, Wg_fp, None); u_fp = F.linear(xb, Wu_fp, None)
                    h_fp_sw = F.silu(g_fp) * u_fp
                    g_b = F.linear(xb, Wg_q, None); u_b = F.linear(xb, Wu_q, None)
                    g_s = F.linear(xb, Wg_sur, None); u_s = F.linear(xb, Wu_sur, None)
                    sw_acc["Base"].update(h_fp_sw, F.silu(g_b) * u_b)
                    sw_acc["Gate_only"].update(h_fp_sw, F.silu(g_s) * u_b)
                    sw_acc["Up_only"].update(h_fp_sw, F.silu(g_b) * u_s)
                    sw_acc["GateUp"].update(h_fp_sw, F.silu(g_s) * u_s)
                    del g_fp, u_fp, h_fp_sw, g_b, u_b, g_s, u_s
            hk_sw = g_mod.register_forward_hook(_sw_hook)
            for s in range(0, n_c, batch_size):
                _ = _run_layer_exact(layer, h_c_fp[s : s + batch_size].to(dev), cache_pos, pos_ids, cos_sin, cm)
            hk_sw.remove()

            # Compare product gain a_h = C_h / A_h vs linear branch product a_g * a_u
            a_g_base = (m_c4[g_name]["C"] / m_c4[g_name]["A"].clamp(min=1e-12)).numpy()
            a_u_base = (m_c4[u_name]["C"] / m_c4[u_name]["A"].clamp(min=1e-12)).numpy()
            a_g_sur = (gg_sur * (m_c4[g_name]["C"] / m_c4[g_name]["A"].clamp(min=1e-12))).numpy()
            a_u_sur = (gu_sur * (m_c4[u_name]["C"] / m_c4[u_name]["A"].clamp(min=1e-12))).numpy()
            pred_map = {
                "Base": a_g_base * a_u_base,
                "Gate_only": a_g_sur * a_u_base,
                "Up_only": a_g_base * a_u_sur,
                "GateUp": a_g_sur * a_u_sur,
            }
            l_stat = {"layer": l_idx, "a_g_base_med": float(np.median(a_g_base)), "a_u_base_med": float(np.median(a_u_base))}
            for vn, acc in sw_acc.items():
                fm = acc.finalize()
                Ah = fm["A"].cpu().numpy(); Bh = fm["B"].cpu().numpy(); Ch = fm["C"].cpu().numpy()
                valid = (Ah > 1e-12 * np.mean(Ah)) & (Bh > 1e-12 * np.mean(Bh))
                ah = Ch[valid] / Ah[valid]
                rh = Ch[valid] / np.sqrt(Ah[valid] * Bh[valid])
                nmse = (Ah[valid] - 2.0 * Ch[valid] + Bh[valid]) / Ah[valid]
                pred_v = pred_map[vn][valid]
                l_stat[vn] = {
                    "a_h_median": float(np.median(ah)),
                    "a_h_mean": float(np.mean(ah)),
                    "a_h_p25": float(np.percentile(ah, 25)),
                    "a_h_p75": float(np.percentile(ah, 75)),
                    "pred_ag_au_median": float(np.median(pred_v)),
                    "diff_ah_minus_agau_median": float(np.median(ah - pred_v)),
                    "rho_h_median": float(np.median(rh)),
                    "nmse_h_median": float(np.median(nmse)),
                    "energy_ratio_median": float(np.median(Bh[valid] / Ah[valid])),
                }
            swiglu_layer_stats.append(l_stat)
            del Wg_sur, Wu_sur, sw_acc

        for name, mod in all_mods:
            st = layer_q_meta[name]
            mod.weight.data.copy_(st["_Q_bf16"])
            del st["_Q_bf16"]
            st["mom_c4"] = m_c4[name]; st["mom_c4_h1"] = m_c4_h1[name]; st["mom_c4_h2"] = m_c4_h2[name]
            st["mom_wt2"] = m_wt2[name]; st["mom_wt2_h1"] = m_wt2_h1[name]; st["mom_wt2_h2"] = m_wt2_h2[name]
            st["mom_val"] = m_val[name]
            states.append(st)

        h_c_fp, h_w_fp, h_v_fp = h_c_fp_next, h_w_fp_next, h_v_fp_next
        layer.to("cpu")
        del orig_w, orig_b, layer_q_meta
        torch.cuda.empty_cache()
        if (l_idx + 1) % 9 == 0 or l_idx == len(model.model.layers) - 1:
            print(f"    [{model_id.split('/')[-1]} had={had_blk} {solver}] L{l_idx+1}/{len(model.model.layers)} ({time.perf_counter()-t_l:.1f}s)", flush=True)

    hashes = compute_artifact_hashes(states, base_weights_for_hash)
    del base_weights_for_hash, h_c_quant, h_c_fp, h_w_fp, h_v_fp, cos_sin, cm
    gc.collect(); torch.cuda.empty_cache()
    assert bitwise_all_exact, "Bitwise identity verification FAILED!"
    return model, states, {"hashes": hashes, "bitwise_identity_exact": bitwise_all_exact, "swiglu_layers": swiglu_layer_stats}


@torch.no_grad()
def apply_gammas_to_model(
    model: nn.Module,
    states: List[Dict],
    gammas: List[torch.Tensor],
    deltas: Optional[List[Optional[torch.Tensor]]] = None,
    device: str = "cuda",
) -> str:
    dev = torch.device(device)
    hc = hashlib.sha256()
    if deltas is None:
        deltas = [None] * len(states)
    for st, g, d in zip(states, gammas, deltas):
        layer = model.model.layers[st["layer"]]
        mod = layer
        for attr in st["name"].split("."):
            mod = getattr(mod, attr)
        hc.update(st["Qi_u8"].tobytes())
        W_rec = reconstruct_weight_canonical_chunked(st, g, dev, out_dtype=mod.weight.dtype, row_chunk=256)
        mod.weight.data.copy_(W_rec.cpu() if mod.weight.device.type == "cpu" else W_rec)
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
            b_new = (b_orig.to(torch.float64) + d.to(torch.float64)) if b_orig is not None else d.to(torch.float64)
            b_cast = b_new.to(device=mod.weight.device, dtype=mod.weight.dtype)
            if mod.bias is None:
                mod.bias = nn.Parameter(b_cast, requires_grad=False)
            else:
                mod.bias.data.copy_(b_cast)
    torch.cuda.empty_cache()
    return hc.hexdigest()


# ======================== A1: OUT-OF-SAMPLE DC + LAYER/PROJ TRANSFER + MATCHED RANDOM 1% ========================

def _out_of_sample_dc_diagnostic(states: List[Dict], fit_key: str, eval_key: str) -> Dict:
    """
    Fits (gamma, delta) STRICTLY on `fit_key` and evaluates R_centered, R_DC, f_DC on `eval_key`!
    Computes Base, ER_cent, ER+bias, C_SUR, C_SUR+bias cleanly.
    """
    sums = {k: {"rc": 0.0, "rdc": 0.0} for k in ("Base", "ER_cent", "ER_bias", "C_SUR", "C_SUR_bias")}
    for st in states:
        mf, me = st[fit_key], st[eval_key]
        g1 = torch.ones_like(mf["A"])
        g_er, _ = compute_gain_family(mf["A"], mf["B"], mf["C"], p=0.0)
        g_sur, _ = compute_gain_family(mf["A"], mf["B"], mf["C"], p=1.0)
        d_er = compute_optimal_bias(mf["mu_y"], mf["mu_z"], g_er)
        d_sur = compute_optimal_bias(mf["mu_y"], mf["mu_z"], g_sur)

        for name, gv, dv in [
            ("Base", g1, None),
            ("ER_cent", g_er, None),
            ("ER_bias", g_er, d_er),
            ("C_SUR", g_sur, None),
            ("C_SUR_bias", g_sur, d_sur),
        ]:
            dec = decompose_channel_errors(me["A"], me["B"], me["C"], me["mu_y"], me["mu_z"], gv, dv)
            sums[name]["rc"] += float(dec["R_centered"].sum().item())
            sums[name]["rdc"] += float(dec["R_dc"].sum().item())

    out = {"fit_key": fit_key, "eval_key": eval_key}
    base_rdc = max(sums["Base"]["rdc"], 1e-12)
    for k, v in sums.items():
        tot = max(v["rc"] + v["rdc"], 1e-12)
        out[k] = {
            "sum_R_centered": v["rc"],
            "sum_R_dc": v["rdc"],
            "f_dc": float(v["rdc"] / tot),
            "R_dc_ratio_vs_Base": float(v["rdc"] / base_rdc),
        }
    out["C_SUR_bias_DC_reduction_vs_C_SUR_pct"] = float(
        100.0 * (sums["C_SUR"]["rdc"] - sums["C_SUR_bias"]["rdc"]) / max(sums["C_SUR"]["rdc"], 1e-12)
    )
    out["ER_bias_DC_reduction_vs_ER_pct"] = float(
        100.0 * (sums["ER_cent"]["rdc"] - sums["ER_bias"]["rdc"]) / max(sums["ER_cent"]["rdc"], 1e-12)
    )
    return out


def _detailed_transfer_breakdown(states: List[Dict]) -> Dict:
    """
    Records signed r_j = log(gamma_WT2) - log(gamma_C4) (signed median, A-weighted mean, p05/p95),
    breakdown by projection type (including Gate/Up) and layer thirds, PLUS split-half dispersion
    in BOTH C4 and WT2!
    """
    n_layers = max(st["layer"] for st in states) + 1
    by_proj: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    by_depth: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {"early": [], "mid": [], "late": []}
    all_r, all_a, dw_c4, dw_wt2 = [], [], [], []

    for st in states:
        mc, mw = st["mom_c4"], st["mom_wt2"]
        gc, _ = compute_gain_family(mc["A"], mc["B"], mc["C"], p=1.0)
        gw, _ = compute_gain_family(mw["A"], mw["B"], mw["C"], p=1.0)
        r = torch.log((gw / gc.clamp(min=1e-12)).clamp(min=1e-12)).numpy()
        a_w = mc["A"].numpy()
        all_r.append(r); all_a.append(a_w)

        pt = st["proj_type"]
        by_proj.setdefault(pt, []).append((r, a_w))
        d_bin = "early" if st["layer"] < n_layers // 3 else ("mid" if st["layer"] < 2 * n_layers // 3 else "late")
        by_depth[d_bin].append((r, a_w))

        gc1, _ = compute_gain_family(st["mom_c4_h1"]["A"], st["mom_c4_h1"]["B"], st["mom_c4_h1"]["C"], p=1.0)
        gc2, _ = compute_gain_family(st["mom_c4_h2"]["A"], st["mom_c4_h2"]["B"], st["mom_c4_h2"]["C"], p=1.0)
        gw1, _ = compute_gain_family(st["mom_wt2_h1"]["A"], st["mom_wt2_h1"]["B"], st["mom_wt2_h1"]["C"], p=1.0)
        gw2, _ = compute_gain_family(st["mom_wt2_h2"]["A"], st["mom_wt2_h2"]["B"], st["mom_wt2_h2"]["C"], p=1.0)
        dw_c4.append(torch.log((gc1 / gc2.clamp(min=1e-12)).clamp(min=1e-12)).abs().numpy())
        dw_wt2.append(torch.log((gw1 / gw2.clamp(min=1e-12)).clamp(min=1e-12)).abs().numpy())

    def _summ(pairs):
        rv = np.concatenate([p[0] for p in pairs])
        av = np.concatenate([p[1] for p in pairs])
        return {
            "signed_median": float(np.median(rv)),
            "A_weighted_mean": float(np.sum(rv * av) / max(float(np.sum(av)), 1e-12)),
            "abs_median": float(np.median(np.abs(rv))),
            "p05": float(np.percentile(rv, 5)),
            "p95": float(np.percentile(rv, 95)),
            "p99_abs": float(np.percentile(np.abs(rv), 99)),
        }

    gate_up_pairs = by_proj.get("gate_proj", []) + by_proj.get("up_proj", [])
    dc4 = np.concatenate(dw_c4); dwt = np.concatenate(dw_wt2)
    return {
        "overall": _summ([(np.concatenate(all_r), np.concatenate(all_a))]),
        "GateUp_combined": _summ(gate_up_pairs) if gate_up_pairs else None,
        "by_proj": {k: _summ(v) for k, v in by_proj.items()},
        "by_depth": {k: _summ(v) for k, v in by_depth.items()},
        "D_within_C4": {"median": float(np.median(dc4)), "p95": float(np.percentile(dc4, 95)), "p99": float(np.percentile(dc4, 99))},
        "D_within_WT2": {"median": float(np.median(dwt)), "p95": float(np.percentile(dwt, 95)), "p99": float(np.percentile(dwt, 99))},
    }


def run_block_a1(results: Dict):
    if "A1_diagnostics_and_transfer" in results:
        print("[SKIP] A1_diagnostics_and_transfer", flush=True)
        return
    print("\n" + "=" * 95 + "\n[PHASE 3.5 — BLOCK A1: Out-of-Sample DC + Transfer Breakdown + Matched Random-1%]\n" + "=" * 95, flush=True)
    model_id = "Qwen/Qwen2.5-3B"
    tok = load_tokenizer(model_id)
    wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=42)
    c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=42)

    a1_out = {}
    for had_blk in (0, 128):
        htag = f"had{had_blk}" if had_blk > 0 else "unrot"
        print(f"\n  --- A1 Cell: Qwen2.5-3B | {htag} | global_scale_qp ---", flush=True)
        model, states, info = quantize_dev_cell_with_splits(
            model_id, had_blk, "global_scale_qp", c4["calib"], c4["val"], wt2["calib"], collect_swiglu_product=False, batch_size=2
        )
        oos_dc = _out_of_sample_dc_diagnostic(states, fit_key="mom_c4", eval_key="mom_val")
        oracle_dc = _out_of_sample_dc_diagnostic(states, fit_key="mom_val", eval_key="mom_val")
        tr_break = _detailed_transfer_breakdown(states)
        print(f"    [A1 OOS-DC {htag}] f_DC(Base)={oos_dc['Base']['f_dc']:.4f} | C-SUR={oos_dc['C_SUR']['f_dc']:.4f} -> "
              f"C-SUR+bias(OOS)={oos_dc['C_SUR_bias']['f_dc']:.4f} (DC red={oos_dc['C_SUR_bias_DC_reduction_vs_C_SUR_pct']:.1f}%) | "
              f"ER+bias(OOS)={oos_dc['ER_bias']['f_dc']:.4f} (DC red={oos_dc['ER_bias_DC_reduction_vs_ER_pct']:.1f}%)", flush=True)
        print(f"    [A1 Transfer {htag}] r_med={tr_break['overall']['signed_median']:+.5f} | GateUp_r_med={tr_break['GateUp_combined']['signed_median']:+.5f} | "
              f"D_within_C4={tr_break['D_within_C4']['median']:.4f} vs D_within_WT2={tr_break['D_within_WT2']['median']:.4f}", flush=True)

        cell_res = {
            "hashes": info["hashes"],
            "bitwise_identity_exact": info["bitwise_identity_exact"],
            "out_of_sample_dc": oos_dc,
            "oracle_refit_on_eval_dc": oracle_dc,
            "transfer_breakdown": tr_break,
        }

        # On unrot: run matched-per-module random-1% disabling control!
        if had_blk == 0:
            g_sur = [compute_gain_family(st["mom_c4"]["A"], st["mom_c4"]["B"], st["mom_c4"]["C"], p=1.0)[0] for st in states]
            dc_scores, nsr_scores = [], []
            for st, gs in zip(states, g_sur):
                m = st["mom_c4"]
                d0 = decompose_channel_errors(m["A"], m["B"], m["C"], m["mu_y"], m["mu_z"], torch.ones_like(m["A"]))
                d1 = decompose_channel_errors(m["A"], m["B"], m["C"], m["mu_y"], m["mu_z"], gs)
                dc_scores.append((d1["R_dc"] - d0["R_dc"]).numpy())
                nsr_scores.append(d1["nsr"].numpy())
            thr_dc = float(np.percentile(np.concatenate(dc_scores), 99.0))
            thr_nsr = float(np.percentile(np.concatenate(nsr_scores), 99.0))
            counts_dc = [int(np.sum(sc >= thr_dc)) for sc in dc_scores]
            counts_nsr = [int(np.sum(sc >= thr_nsr)) for sc in nsr_scores]

            def _eval_wt2_c4(g_list):
                apply_gammas_to_model(model, states, g_list)
                ew = eval_model_layerwise(model, wt2["test"], device="cuda", batch_size=1)
                ec = eval_model_layerwise(model, c4["test"], device="cuda", batch_size=1)
                return {"wt2_ppl": ew["ppl"], "wt2_nll": ew["nll"], "c4_ppl": ec["ppl"], "c4_nll": ec["nll"]}

            sel_ctrl = {}
            sel_ctrl["C_SUR_all"] = _eval_wt2_c4(g_sur)
            g_dis_dc = [gs.clone() for gs in g_sur]
            for i, sc in enumerate(dc_scores):
                g_dis_dc[i][torch.from_numpy(sc >= thr_dc)] = 1.0
            sel_ctrl["disable_top1pct_DC"] = _eval_wt2_c4(g_dis_dc)

            g_dis_nsr = [gs.clone() for gs in g_sur]
            for i, sc in enumerate(nsr_scores):
                g_dis_nsr[i][torch.from_numpy(sc >= thr_nsr)] = 1.0
            sel_ctrl["disable_top1pct_NSR"] = _eval_wt2_c4(g_dis_nsr)

            for tag, counts in [("matched_random_DC", counts_dc), ("matched_random_NSR", counts_nsr)]:
                runs = []
                for rseed in (0, 1, 2):
                    rng = np.random.default_rng(7000 + rseed)
                    g_r = [gs.clone() for gs in g_sur]
                    for i, k in enumerate(counts):
                        if k > 0:
                            idx = rng.choice(g_r[i].numel(), size=k, replace=False)
                            g_r[i][torch.from_numpy(idx)] = 1.0
                    runs.append(_eval_wt2_c4(g_r))
                sel_ctrl[tag] = {
                    "total_disabled_channels": int(sum(counts)),
                    "per_seed": runs,
                    "wt2_ppl_mean": float(np.mean([r["wt2_ppl"] for r in runs])),
                    "c4_ppl_mean": float(np.mean([r["c4_ppl"] for r in runs])),
                    "wt2_nll_mean": float(np.mean([r["wt2_nll"] for r in runs])),
                    "c4_nll_mean": float(np.mean([r["c4_nll"] for r in runs])),
                }
            print(f"    [A1 Matched-1% unrot] C_SUR={sel_ctrl['C_SUR_all']['wt2_ppl']:.3f} | "
                  f"dis_DC={sel_ctrl['disable_top1pct_DC']['wt2_ppl']:.3f} vs matched_rand_DC={sel_ctrl['matched_random_DC']['wt2_ppl_mean']:.3f} | "
                  f"dis_NSR={sel_ctrl['disable_top1pct_NSR']['wt2_ppl']:.3f} vs matched_rand_NSR={sel_ctrl['matched_random_NSR']['wt2_ppl_mean']:.3f}", flush=True)
            cell_res["matched_per_module_1pct_control"] = sel_ctrl

        a1_out[htag] = cell_res
        del model, states
        gc.collect(); torch.cuda.empty_cache()

    results["A1_diagnostics_and_transfer"] = a1_out
    atomic_write_json(OUT_PATH, results)
    print("[DONE] Block A1 saved atomically!", flush=True)


# ======================== A2: D11 SwiGLU PRODUCT-GAIN DIAGNOSTIC (LAST MECHANISTIC EXP!) ========================

def run_block_a2_d11(results: Dict):
    if "A2_D11_swiglu" in results:
        print("[SKIP] A2_D11_swiglu", flush=True)
        return
    print("\n" + "=" * 95 + "\n[PHASE 3.5 — BLOCK A2 (D11): SwiGLU Product-Gain Diagnostic (LAST Mechanistic Exp)]\n" + "=" * 95, flush=True)
    d11_out = {}
    specs = [
        ("Qwen2.5-3B__had128__qp", "Qwen/Qwen2.5-3B", 128, "global_scale_qp"),
        ("Llama-3.2-3B__had128__gptq", "unsloth/Llama-3.2-3B", 128, "strong_gptq"),
    ]
    for ckey, model_id, had_blk, solver in specs:
        print(f"\n  --- D11 Cell: {ckey} ---", flush=True)
        tok = load_tokenizer(model_id)
        wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=42)
        c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=42)

        # Teacher argmax + final hidden for KL (layer-wise!)
        m_fp = load_model_cpu(model_id)
        t_wt2 = eval_model_layerwise(m_fp, wt2["test"], device="cuda", batch_size=1, return_argmax=True)
        t_c4 = eval_model_layerwise(m_fp, c4["test"], device="cuda", batch_size=1, return_argmax=True)
        t_val = eval_model_layerwise(m_fp, c4["val"][:16], device="cuda", batch_size=1, return_final_hidden=True)
        lm_fp = m_fp.lm_head
        h_val_fp = t_val["final_h_norm"]
        del m_fp.model; gc.collect(); torch.cuda.empty_cache()

        model, states, info = quantize_dev_cell_with_splits(
            model_id, had_blk, solver, c4["calib"], c4["val"], wt2["calib"], collect_swiglu_product=True, batch_size=2
        )

        # Build variant gammas (Base, Gate-only, Up-only, Gate+Up, All, plus ER-cent & Global-1.05 for A4!)
        g_sur_all = [compute_gain_family(st["mom_c4"]["A"], st["mom_c4"]["B"], st["mom_c4"]["C"], p=1.0)[0] for st in states]
        g_er_all = [compute_gain_family(st["mom_c4"]["A"], st["mom_c4"]["B"], st["mom_c4"]["C"], p=0.0)[0] for st in states]
        g_ones = [torch.ones_like(st["mom_c4"]["A"]) for st in states]
        g_glob105 = [torch.full_like(st["mom_c4"]["A"], 1.05) for st in states]

        def _subset_g(proj_set):
            return [g if st["proj_type"] in proj_set else torch.ones_like(g) for st, g in zip(states, g_sur_all)]

        variants = {
            "Base": g_ones,
            "Gate_only": _subset_g({"gate_proj"}),
            "Up_only": _subset_g({"up_proj"}),
            "GateUp": _subset_g({"gate_proj", "up_proj"}),
            "C_SUR_All": g_sur_all,
            "ER_cent_All": g_er_all,
            "Global_1.05": g_glob105,
        }
        ev_res = {}
        window_store = {"wt2_valid_tokens": None, "c4_valid_tokens": None, "wt2_loss_sums": {}, "c4_loss_sums": {}}
        for vname, gv in variants.items():
            assert apply_gammas_to_model(model, states, gv) == info["hashes"]["codes_sha256"]
            ew = eval_model_layerwise(model, wt2["test"], device="cuda", batch_size=1, teacher_argmax=t_wt2["argmax_ids"])
            ec = eval_model_layerwise(model, c4["test"], device="cuda", batch_size=1, teacher_argmax=t_c4["argmax_ids"])
            ev_v = eval_model_layerwise(model, c4["val"][:16], device="cuda", batch_size=1, return_final_hidden=True)
            kl = compute_kl_from_final_hidden(lm_fp, model.lm_head, h_val_fp, ev_v["final_h_norm"], device="cuda")
            ev_res[vname] = {
                "wt2_ppl": ew["ppl"], "wt2_nll": ew["nll"], "wt2_top1": ew["top1_acc"], "wt2_agree": ew["teacher_agree"],
                "c4_ppl": ec["ppl"], "c4_nll": ec["nll"], "c4_top1": ec["top1_acc"], "c4_agree": ec["teacher_agree"],
                "kl_teacher": kl,
            }
            window_store["wt2_valid_tokens"] = ew["valid_tokens"].tolist()
            window_store["c4_valid_tokens"] = ec["valid_tokens"].tolist()
            window_store["wt2_loss_sums"][vname] = ew["loss_sums"].tolist()
            window_store["c4_loss_sums"][vname] = ec["loss_sums"].tolist()
            print(f"    [D11 {vname:<12}] WT2={ew['ppl']:7.3f} (nll={ew['nll']:.5f}) | C4={ec['ppl']:7.3f} (nll={ec['nll']:.5f}) | "
                  f"KL={kl:.4f} | C4_ag={100*ec['teacher_agree']:.2f}%", flush=True)

        # Internal interaction J_GU = I_GateUp - I_Gate - I_Up
        interactions = {}
        for metric in ("wt2_nll", "c4_nll"):
            i_g = ev_res["Base"][metric] - ev_res["Gate_only"][metric]
            i_u = ev_res["Base"][metric] - ev_res["Up_only"][metric]
            i_gu = ev_res["Base"][metric] - ev_res["GateUp"][metric]
            i_all = ev_res["Base"][metric] - ev_res["C_SUR_All"][metric]
            interactions[metric] = {
                "I_Gate": float(i_g),
                "I_Up": float(i_u),
                "I_GateUp": float(i_gu),
                "I_All": float(i_all),
                "J_GU_superadditivity": float(i_gu - i_g - i_u),
                "Gate_share_of_GateUp": float(i_g / i_gu) if abs(i_gu) > 1e-12 else 0.0,
                "Up_share_of_GateUp": float(i_u / i_gu) if abs(i_gu) > 1e-12 else 0.0,
                "GateUp_share_of_All": float(i_gu / i_all) if abs(i_all) > 1e-12 else 0.0,
            }
        print(f"    [D11 INTERACTION {ckey}] WT2: I_Gate={interactions['wt2_nll']['I_Gate']:+.5f}, I_Up={interactions['wt2_nll']['I_Up']:+.5f}, "
              f"I_GateUp={interactions['wt2_nll']['I_GateUp']:+.5f}, J_GU={interactions['wt2_nll']['J_GU_superadditivity']:+.5f} | "
              f"C4: J_GU={interactions['c4_nll']['J_GU_superadditivity']:+.5f}", flush=True)

        # Summarize SwiGLU product gain across all layers
        sw_layers = info["swiglu_layers"]
        sw_summary = {}
        for vn in ("Base", "Gate_only", "Up_only", "GateUp"):
            sw_summary[vn] = {
                "a_h_median_across_layers": float(np.median([x[vn]["a_h_median"] for x in sw_layers])),
                "a_h_mean_across_layers": float(np.mean([x[vn]["a_h_mean"] for x in sw_layers])),
                "pred_ag_au_median_across_layers": float(np.median([x[vn]["pred_ag_au_median"] for x in sw_layers])),
                "diff_ah_minus_agau_median": float(np.median([x[vn]["diff_ah_minus_agau_median"] for x in sw_layers])),
                "rho_h_median_across_layers": float(np.median([x[vn]["rho_h_median"] for x in sw_layers])),
                "nmse_h_median_across_layers": float(np.median([x[vn]["nmse_h_median"] for x in sw_layers])),
            }
        print(f"    [D11 PRODUCT GAIN] Base a_h={sw_summary['Base']['a_h_median_across_layers']:.4f} (pred ag*au={sw_summary['Base']['pred_ag_au_median_across_layers']:.4f}) | "
              f"Gate={sw_summary['Gate_only']['a_h_median_across_layers']:.4f} | Up={sw_summary['Up_only']['a_h_median_across_layers']:.4f} | "
              f"GateUp={sw_summary['GateUp']['a_h_median_across_layers']:.4f}!", flush=True)

        d11_out[ckey] = {
            "hashes": info["hashes"],
            "bitwise_identity_exact": info["bitwise_identity_exact"],
            "variants": ev_res,
            "interactions": interactions,
            "swiglu_product_summary": sw_summary,
            "swiglu_product_per_layer": sw_layers,
            "window_store": window_store,
        }
        del model, states, lm_fp, h_val_fp, t_wt2, t_c4, t_val
        gc.collect(); torch.cuda.empty_cache()

    results["A2_D11_swiglu"] = d11_out
    atomic_write_json(OUT_PATH, results)
    print("[DONE] Block A2 (D11 SwiGLU) saved atomically!", flush=True)


# ======================== A3: CLEAN ISOLATED 7B STREAM_ONLY BENCHMARK + CONFIRMATORY DRY RUN ========================

@torch.no_grad()
def run_block_a3_qwen7b(results: Dict):
    if "A3_qwen7b_confirmatory_dryrun" in results:
        print("[SKIP] A3_qwen7b_confirmatory_dryrun", flush=True)
        return
    print("\n" + "=" * 95 + "\n[PHASE 3.5 — BLOCK A3: Qwen2.5-7B Isolated stream_only VRAM (<2 GiB) & Phase 4 Dry-Run]\n" + "=" * 95, flush=True)
    t_total = time.perf_counter()
    model_id = "Qwen/Qwen2.5-7B"
    dev = torch.device("cuda")
    tok = load_tokenizer(model_id)

    # Use our exact registered deterministic document-ID C4 manifest (seed 101)!
    manifest = build_c4_document_manifest(seeds=[101, 202, 303, 404, 505])
    c4_tok = materialize_tokens_from_manifest(tok, manifest, seed=101, n_calib=128, calib_seqlen=512, n_val=64, n_test_windows=128, eval_seqlen=1024)
    wt2 = load_wt2_splits(tok, n_calib=16, n_val=8, calib_seqlen=512, eval_seqlen=1024, seed=42)

    # 1. BF16 teacher argmax & final hidden on CPU-resident model (ZERO model.to(dev)!)
    m_fp = load_model_cpu(model_id)
    t_wt2 = eval_model_layerwise(m_fp, wt2["test"], device="cuda", batch_size=1, return_argmax=True)
    t_c4 = eval_model_layerwise(m_fp, c4_tok["test"], device="cuda", batch_size=1, return_argmax=True)
    t_val = eval_model_layerwise(m_fp, c4_tok["val"][:16], device="cuda", batch_size=1, return_final_hidden=True)
    lm_fp = m_fp.lm_head
    h_val_fp = t_val["final_h_norm"]
    del m_fp.model; gc.collect(); torch.cuda.empty_cache()

    # 2. Quantize layer-by-layer using memory-safe confirmatory_engine (ZERO Sigma, ZERO H_val, ZERO model.to(dev)!)
    model = load_model_cpu(model_id)
    model.eval()
    d_model = model.config.hidden_size
    c4_cal = c4_tok["calib"]
    n_c, seqlen = c4_cal.shape

    model.model.embed_tokens.to(dev)
    h_quant = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, 2):
        h_quant[s : s + 2] = model.model.embed_tokens(c4_cal[s : s + 2].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")
    h_fp = h_quant.clone()

    cache_pos, pos_ids, cos_sin, cm = _build_mask_context(model, h_quant[:1].to(dev), dev)

    states: List[Dict] = []
    base_weights_cpu: List[torch.Tensor] = []
    bitwise_all_exact = True

    # Isolated `stream_only` VRAM & time telemetry (explicit torch.cuda.synchronize!)
    total_persistent_bytes = 0
    total_stream_time_s = 0.0
    max_stream_extra_alloc_bytes = 0
    max_stream_peak_reserved_bytes = 0
    min_free_vram_bytes = 1 << 60
    max_gptq_peak_alloc_bytes = 0

    for l_idx, layer in enumerate(model.model.layers):
        t_l = time.perf_counter()
        layer.to(dev)
        all_mods = [(n, m) for grp in get_sequential_sublayer_groups(layer) for n, m in grp]
        orig_w_cpu = {n: m.weight.data.detach().cpu().clone() for n, m in all_mods}
        orig_b_cpu = {n: (m.bias.data.detach().cpu().clone() if m.bias is not None else None) for n, m in all_mods}

        # Advance BF16 teacher hidden states BEFORE quantizing
        h_fp_next = torch.empty_like(h_fp)
        for s in range(0, n_c, 2):
            h_fp_next[s : s + 2] = _run_layer_exact(layer, h_fp[s : s + 2].to(dev), cache_pos, pos_ids, cos_sin, cm).cpu()

        # Memory-safe GPTQ quantization (1 shared H per stage, 1 proj at a time!)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(dev)
        layer_states = {}
        for grp in get_sequential_sublayer_groups(layer):
            H_map = collect_gptq_hessian_only(
                layer, h_quant, pos_ids, cos_sin, grp, dev, batch_size=1, cache_pos=cache_pos, causal_mask_mapping=cm
            )
            for name, mod in grp:
                st = strong_gptq_lowmem(
                    mod.weight.data, H_map[name],
                    bits=2, group_size=128, damping_rel=0.01, block_size=128, actorder=True, hadamard_block=128,
                )
                st["layer"] = l_idx; st["name"] = name; st["proj_type"] = name.split(".")[-1]; st["orig_bias"] = orig_b_cpu[name]
                W_base = reconstruct_weight_canonical_chunked(st, None, dev, out_dtype=mod.weight.dtype, row_chunk=256)
                W_id = reconstruct_weight_canonical_chunked(st, torch.ones(mod.out_features, dtype=torch.float64), dev, out_dtype=mod.weight.dtype, row_chunk=256)
                if not torch.equal(W_base, W_id):
                    bitwise_all_exact = False
                mod.weight.data.copy_(W_base)
                base_weights_cpu.append(W_base.cpu())
                layer_states[name] = st
                del W_base, W_id
            del H_map
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        max_gptq_peak_alloc_bytes = max(max_gptq_peak_alloc_bytes, int(torch.cuda.max_memory_allocated(dev)))

        # Advance quantized hidden states
        h_q_next = torch.empty_like(h_quant)
        for s in range(0, n_c, 2):
            h_q_next[s : s + 2] = _run_layer_exact(layer, h_quant[s : s + 2].to(dev), cache_pos, pos_ids, cos_sin, cm).cpu()
        h_quant = h_q_next

        # ---- CLEAN ISOLATED `stream_only` PASS (ZERO Sigma, explicit CUDA sync!) ----
        # Keep quantized weights on CPU temporarily and restore FP weights for teacher inputs
        q_w_cpu = {n: m.weight.data.detach().cpu().clone() for n, m in all_mods}
        for n, m in all_mods:
            m.weight.data.copy_(orig_w_cpu[n].to(dev))
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        baseline_alloc = int(torch.cuda.memory_allocated(dev))
        t_st0 = time.perf_counter()

        # Stream ONE projection group at a time (actually hook all 7 using tiled 128-token chunking,
        # loading W_q on demand per projection so peak extra VRAM stays tiny!)
        accs = {n: StreamingPairMoments(m.out_features, device=dev) for n, m in all_mods}
        total_persistent_bytes += sum(a.persistent_state_bytes for a in accs.values())
        hooks = []
        # Stream stage-by-stage or all-7 with tiled chunks: to avoid holding duplicate 7-proj W_q on GPU,
        # hold W_q on GPU ONLY for the single module currently running inside its hook? Even cleaner:
        # keep W_q on GPU for the 1 projection inside the hook or reconstruct on-the-fly? Copying 1 proj (~40MB)
        # per batch would slow runtime; keeping q_w_dev for 1 stage (max 2 projs = Gate+Up ~250MB) is BOTH fast AND < 500 MiB!
        # Let's keep q_w_dev for all 7 projs of this 1 layer (~350 MiB on 7B) — still << 2 GiB!
        q_w_dev = {n: q_w_cpu[n].to(dev) for n, _ in all_mods}
        for n, m in all_mods:
            def _make(nm, mod_ref):
                def _hk(mod, inp, out):
                    update_streaming_tiled(inp[0].detach(), mod_ref.weight.data, q_w_dev[nm], accs[nm], token_chunk=128)
                return _hk
            hooks.append(m.register_forward_hook(_make(n, m)))
        for s in range(0, n_c, 1):
            _ = _run_layer_exact(layer, h_fp[s : s + 1].to(dev), cache_pos, pos_ids, cos_sin, cm)
        for hk in hooks:
            hk.remove()
        for n, _ in all_mods:
            fm = accs[n].finalize()
            layer_states[n]["mom_c4"] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in fm.items()}
        del q_w_dev, accs
        torch.cuda.synchronize()
        total_stream_time_s += (time.perf_counter() - t_st0)
        peak_alloc = int(torch.cuda.max_memory_allocated(dev))
        peak_res = int(torch.cuda.max_memory_reserved(dev))
        free_b, _ = torch.cuda.mem_get_info(dev)
        max_stream_extra_alloc_bytes = max(max_stream_extra_alloc_bytes, peak_alloc - baseline_alloc)
        max_stream_peak_reserved_bytes = max(max_stream_peak_reserved_bytes, peak_res)
        min_free_vram_bytes = min(min_free_vram_bytes, int(free_b))

        # Restore quantized weights on layer
        for n, m in all_mods:
            m.weight.data.copy_(q_w_cpu[n].to(dev))
            states.append(layer_states[n])

        h_fp = h_fp_next
        layer.to("cpu")
        del orig_w_cpu, orig_b_cpu, q_w_cpu, layer_states
        torch.cuda.empty_cache()
        if (l_idx + 1) % 7 == 0 or l_idx == len(model.model.layers) - 1:
            print(f"    [Qwen2.5-7B dry-run] L{l_idx+1}/{len(model.model.layers)} ({time.perf_counter()-t_l:.1f}s) | "
                  f"stream_extra_peak={max_stream_extra_alloc_bytes/(1024**2):.1f} MiB", flush=True)

    hashes = compute_artifact_hashes(states, base_weights_cpu)
    del base_weights_cpu, h_quant, h_fp, cos_sin, cm
    gc.collect(); torch.cuda.empty_cache()

    assert bitwise_all_exact, "7B bitwise identity check FAILED!"
    extra_mb = max_stream_extra_alloc_bytes / (1024.0 ** 2)
    assert extra_mb < 2048.0, f"7B isolated stream_only extra VRAM {extra_mb:.1f} MiB >= 2 GiB!"
    print(f"  [PASS A3-7B-Stream] persistent={total_persistent_bytes/1024:.1f} KiB | "
          f"isolated_extra_peak_VRAM={extra_mb:.1f} MiB (< 2048 MiB!) | "
          f"max_reserved={max_stream_peak_reserved_bytes/(1024**2):.1f} MiB | "
          f"gptq_peak={max_gptq_peak_alloc_bytes/(1024**3):.2f} GiB | stream_time={total_stream_time_s:.1f}s", flush=True)

    # 3. Evaluate all 4 registered Phase 4 variants via eval_model_layerwise!
    g_ones = [torch.ones_like(st["mom_c4"]["A"]) for st in states]
    g_glob105 = [torch.full_like(st["mom_c4"]["A"], 1.05) for st in states]
    g_er = [compute_gain_family(st["mom_c4"]["A"], st["mom_c4"]["B"], st["mom_c4"]["C"], p=0.0)[0] for st in states]
    g_sur = [compute_gain_family(st["mom_c4"]["A"], st["mom_c4"]["B"], st["mom_c4"]["C"], p=1.0)[0] for st in states]

    ev_out = {}
    win_store = {"wt2_valid_tokens": None, "c4_valid_tokens": None, "wt2_loss_sums": {}, "c4_loss_sums": {}}
    for vname, gv in [("Base", g_ones), ("Global_1.05", g_glob105), ("ER_cent", g_er), ("C_SUR", g_sur)]:
        assert apply_gammas_to_model(model, states, gv) == hashes["codes_sha256"]
        ew = eval_model_layerwise(model, wt2["test"], device="cuda", batch_size=1, teacher_argmax=t_wt2["argmax_ids"])
        ec = eval_model_layerwise(model, c4_tok["test"], device="cuda", batch_size=1, teacher_argmax=t_c4["argmax_ids"])
        ev_v = eval_model_layerwise(model, c4_tok["val"][:16], device="cuda", batch_size=1, return_final_hidden=True)
        kl = compute_kl_from_final_hidden(lm_fp, model.lm_head, h_val_fp, ev_v["final_h_norm"], device="cuda")
        ev_out[vname] = {
            "wt2_ppl": ew["ppl"], "wt2_nll": ew["nll"], "wt2_top1": ew["top1_acc"], "wt2_agree": ew["teacher_agree"],
            "c4_ppl": ec["ppl"], "c4_nll": ec["nll"], "c4_top1": ec["top1_acc"], "c4_agree": ec["teacher_agree"],
            "kl_teacher": kl,
        }
        win_store["wt2_valid_tokens"] = ew["valid_tokens"].tolist()
        win_store["c4_valid_tokens"] = ec["valid_tokens"].tolist()
        win_store["wt2_loss_sums"][vname] = ew["loss_sums"].tolist()
        win_store["c4_loss_sums"][vname] = ec["loss_sums"].tolist()
        print(f"    [A3-7B {vname:<12}] WT2={ew['ppl']:7.3f} (nll={ew['nll']:.5f}) | C4={ec['ppl']:7.3f} (nll={ec['nll']:.5f}) | "
              f"KL={kl:.4f} | C4_top1={100*ec['top1_acc']:.2f}% | C4_ag={100*ec['teacher_agree']:.2f}%", flush=True)

    results["A3_qwen7b_confirmatory_dryrun"] = {
        "model_id": model_id,
        "seed": 101,
        "calib_tokens_sha256": c4_tok["calib_tokens_sha256"],
        "test_tokens_sha256": c4_tok["test_tokens_sha256"],
        "hashes": hashes,
        "bitwise_identity_exact": bitwise_all_exact,
        "stream_only_benchmark": {
            "persistent_state_bytes": total_persistent_bytes,
            "isolated_extra_peak_allocated_mb": float(extra_mb),
            "max_memory_reserved_mb": float(max_stream_peak_reserved_bytes / (1024.0 ** 2)),
            "min_free_vram_mb": float(min_free_vram_bytes / (1024.0 ** 2)),
            "gptq_peak_allocated_gb": float(max_gptq_peak_alloc_bytes / (1024.0 ** 3)),
            "streaming_wall_time_s": float(total_stream_time_s),
            "under_2gib_budget": bool(extra_mb < 2048.0),
        },
        "variants": ev_out,
        "window_store": win_store,
        "total_wall_time_s": float(time.perf_counter() - t_total),
    }
    atomic_write_json(OUT_PATH, results)
    del model, states, lm_fp, h_val_fp, t_wt2, t_c4, t_val
    gc.collect(); torch.cuda.empty_cache()
    print("[DONE] Block A3 (Qwen-7B clean dry-run) saved atomically!", flush=True)


# ======================== A4: BLOCK-LENGTH JUSTIFICATION AUDIT (DEV AUTOCORR + BLOCK ∈ {1,4,8,16}) ========================

def run_block_a4_audit(results: Dict):
    print("\n" + "=" * 95 + "\n[PHASE 3.5 — BLOCK A4: Window Autocorrelation & Circular MBB Block-Length Audit]\n" + "=" * 95, flush=True)
    sources = {
        "Qwen2.5-3B__had128__qp": (results["A2_D11_swiglu"]["Qwen2.5-3B__had128__qp"]["window_store"], "C_SUR_All", ["Base", "Global_1.05", "ER_cent_All"]),
        "Llama-3.2-3B__had128__gptq": (results["A2_D11_swiglu"]["Llama-3.2-3B__had128__gptq"]["window_store"], "C_SUR_All", ["Base", "Global_1.05", "ER_cent_All"]),
        "Qwen2.5-7B__had128__gptq": (results["A3_qwen7b_confirmatory_dryrun"]["window_store"], "C_SUR", ["Base", "Global_1.05", "ER_cent"]),
    }
    a4_out = {}
    for mkey, (ws, sur_k, ctls) in sources.items():
        a4_out[mkey] = {}
        for corp in ("wt2", "c4"):
            n_tok = np.asarray(ws[f"{corp}_valid_tokens"], dtype=np.float64)
            s_sur = np.asarray(ws[f"{corp}_loss_sums"][sur_k], dtype=np.float64)
            a4_out[mkey][corp] = {}
            for ctl in ctls:
                s_ctl = np.asarray(ws[f"{corp}_loss_sums"][ctl], dtype=np.float64)
                diff_per_tok = (s_sur - s_ctl) / n_tok
                ac = window_autocorrelations(diff_per_tok, max_lag=8)
                blk_sens = {}
                for blk in (1, 4, 8, 16):
                    r = paired_circular_mbb(s_sur[None, :], s_ctl[None, :], n_tok, block=blk, B=49_999, seed=271828)
                    blk_sens[f"block_{blk}"] = {
                        "D": r["D"],
                        "p_raw": r["p_raw"],
                        "ci95_basic": r["ci95_basic"],
                        "ci_width": float(r["ci95_basic"][1] - r["ci95_basic"][0]),
                    }
                a4_out[mkey][corp][ctl] = {"autocorrelations": ac, "block_sensitivity": blk_sens}
                print(f"  [A4 {mkey:<26} {corp:<3} vs {ctl:<11}] D={blk_sens['block_8']['D']:+.5f} | "
                      f"ac1={ac['lag_1']:+.3f} ac4={ac['lag_4']:+.3f} ac8={ac['lag_8']:+.3f} | "
                      f"p(b=4/8/16)={blk_sens['block_4']['p_raw']:.5f}/{blk_sens['block_8']['p_raw']:.5f}/{blk_sens['block_16']['p_raw']:.5f}", flush=True)
    results["A4_block_length_audit"] = a4_out
    atomic_write_json(OUT_PATH, results)
    print("[DONE] Block A4 saved atomically!", flush=True)


def main():
    t0 = time.perf_counter()
    if OUT_PATH.exists():
        results = json.loads(OUT_PATH.read_text())
    else:
        results = {"meta": get_repro_metadata()}
    results["meta_latest"] = get_repro_metadata()
    atomic_write_json(OUT_PATH, results)

    run_block_a1(results)
    run_block_a2_d11(results)
    run_block_a3_qwen7b(results)
    run_block_a4_audit(results)

    results["total_elapsed_min"] = float((time.perf_counter() - t0) / 60.0)
    atomic_write_json(OUT_PATH, results)
    print(f"\nALL PHASE 3.5 CLOSURE BLOCKS (A1-A4 + D11) COMPLETE in {results['total_elapsed_min']:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
