#!/usr/bin/env python3
"""
Phase 2B Zero-Tuning Transfer of Centered Signal-Unbiased Restoration (C-SUR):
    gamma_i^{C-SUR} = Var(y_i) / Cov(y_i, y_hat_i) = (w_i^T Sigma w_i) / (w_i^T Sigma q_i),
where Sigma = Cov(x) = E[(x - mu)(x - mu)^T] = 0.5*H_c - mu*mu^T.

Parameter-free, zero code flips (SHA-256 verified), zero extra storage bits (folded into Sc, Zp),
zero extra inference FLOPs!

Evaluates:
  1. Qwen2.5-7B | had128 | {gptq, global_scale_qp}  (ZERO-TUNING SCALE TRANSFER!)
  2. Qwen2.5-7B | unrot  | {gptq, global_scale_qp}  (ZERO-TUNING UNROTATED TRANSFER!)
  3. Qwen2.5-3B | had128 | {jarq, jointq_affine}    (C-SUR ON 2026 SOTA REFINERS!)
  Including exact paired bootstrap p-values (p_mbb) vs Baseline, vs Best Global Constant c*,
  vs ER_hcal (p=1.0), vs ER_diag (p=1.0), and vs C-SUR_permuted (channel-shuffled control)!
"""

import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from ptq_icml.data import (
    compute_model_bit_budget,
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
    jarq_official,
    jointq_refine,
    strong_gptq,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

OUT_PATH = Path("/home/kaiky/ann-ip/ptq_icml/results/phase2b_csur_transfer.json")


def atomic_save(path: Path, data: Dict):
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


@torch.no_grad()
def _set_gammas(model, frozen_state: List[Dict], gammas: List[torch.Tensor], dev: torch.device) -> str:
    h = hashlib.sha256()
    for st, g in zip(frozen_state, gammas):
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
        mod.weight.data.copy_(Q_final.to(mod.weight.dtype))
    return h.hexdigest()


@torch.no_grad()
def run_cell(model_id: str, had_blk: int, solver: str, seed: int = 42, batch_size: int = 2) -> Dict:
    mshort = model_id.split("/")[-1]
    htag = f"had{had_blk}" if had_blk > 0 else "unrot"
    print(f"\n{'='*92}\n[PHASE 2B C-SUR TRANSFER] {mshort} | {htag} | {solver}\n{'='*92}", flush=True)
    t0 = time.perf_counter()

    tok = load_tokenizer(model_id)
    wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
    c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)
    dev = torch.device("cuda")

    m_fp = load_model_cpu(model_id)
    teacher_lp = collect_teacher_logprobs(m_fp, c4["val"], n_seqs=16)
    bit_budget = compute_model_bit_budget(m_fp, code_bits=2, group_size=128, n_meta_fp16=2, store_perm_int16=True)
    del m_fp; gc.collect(); torch.cuda.empty_cache()

    model = load_model_cpu(model_id)
    n_c, seqlen = c4["calib"].shape
    d_model = model.config.hidden_size
    model.model.embed_tokens.to(dev)
    h_c = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, batch_size):
        h_c[s : s + batch_size] = model.model.embed_tokens(c4["calib"][s : s + batch_size].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")
    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_c[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")
    h_v_dummy = h_c[:batch_size]

    frozen_state: List[Dict] = []
    base_hasher = hashlib.sha256()

    for l_idx, layer in enumerate(model.model.layers):
        t_l = time.perf_counter()
        layer.to(dev)
        for stage_mods in get_sequential_sublayer_groups(layer):
            H_c_d, mu_d, _, _ = collect_stage_stats(layer, h_c, h_v_dummy, pos_ids, cos_sin, stage_mods, dev, n_folds=1, batch_size=batch_size)
            for name, mod in stage_mods:
                W0 = mod.weight.data.to(dev, dtype=torch.float64)
                H_c, mu_x = H_c_d[name], mu_d[name]
                if had_blk > 0:
                    W_in = apply_block_hadamard_right(W0, had_blk)
                    H_c_in = apply_block_hadamard_hessian(H_c, had_blk)
                    mu_in = apply_block_hadamard_right(mu_x.unsqueeze(0), had_blk).squeeze(0)
                else:
                    W_in, H_c_in, mu_in = W0, H_c, mu_x

                st = strong_gptq(W_in, H_c_in, bits=2, group_size=128, damping_rel=0.01, actorder=True)
                W_p, H_p, Q_p, Qi_p, Sc, Zp = st["W_p"], st["H_p"], st["Q_p"], st["Qi_p"], st["Sc"], st["Zp"]
                perm, invperm = st["perm"], st["invperm"]
                if solver == "global_scale_qp":
                    Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128, use_offset=True)
                elif solver == "jarq":
                    Q_p, Qi_p, Sc, Zp, _ = jarq_official(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=2, group_size=128, n_rounds=3, use_offset=False)
                elif solver == "jointq_affine":
                    Q_p, Qi_p, Sc, Zp, _ = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=2, group_size=128, affine=True, n_rounds=2)

                H_c_p = H_c_in[perm][:, perm]
                mu_p = mu_in[perm].to(torch.float64)
                W32, Q32, Hc32 = W_p.to(torch.float32), Q_p.to(torch.float32), H_c_p.to(torch.float32)
                dh_c = torch.diag(H_c_p).to(torch.float64).clamp(min=0.0)

                ew_hc = (W32.to(torch.float64) * (W32 @ Hc32).to(torch.float64)).sum(dim=1)
                eq_hc = (Q32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1)
                wq_hc = (W32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1)
                ew_dg = ((W_p * W_p) * dh_c.unsqueeze(0)).sum(dim=1)
                eq_dg = ((Q_p * Q_p) * dh_c.unsqueeze(0)).sum(dim=1)

                w_mu = W_p @ mu_p
                q_mu = Q_p @ mu_p
                var_w = (0.5 * ew_hc - w_mu * w_mu).clamp(min=1e-12)
                var_q = (0.5 * eq_hc - q_mu * q_mu).clamp(min=1e-12)
                cov_wq = (0.5 * wq_hc - w_mu * q_mu)

                qi_u8 = Qi_p.to(torch.uint8).cpu().numpy()
                base_hasher.update(qi_u8.tobytes())
                frozen_state.append({
                    "layer": l_idx, "name": name, "hadamard_block": had_blk, "invperm": invperm.cpu(),
                    "Qi_u8": qi_u8, "Sc": Sc.cpu(), "Zp": Zp.cpu(),
                    "ew_hc": ew_hc.cpu(), "eq_hc": eq_hc.cpu(), "wq_hc": wq_hc.cpu(),
                    "ew_dg": ew_dg.cpu(), "eq_dg": eq_dg.cpu(),
                    "var_w": var_w.cpu(), "var_q": var_q.cpu(), "cov_wq": cov_wq.cpu(),
                })
                Q_unp = Q_p[:, invperm]
                Q_final = apply_block_hadamard_right(Q_unp, had_blk) if had_blk > 0 else Q_unp
                mod.weight.data.copy_(Q_final.to(mod.weight.dtype))
                del W0, W_in, H_c_in, st, W_p, H_p, Q_p, Qi_p, Sc, Zp, Q_unp, Q_final
            del H_c_d, mu_d
            torch.cuda.empty_cache()

        for s in range(0, n_c, batch_size):
            h_c[s : s + batch_size] = run_decoder_layer(layer, h_c[s : s + batch_size].to(dev), pos_ids, cos_sin).cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()
        if (l_idx + 1) % 7 == 0 or l_idx == len(model.model.layers) - 1:
            print(f"  [{mshort} {htag} {solver}] L{l_idx+1:2d}/{len(model.model.layers)} ({time.perf_counter()-t_l:.1f}s)", flush=True)

    base_hash = base_hasher.hexdigest()
    del h_c, cos_sin; gc.collect(); torch.cuda.empty_cache()
    rng = np.random.default_rng(seed + 2027)

    def _safe_ratio(num, den, p=1.0, lo=0.5, hi=1.5):
        ok = (num > 1e-12) & (den > 1e-12)
        r = torch.where(ok, num / den.clamp(min=1e-12), torch.ones_like(num))
        return r.clamp(min=1e-12).pow(p).clamp(lo, hi)

    def _gain_family(st, p_gain: float, lo=0.5, hi=1.5):
        # gamma(p) = (1 / r_Sigma) * rho_Sigma^(-p) = sqrt(var_w/var_q) * (sqrt(var_w*var_q)/cov_wq)^p
        vw, vq, cwq = st["var_w"], st["var_q"], st["cov_wq"]
        ok = (vw > 1e-12) & (vq > 1e-12) & (cwq > 1e-12)
        inv_r = torch.sqrt((vw / vq.clamp(min=1e-12)).clamp(min=1e-12))
        rho = (cwq / torch.sqrt((vw * vq).clamp(min=1e-24)).clamp(min=1e-12)).clamp(1e-4, 1.0)
        g = torch.where(ok, inv_r * rho.pow(-p_gain), torch.ones_like(vw))
        return g.clamp(lo, hi)

    # Degenerate-channel & rho_Sigma telemetry (Astra Section 4.3!)
    all_rho_s, all_g_raw, n_tot_ch, n_cov_le0, n_clamped = [], [], 0, 0, 0
    for st in frozen_state:
        vw, vq, cwq = st["var_w"], st["var_q"], st["cov_wq"]
        n_tot_ch += int(vw.numel())
        n_cov_le0 += int((cwq <= 1e-12).sum().item())
        ok = (vw > 1e-12) & (vq > 1e-12) & (cwq > 1e-12)
        rho = (cwq[ok] / torch.sqrt((vw[ok] * vq[ok]).clamp(min=1e-24))).clamp(-1.0, 1.0)
        g_raw = (vw[ok] / cwq[ok]).clamp(min=1e-12)
        n_clamped += int(((g_raw < 0.5) | (g_raw > 1.5)).sum().item())
        all_rho_s.append(rho.numpy())
        all_g_raw.append(g_raw.numpy())
    rho_np = np.concatenate(all_rho_s)
    graw_np = np.concatenate(all_g_raw)
    csur_telemetry = {
        "n_channels": n_tot_ch,
        "frac_cov_le_0": float(n_cov_le0 / max(1, n_tot_ch)),
        "frac_clamped": float(n_clamped / max(1, n_tot_ch)),
        "rho_sigma_p01": float(np.percentile(rho_np, 1)),
        "rho_sigma_p05": float(np.percentile(rho_np, 5)),
        "rho_sigma_p50": float(np.median(rho_np)),
        "gamma_raw_p01": float(np.percentile(graw_np, 1)),
        "gamma_raw_p50": float(np.median(graw_np)),
        "gamma_raw_p95": float(np.percentile(graw_np, 95)),
        "gamma_raw_p99": float(np.percentile(graw_np, 99)),
        "gamma_raw_p999": float(np.percentile(graw_np, 99.9)),
        "gamma_raw_max": float(np.max(graw_np)),
    }
    print(f"  [C-SUR Telemetry] cov<=0: {100*csur_telemetry['frac_cov_le_0']:.4f}% | clamped: {100*csur_telemetry['frac_clamped']:.3f}% | "
          f"rho_Sigma p05/p50={csur_telemetry['rho_sigma_p05']:.4f}/{csur_telemetry['rho_sigma_p50']:.4f} | "
          f"gamma_raw p50/p99/p999={csur_telemetry['gamma_raw_p50']:.4f}/{csur_telemetry['gamma_raw_p99']:.3f}/{csur_telemetry['gamma_raw_p999']:.3f}", flush=True)

    csur_list = [_safe_ratio(st["var_w"], st["cov_wq"], 1.0) for st in frozen_state]
    csur_norm_list = [g / torch.exp(torch.log(g.clamp(min=1e-6)).mean()) for g in csur_list]
    methods = {
        "baseline_none":     [torch.ones(st["ew_hc"].shape[0], dtype=torch.float64) for st in frozen_state],
        "global_c_1.04":     [torch.full((st["ew_hc"].shape[0],), 1.04, dtype=torch.float64) for st in frozen_state],
        "global_c_1.05":     [torch.full((st["ew_hc"].shape[0],), 1.05, dtype=torch.float64) for st in frozen_state],
        "global_c_1.06":     [torch.full((st["ew_hc"].shape[0],), 1.06, dtype=torch.float64) for st in frozen_state],
        "ER_hcal_p1.0":      [_safe_ratio(st["ew_hc"], st["eq_hc"], 0.5) for st in frozen_state],
        "ER_centered_var":   [_safe_ratio(st["var_w"], st["var_q"], 0.5) for st in frozen_state],
        "gain_p0.5":         [_gain_family(st, 0.5) for st in frozen_state],
        "C_SUR_exact":       csur_list,
        "gain_p1.5":         [_gain_family(st, 1.5) for st in frozen_state],
        "ER_diag_p1.0":      [_safe_ratio(st["ew_dg"], st["eq_dg"], 0.5) for st in frozen_state],
        "SUR_uncentered":    [_safe_ratio(st["ew_hc"], st["wq_hc"], 1.0) for st in frozen_state],
        "C_SUR_permuted":    [g[torch.from_numpy(rng.permutation(g.shape[0]))] for g in csur_list],
        "C_SUR_norm_geom1":  csur_norm_list,
        "C_SUR_scalar_mat":  [
            torch.full((st["ew_hc"].shape[0],), float((st["var_w"].sum() / st["cov_wq"].sum().clamp(min=1e-12)).clamp(0.5, 1.5)), dtype=torch.float64)
            for st in frozen_state
        ],
    }

    results = {
        "codes_sha256": base_hash, "bit_budget": bit_budget,
        "quant_time_s": float(time.perf_counter() - t0),
        "csur_telemetry": csur_telemetry, "methods": {},
    }
    chunk_cache = {}
    for mname, gammas in methods.items():
        h_post = _set_gammas(model, frozen_state, gammas, dev)
        assert h_post == base_hash, f"Hash mismatch on {mname}!"
        kl_v, val_n = eval_kl_vs_teacher(model, c4["val"], teacher_lp)
        wt2_p, wt2_n, wt2_c = eval_ppl_direct(model, wt2["test"])
        c4_p, c4_n, c4_c = eval_ppl_direct(model, c4["test"])
        chunk_cache[mname] = (wt2_c, c4_c)
        g_all = np.concatenate([g.numpy() for g in gammas])
        results["methods"][mname] = {
            "wt2_ppl": float(wt2_p), "wt2_nll": float(wt2_n),
            "c4_ppl": float(c4_p), "c4_nll": float(c4_n),
            "kl_teacher": float(kl_v), "val_nll": float(val_n),
            "g_med": float(np.median(g_all)), "g_p99": float(np.percentile(g_all, 99)),
        }
        print(
            f"  [{mname:<18}] WT2={wt2_p:9.3f} C4={c4_p:9.3f} KL={kl_v:6.4f} val={val_n:.4f} (g_med={results['methods'][mname]['g_med']:.4f})",
            flush=True,
        )

    # Exact MBB paired significance tests for C_SUR_exact vs every key baseline!
    sig = {}
    w_csur, c_csur = chunk_cache["C_SUR_exact"]
    for ref in ["baseline_none", "global_c_1.05", "ER_hcal_p1.0", "ER_centered_var", "ER_diag_p1.0", "C_SUR_permuted", "C_SUR_scalar_mat"]:
        w_r, c_r = chunk_cache[ref]
        sig[f"C_SUR_vs_{ref}"] = {
            "wt2": paired_nll_significance("C_SUR_exact", w_csur, ref, w_r, block_len=4),
            "c4":  paired_nll_significance("C_SUR_exact", c_csur, ref, c_r, block_len=4),
        }
        print(
            f"  [SIG C_SUR vs {ref:<16}] WT2_gain={sig[f'C_SUR_vs_{ref}']['wt2']['nll_gain']:+.5f} (p={sig[f'C_SUR_vs_{ref}']['wt2']['p_mbb']:.4f}) | "
            f"C4_gain={sig[f'C_SUR_vs_{ref}']['c4']['nll_gain']:+.5f} (p={sig[f'C_SUR_vs_{ref}']['c4']['p_mbb']:.4f})",
            flush=True,
        )
    results["significance"] = sig

    del model, frozen_state, teacher_lp
    gc.collect(); torch.cuda.empty_cache()
    return results


def main():
    t0 = time.perf_counter()
    data = json.load(open(OUT_PATH)) if OUT_PATH.exists() else {
        "meta": {"stage": "2B_CSUR_ZeroTuning_Transfer", "repro": get_repro_metadata()},
        "cells": {},
    }
    cells = [
        ("Qwen/Qwen2.5-7B",      128, "gptq",            2),
        ("Qwen/Qwen2.5-7B",      128, "global_scale_qp", 2),
        ("Qwen/Qwen2.5-7B",        0, "global_scale_qp", 2),
        ("Qwen/Qwen2.5-3B",      128, "gptq",            4),
        ("unsloth/Llama-3.2-3B", 128, "gptq",            4),
        ("Qwen/Qwen2.5-3B",      128, "jarq",            4),
        ("Qwen/Qwen2.5-3B",      128, "jointq_affine",   4),
    ]
    for model_id, had_blk, solver, bs in cells:
        mshort = model_id.split("/")[-1]
        htag = f"had{had_blk}" if had_blk > 0 else "unrot"
        ckey = f"{mshort}__{htag}__{solver}"
        if ckey in data["cells"]:
            print(f"[SKIP] {ckey}", flush=True)
            continue
        data["cells"][ckey] = run_cell(model_id, had_blk, solver, seed=42, batch_size=bs)
        atomic_save(OUT_PATH, data)
    print(f"\nPHASE 2B C-SUR TRANSFER COMPLETE in {(time.perf_counter()-t0)/60.0:.1f} min -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
