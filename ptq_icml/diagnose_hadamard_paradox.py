#!/usr/bin/env python3
"""
15-Minute Surgical Dissection of the Hadamard Paradox on Qwen2.5-3B (hadamard_block=128, INT2 g=128).

Why did `had128_global_scale_qp` (ZERO discrete flips!) reduce held-out E_val by -4.4% (65558 -> 62648)
yet DEGRADE WT2 (16.521 -> 16.901), C4 (21.524 -> 22.017), and KL (0.4493 -> 0.4780)?

Tests all 6 causal hypotheses cleanly in ~15 minutes total:
  0. Baseline had128_gptq (from Phase 1A: 16.521 / 21.524 / KL 0.4493) + measure its exact output variance ratio!
  1. had128_gscale_nooffset : GlobalScaleQP with use_offset=False (centered z_int fixed) -> tests free-offset drift
  2. had128_pergroup_affine : Independent per-group 2x2 (alpha_g, z_g) refit (NO cross-group coupling!) -> tests 172-param overfitting
  3. had128_gscale_varpres  : GlobalScaleQP followed by exact per-row output variance restoration
                              Q_row <- Q_row * sqrt(w^T H w / (q^T H q)) -> tests orthogonal-projection shrinkage!
  4. had128_gscale_damped   : GlobalScaleQP with 50% interpolation toward GPTQ scales (0.5*theta_qp + 0.5*theta_gptq)
  5. had128_asym050_gptq    : Asymmetric Teacher-Aligned GPTQ (teacher_alpha=0.50) -> tests X_q vs X_fp mismatch
  6. had128_asym050_gscale  : Asymmetric Teacher-Aligned GPTQ + GlobalScaleQP (teacher_alpha=0.50)
  7. had128_fixedscale_cd   : Pure 1-opt CD (2 rounds) holding had128_gptq's scales FROZEN (NO GlobalScaleQP!)
  8. had128_fixedscale_tgcd : Pure t-Gated 1-opt CD (tau=2.0) holding had128_gptq's scales FROZEN!
"""

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict

import torch

from ptq_icml.data import get_sequential_sublayer_groups, load_c4_splits, load_model_cpu, load_tokenizer, load_wt2_splits
from ptq_icml.gated_ops import _collect_stage_hessians_gpu_folds
from ptq_icml.metrics import collect_teacher_logprobs, eval_kl_vs_teacher, eval_ppl_direct, run_decoder_layer
from ptq_icml.quant_ops import (
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    eval_hessian_loss,
    global_scale_qp,
    strong_gptq,
)

RESULTS_DIR = Path("/home/kaiky/ann-ip/ptq_icml/results")
OUT_PATH = RESULTS_DIR / "phase2_hadamard_dissection.json"


@torch.no_grad()
def per_group_affine_refit(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size=128):
    """Independent per-group 2x2 (alpha_g, z_g) refit ignoring cross-group off-diagonals."""
    d_out, d_in = W_p.shape
    n_g = (d_in + group_size - 1) // group_size
    Q = Q_p.to(torch.float64).clone()
    W = W_p.to(torch.float64)
    Qi = Qi_p.to(torch.float64)
    H = H_p.to(torch.float64)
    Sc_o = Sc.to(torch.float64).clone()
    Zp_o = Zp.to(torch.float64).clone()
    for g_id in range(n_g):
        g0, g1 = g_id * group_size, min((g_id + 1) * group_size, d_in)
        H_BB = H[g0:g1, g0:g1]
        H1 = H_BB.sum(dim=1)
        a22 = float(H1.sum().item())
        q_g = Qi[:, g0:g1]
        r_B = W[:, g0:g1] @ H_BB
        a11 = (q_g * (q_g @ H_BB)).sum(dim=1)
        a12 = (q_g * H1.unsqueeze(0)).sum(dim=1)
        r1 = (q_g * r_B).sum(dim=1)
        r2 = r_B.sum(dim=1)
        det = a11 * a22 - a12 * a12
        ok = det > 1e-12
        det_s = torch.where(ok, det, torch.ones_like(det))
        a_n = (a22 * r1 - a12 * r2) / det_s
        z_n = (-a12 * r1 + a11 * r2) / det_s
        ok = ok & (a_n >= 1e-6)
        cand = z_n.unsqueeze(1) + a_n.unsqueeze(1) * q_g
        Q[ok, g0:g1] = cand[ok]
        Sc_o[ok, g_id] = a_n[ok]
        Zp_o[ok, g_id] = z_n[ok]
    return Q, Sc_o, Zp_o


@torch.no_grad()
def fixed_scale_cd(W_p, Q_p, Qi_p, Sc, Zp, H_p, H_folds_p=None, bits=2, group_size=128, tau=-1e9, n_rounds=2):
    """Pure discrete 1-opt CD (optional directional t-gate) holding GPTQ's (Sc, Zp) 100% FROZEN!"""
    dev = W_p.device
    d_out, d_in = W_p.shape
    Q32 = Q_p.to(torch.float32).clone()
    W32 = W_p.to(torch.float32)
    Qi32 = Qi_p.to(torch.float32).clone()
    Sc32 = Sc.to(torch.float32)
    Zp32 = Zp.to(torch.float32)
    H32 = H_p.to(torch.float32)
    q_grid = torch.arange(1 << bits, device=dev, dtype=torch.float32).unsqueeze(0)
    use_gate = (H_folds_p is not None) and (tau > -1e8)
    M = int(H_folds_p.shape[0]) if use_gate else 1
    inv_sqrt_M = 1.0 / math.sqrt(float(M))
    H_f_diag = torch.diagonal(H_folds_p, dim1=1, dim2=2) if use_gate else None
    H_diag = torch.diag(H32)

    acc_tot, rej_tot = 0, 0
    for _ in range(n_rounds):
        D32 = Q32 - W32
        grad_m = D32 @ H32
        grad_f = torch.einsum("ri,mij->mrj", D32, H_folds_p) if use_gate else None
        rd_acc = 0
        for b0 in range(0, d_in, 128):
            b1 = min(b0 + 128, d_in)
            nb = b1 - b0
            H_blk = H32[b0:b1, b0:b1]
            g_blk = grad_m[:, b0:b1].clone()
            Hf_blk = H_folds_p[:, b0:b1, b0:b1] if use_gate else None
            gf_blk = grad_f[:, :, b0:b1].clone() if use_gate else None
            delta_blk = torch.zeros((d_out, nb), device=dev, dtype=torch.float32)
            for loc in range(nb):
                j = b0 + loc
                g_id = j // group_size
                w_cands = Zp32[:, g_id : g_id + 1] + Sc32[:, g_id : g_id + 1] * q_grid
                dw_all = w_cands - Q32[:, j : j + 1]
                gains = -2.0 * g_blk[:, loc : loc + 1] * dw_all - H_diag[j] * (dw_all * dw_all)
                best_g, best_idx = gains.max(dim=1)
                imp = best_g > 1e-9
                if imp.any():
                    best_dw_c = dw_all.gather(1, best_idx.unsqueeze(1)).squeeze(1)
                    best_qi_c = q_grid[0, best_idx]
                    ch = best_qi_c != Qi32[:, j]
                    if use_gate:
                        gf_j = gf_blk[:, :, loc]  # [M, d_out]
                        hd_j = H_f_diag[:, j].unsqueeze(1)
                        gm = -2.0 * gf_j * best_dw_c.unsqueeze(0) - hd_j * (best_dw_c * best_dw_c).unsqueeze(0)
                        mg = gm.mean(dim=0)
                        se = gm.std(dim=0, unbiased=True) * inv_sqrt_M
                        t_v = mg / (se + 1e-12)
                        ok = imp & (mg > 1e-9) & (t_v >= tau)
                    else:
                        ok = imp
                    rd_acc += int((ok & ch).sum().item())
                    rej_tot += int((imp & (~ok) & ch).sum().item())
                    dw = torch.where(ok, best_dw_c, torch.zeros_like(best_dw_c))
                    Q32[:, j] += dw
                    Qi32[:, j] = torch.where(ok, best_qi_c, Qi32[:, j])
                    delta_blk[:, loc] = dw
                    if loc + 1 < nb:
                        g_blk[:, loc + 1 :].add_(dw.unsqueeze(1) * H_blk[loc : loc + 1, loc + 1 :])
                        if use_gate:
                            gf_blk[:, :, loc + 1 :] += dw.view(1, d_out, 1) * Hf_blk[:, loc : loc + 1, loc + 1 :]
            if b1 < d_in:
                grad_m[:, b1:].addmm_(delta_blk, H32[b0:b1, b1:])
                if use_gate:
                    for m_i in range(M):
                        grad_f[m_i, :, b1:].addmm_(delta_blk, H_folds_p[m_i, b0:b1, b1:])
        acc_tot += rd_acc
        if rd_acc == 0:
            break
    return Q32.to(torch.float64), Qi32.to(torch.float64), acc_tot, rej_tot


@torch.no_grad()
def run_variant(model_id, c4, wt2, teacher_lp, variant: str, teacher_alpha: float = 0.0) -> Dict:
    dev = torch.device("cuda")
    t0 = time.perf_counter()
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

    h_fp = h_c.clone() if teacher_alpha > 0.0 else None
    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_c[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    var_ratios = []
    e_val_tot = 0.0
    e_cal_tot = 0.0
    l2_tot = 0.0
    acc_tot, rej_tot = 0, 0

    for layer in model.model.layers:
        layer.to(dev)
        h_fp_next = None
        if h_fp is not None:
            h_fp_next = torch.empty_like(h_fp)
            for s in range(0, n_c, 4):
                h_fp_next[s : s + 4] = run_decoder_layer(layer, h_fp[s : s + 4].to(dev), pos_ids, cos_sin).cpu()

        for stage_mods in get_sequential_sublayer_groups(layer):
            n_f = 8 if variant == "fixedscale_tgcd" else 1
            H_c_d, H_v_d, H_f_d, C_fp_d = _collect_stage_hessians_gpu_folds(
                layer, h_c, h_v, pos_ids, cos_sin, stage_mods, dev,
                n_folds=n_f, batch_size=4, hidden_fp=h_fp,
            )
            for name, mod in stage_mods:
                W0 = mod.weight.data.to(dev, dtype=torch.float64)
                H_c, H_v = H_c_d[name], H_v_d[name]
                W_tgt = W0
                if teacher_alpha > 0.0 and C_fp_d[name] is not None:
                    d_in = H_c.shape[0]
                    damp_a = 0.01 * float(torch.mean(torch.diag(H_c)).item())
                    L_a = torch.linalg.cholesky(H_c + max(damp_a, 1e-6) * torch.eye(d_in, device=dev, dtype=torch.float64))
                    delta_W = torch.cholesky_solve((W0 @ (C_fp_d[name] - H_c)).T, L_a).T
                    W_tgt = W0 + teacher_alpha * delta_W

                W_in = apply_block_hadamard_right(W_tgt, 128)
                H_c_in = apply_block_hadamard_hessian(H_c, 128)
                st = strong_gptq(W_in, H_c_in, bits=2, group_size=128, damping_rel=0.01, actorder=True)
                W_p, H_p, Q_p, Qi_p, Sc, Zp = st["W_p"], st["H_p"], st["Q_p"], st["Qi_p"], st["Sc"], st["Zp"]
                perm, invperm = st["perm"], st["invperm"]

                if variant == "gptq":
                    pass
                elif variant == "gscale_nooffset":
                    Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128, use_offset=False)
                elif variant == "pergroup_affine":
                    Q_p, Sc, Zp = per_group_affine_refit(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128)
                elif variant == "gscale_varpres":
                    Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128, use_offset=True)
                    # Exact per-row output variance restoration: scale row by sqrt(w^T H w / (q^T H q))!
                    H32 = H_p.to(torch.float32)
                    W32, Q32 = W_p.to(torch.float32), Q_p.to(torch.float32)
                    var_w = (W32 * (W32 @ H32)).sum(dim=1).clamp(min=1e-12)
                    var_q = (Q32 * (Q32 @ H32)).sum(dim=1).clamp(min=1e-12)
                    ratio = torch.sqrt(var_w / var_q).clamp(0.5, 1.5).to(torch.float64)
                    Q_p = Q_p * ratio.unsqueeze(1)
                elif variant == "gscale_half":
                    Q_qp, _, _, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128, use_offset=True)
                    Q_p = 0.5 * Q_qp + 0.5 * Q_p
                elif variant == "asym_gscale":
                    Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, 128, use_offset=True)
                elif variant == "fixedscale_cd":
                    Q_p, Qi_p, a, r = fixed_scale_cd(W_p, Q_p, Qi_p, Sc, Zp, H_p, None, bits=2, group_size=128, tau=-1e9, n_rounds=2)
                    acc_tot += a; rej_tot += r
                elif variant == "fixedscale_tgcd":
                    H_f = H_f_d[name]
                    H_f_in = torch.stack([apply_block_hadamard_hessian(H_f[m], 128) for m in range(8)], dim=0)
                    damp_f = 0.01 * float(torch.mean(torch.diag(H_c_in)).item())
                    H_f_p = H_f_in[:, perm][:, :, perm].contiguous()
                    H_f_p[:, torch.arange(H_p.shape[0], device=dev), torch.arange(H_p.shape[0], device=dev)] += damp_f
                    Q_p, Qi_p, a, r = fixed_scale_cd(W_p, Q_p, Qi_p, Sc, Zp, H_p, H_f_p, bits=2, group_size=128, tau=2.0, n_rounds=2)
                    acc_tot += a; rej_tot += r

                # Track exact output variance ratio q^T H q / w^T H w!
                Q_final = apply_block_hadamard_right(Q_p[:, invperm], 128).to(mod.weight.dtype)
                Q64 = Q_final.to(torch.float64)
                H32 = H_c.to(torch.float32)
                W32, Q32 = W0.to(torch.float32), Q64.to(torch.float32)
                vw = float((W32 * (W32 @ H32)).sum().item())
                vq = float((Q32 * (Q32 @ H32)).sum().item())
                var_ratios.append(vq / max(vw, 1e-12))

                e_cal_tot += eval_hessian_loss(Q64, W0, H_c)
                e_val_tot += eval_hessian_loss(Q64, W0, H_v)
                l2_tot += float((Q64 - W0).pow(2).sum().item())
                mod.weight.data.copy_(Q_final)

        for s in range(0, n_c, 4):
            h_c[s : s + 4] = run_decoder_layer(layer, h_c[s : s + 4].to(dev), pos_ids, cos_sin).cpu()
        for s in range(0, n_v, 4):
            h_v[s : s + 4] = run_decoder_layer(layer, h_v[s : s + 4].to(dev), pos_ids, cos_sin).cpu()
        if h_fp_next is not None:
            h_fp = h_fp_next
        layer.to("cpu")
        torch.cuda.empty_cache()

    kl_val, val_nll = eval_kl_vs_teacher(model, c4["val"], teacher_lp)
    wt2_ppl, _, _ = eval_ppl_direct(model, wt2["test"])
    c4_ppl, _, _ = eval_ppl_direct(model, c4["test"])
    del model; gc.collect(); torch.cuda.empty_cache()

    rec = {
        "variant": variant,
        "teacher_alpha": teacher_alpha,
        "wt2_ppl": wt2_ppl,
        "c4_ppl": c4_ppl,
        "kl_teacher": kl_val,
        "val_nll": val_nll,
        "E_cal": e_cal_tot,
        "E_val": e_val_tot,
        "l2_drift_sq": l2_tot,
        "mean_out_var_ratio": float(sum(var_ratios) / len(var_ratios)),
        "min_out_var_ratio": float(min(var_ratios)),
        "acc_flips": acc_tot,
        "rej_flips": rej_tot,
        "time_s": float(time.perf_counter() - t0),
    }
    print(
        f"  [{variant:<18} ta={teacher_alpha:.2f}] WT2={wt2_ppl:.3f} | C4={c4_ppl:.3f} | KL={kl_val:.4f} | "
        f"Ev={e_val_tot:.0f} | var_ratio={rec['mean_out_var_ratio']:.4f} | L2^2={l2_tot:.0f} | "
        f"flips={acc_tot}/{acc_tot+rej_tot} | t={rec['time_s']:.0f}s",
        flush=True,
    )
    return rec


def main():
    model_id = "Qwen/Qwen2.5-3B"
    tok = load_tokenizer(model_id)
    wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=42)
    c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=42)
    m_fp = load_model_cpu(model_id)
    teacher_lp = collect_teacher_logprobs(m_fp, c4["val"], n_seqs=16)
    del m_fp; gc.collect(); torch.cuda.empty_cache()

    results = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            results = json.load(f)

    plan = [
        ("had128_gptq_ref",       "gptq",            0.0),
        ("had128_gscale_nooffset","gscale_nooffset", 0.0),
        ("had128_pergroup_affine","pergroup_affine", 0.0),
        ("had128_gscale_varpres", "gscale_varpres",  0.0),
        ("had128_gscale_half",    "gscale_half",     0.0),
        ("had128_asym050_gptq",   "gptq",            0.50),
        ("had128_asym050_gscale", "asym_gscale",     0.50),
        ("had128_fixedscale_cd",  "fixedscale_cd",   0.0),
        ("had128_fixedscale_tgcd","fixedscale_tgcd", 0.0),
    ]
    print("=" * 115)
    print(" HADAMARD PARADOX SURGICAL DISSECTION — Qwen2.5-3B (had128, INT2 g=128, C4-128)")
    print("=" * 115, flush=True)
    for tag, var, ta in plan:
        if tag in results:
            r = results[tag]
            print(f"  [SKIP] {tag}: WT2={r['wt2_ppl']:.3f} C4={r['c4_ppl']:.3f} KL={r['kl_teacher']:.4f} var={r['mean_out_var_ratio']:.4f}")
            continue
        results[tag] = run_variant(model_id, c4, wt2, teacher_lp, var, ta)
        with open(OUT_PATH.with_suffix(".json.tmp"), "w") as f:
            json.dump(results, f, indent=2)
        os.replace(OUT_PATH.with_suffix(".json.tmp"), OUT_PATH)


if __name__ == "__main__":
    main()
