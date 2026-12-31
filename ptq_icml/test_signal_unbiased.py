#!/usr/bin/env python3
"""
Killer Hypothesis Test: Signal-Unbiased Restoration (SUR) vs Energy Restoration (ER) vs Global Constant c vs Diag-H.

Under the H-orthogonal projection decomposition:
    y_hat = s * q^T x = beta(s) * y + eta_perp,   E[y * eta_perp] = 0,
where beta(s) = s * (w^T H q) / (w^T H w):
  - MSE-optimal scale:        s_MSE = (w^T H q)/(q^T H q)  => beta = rho^2, E[y_hat^2]/E[y^2] = rho^2
  - Energy Restoration (ER):  s_ER  = sqrt(w^T H w / q^T H q) => beta = rho  (ONLY HALF FIXED!), E = 1
  - Signal-Unbiased (SUR):    s_SU  = (w^T H w)/(w^T H q)     => beta = 1.0  (EXACT UNBIASED SIGNAL!), E = 1/rho^2!

Note: Because q is already near s_MSE (r ~= rho), s_SU / s_cur = (w^T H w) / (w^T H q) ~= 1/rho^2 ~= 1.04!
Also tests:
  - Interpolated exponent p in {0.0, 1.0 (ER), 1.5, 2.0 (p2), 2.5} on H_c
  - Exact Signal-Unbiased s_SU = (w^T H_c w) / (w^T H_c q) (and exact centered-covariance SUR!)
  - Channel-permuted SUR control
  - Best global constant c in {1.04, 1.05, 1.06, 1.08}
  - Diag-H (p=1.0)
Across all 4 key cells:
  1. Qwen2.5-3B | had128 | gptq
  2. Qwen2.5-3B | had128 | global_scale_qp
  3. Qwen2.5-3B | unrot  | global_scale_qp
  4. Llama-3.2-3B | had128 | gptq
  5. Llama-3.2-3B | had128 | global_scale_qp
  6. Llama-3.2-3B | unrot  | global_scale_qp
"""

import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from ptq_icml.data import (
    get_sequential_sublayer_groups,
    load_c4_splits,
    load_model_cpu,
    load_tokenizer,
    load_wt2_splits,
)
from ptq_icml.metrics import collect_teacher_logprobs, eval_kl_vs_teacher, eval_ppl_direct, run_decoder_layer
from ptq_icml.phase2_engine import collect_stage_stats
from ptq_icml.quant_ops import (
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    global_scale_qp,
    strong_gptq,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

OUT_PATH = Path("/home/kaiky/ann-ip/ptq_icml/results/phase25_signal_unbiased.json")


def atomic_save(path: Path, data: Dict):
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


@torch.no_grad()
def _set_gammas(model, frozen_state: List[Dict], gammas: List[torch.Tensor], dev: torch.device):
    for st, g in zip(frozen_state, gammas):
        layer = model.model.layers[st["layer"]]
        mod = layer
        for attr in st["name"].split("."):
            mod = getattr(mod, attr)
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


@torch.no_grad()
def run_cell(model_id: str, had_blk: int, solver: str, seed: int = 42) -> Dict:
    mshort = model_id.split("/")[-1]
    htag = f"had{had_blk}" if had_blk > 0 else "unrot"
    print(f"\n{'='*90}\n[SUR TEST] {mshort} | {htag} | {solver}\n{'='*90}", flush=True)

    tok = load_tokenizer(model_id)
    wt2 = load_wt2_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, seed=seed)
    c4 = load_c4_splits(tok, n_calib=128, n_val=64, calib_seqlen=512, eval_seqlen=1024, n_test_chunks=128, seed=seed)
    dev = torch.device("cuda")

    m_fp = load_model_cpu(model_id)
    teacher_lp = collect_teacher_logprobs(m_fp, c4["val"], n_seqs=16)
    del m_fp; gc.collect(); torch.cuda.empty_cache()

    model = load_model_cpu(model_id)
    n_c, seqlen = c4["calib"].shape
    d_model = model.config.hidden_size
    model.model.embed_tokens.to(dev)
    h_c = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, 4):
        h_c[s : s + 4] = model.model.embed_tokens(c4["calib"][s : s + 4].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")
    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_c[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")
    h_v_dummy = h_c[:4]

    frozen_state: List[Dict] = []
    for l_idx, layer in enumerate(model.model.layers):
        layer.to(dev)
        for stage_mods in get_sequential_sublayer_groups(layer):
            H_c_d, mu_d, _, _ = collect_stage_stats(layer, h_c, h_v_dummy, pos_ids, cos_sin, stage_mods, dev, n_folds=1, batch_size=4)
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

                H_c_p = H_c_in[perm][:, perm]
                mu_p = mu_in[perm].to(torch.float64)
                W32, Q32, Hc32 = W_p.to(torch.float32), Q_p.to(torch.float32), H_c_p.to(torch.float32)
                dh_c = torch.diag(H_c_p).to(torch.float64).clamp(min=0.0)

                ew_hc = (W32.to(torch.float64) * (W32 @ Hc32).to(torch.float64)).sum(dim=1)
                eq_hc = (Q32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1)
                wq_hc = (W32.to(torch.float64) * (Q32 @ Hc32).to(torch.float64)).sum(dim=1)
                ew_dg = ((W_p * W_p) * dh_c.unsqueeze(0)).sum(dim=1)
                eq_dg = ((Q_p * Q_p) * dh_c.unsqueeze(0)).sum(dim=1)
                wq_dg = ((W_p * Q_p) * dh_c.unsqueeze(0)).sum(dim=1)

                # Centered covariance terms: Cov(y, y) = 0.5*ew_hc - (w^T mu)^2, Cov(y, y_hat) = 0.5*wq_hc - (w^T mu)(q^T mu)
                w_mu = W_p @ mu_p
                q_mu = Q_p @ mu_p
                var_w = (0.5 * ew_hc - w_mu * w_mu).clamp(min=1e-12)
                cov_wq = (0.5 * wq_hc - w_mu * q_mu)

                frozen_state.append({
                    "layer": l_idx, "name": name, "hadamard_block": had_blk, "invperm": invperm.cpu(),
                    "Qi_u8": Qi_p.to(torch.uint8).cpu().numpy(), "Sc": Sc.cpu(), "Zp": Zp.cpu(),
                    "ew_hc": ew_hc.cpu(), "eq_hc": eq_hc.cpu(), "wq_hc": wq_hc.cpu(),
                    "ew_dg": ew_dg.cpu(), "eq_dg": eq_dg.cpu(), "wq_dg": wq_dg.cpu(),
                    "var_w": var_w.cpu(), "cov_wq": cov_wq.cpu(),
                })
                Q_unp = Q_p[:, invperm]
                Q_final = apply_block_hadamard_right(Q_unp, had_blk) if had_blk > 0 else Q_unp
                mod.weight.data.copy_(Q_final.to(mod.weight.dtype))
        for s in range(0, n_c, 4):
            h_c[s : s + 4] = run_decoder_layer(layer, h_c[s : s + 4].to(dev), pos_ids, cos_sin).cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()

    del h_c, cos_sin; gc.collect(); torch.cuda.empty_cache()

    rng = np.random.default_rng(seed + 777)

    def _safe_ratio(num, den, p=1.0, lo=0.5, hi=1.5):
        ok = (num > 1e-12) & (den > 1e-12)
        r = torch.where(ok, num / den.clamp(min=1e-12), torch.ones_like(num))
        return r.clamp(min=1e-12).pow(p).clamp(lo, hi)

    methods = {}
    # 1. Baseline & Global constants
    for c_val in [1.00, 1.04, 1.05, 1.06, 1.08]:
        methods[f"global_c_{c_val:.2f}"] = [torch.full((st["ew_hc"].shape[0],), c_val, dtype=torch.float64) for st in frozen_state]

    # 2. H_c Energy Restoration sweep p in {1.0, 1.5, 2.0, 2.5}
    for p_val in [1.0, 1.5, 2.0, 2.5]:
        methods[f"ER_hcal_p{p_val:.1f}"] = [_safe_ratio(st["ew_hc"], st["eq_hc"], 0.5 * p_val) for st in frozen_state]

    # 3. EXACT Signal-Unbiased Restoration (SUR): s_SU = (w^T H_c w) / (w^T H_c q)  [ZERO TUNABLE EXPONENTS!]
    sur_list = [_safe_ratio(st["ew_hc"], st["wq_hc"], 1.0) for st in frozen_state]
    methods["SUR_hcal_exact"] = sur_list
    methods["SUR_hcal_half"] = [_safe_ratio(st["ew_hc"], st["wq_hc"], 0.5) for st in frozen_state]
    methods["SUR_hcal_p075"] = [_safe_ratio(st["ew_hc"], st["wq_hc"], 0.75) for st in frozen_state]
    methods["SUR_hcal_permuted"] = [g[torch.from_numpy(rng.permutation(g.shape[0]))] for g in sur_list]

    # 4. Centered-Covariance SUR: Cov(y, y) / Cov(y, y_hat)
    methods["SUR_centered_cov"] = [_safe_ratio(st["var_w"], st["cov_wq"], 1.0) for st in frozen_state]

    # 5. Diag-H ER (p=1.0) & Diag-H SUR
    methods["ER_diag_p1.0"] = [_safe_ratio(st["ew_dg"], st["eq_dg"], 0.5) for st in frozen_state]
    methods["SUR_diag_exact"] = [_safe_ratio(st["ew_dg"], st["wq_dg"], 1.0) for st in frozen_state]

    # 6. Global scalar SUR (1 scalar per matrix = sum(w^T H w)/sum(w^T H q))
    methods["SUR_scalar_matrix"] = [
        torch.full((st["ew_hc"].shape[0],), float((st["ew_hc"].sum() / st["wq_hc"].sum().clamp(min=1e-12)).clamp(0.5, 1.5)), dtype=torch.float64)
        for st in frozen_state
    ]

    results = {}
    for mname, gammas in methods.items():
        _set_gammas(model, frozen_state, gammas, dev)
        kl_v, val_n = eval_kl_vs_teacher(model, c4["val"], teacher_lp)
        wt2_p, wt2_n, _ = eval_ppl_direct(model, wt2["test"])
        c4_p, c4_n, _ = eval_ppl_direct(model, c4["test"])
        g_all = np.concatenate([g.numpy() for g in gammas])
        results[mname] = {
            "wt2_ppl": float(wt2_p), "c4_ppl": float(c4_p), "kl_teacher": float(kl_v), "val_nll": float(val_n),
            "g_med": float(np.median(g_all)), "g_p95": float(np.percentile(g_all, 95)), "g_p99": float(np.percentile(g_all, 99)),
        }
        print(
            f"  [{mname:<20}] WT2={wt2_p:9.3f} C4={c4_p:9.3f} KL={kl_v:6.4f} val={val_n:.4f} "
            f"(g_med={results[mname]['g_med']:.4f}, p99={results[mname]['g_p99']:.3f})",
            flush=True,
        )

    del model, frozen_state, teacher_lp
    gc.collect(); torch.cuda.empty_cache()
    return results


def main():
    t0 = time.perf_counter()
    data = json.load(open(OUT_PATH)) if OUT_PATH.exists() else {"cells": {}}
    cells = [
        ("Qwen/Qwen2.5-3B",      128, "gptq"),
        ("Qwen/Qwen2.5-3B",      128, "global_scale_qp"),
        ("Qwen/Qwen2.5-3B",        0, "global_scale_qp"),
        ("unsloth/Llama-3.2-3B", 128, "gptq"),
        ("unsloth/Llama-3.2-3B", 128, "global_scale_qp"),
        ("unsloth/Llama-3.2-3B",   0, "global_scale_qp"),
    ]
    for model_id, had_blk, solver in cells:
        mshort = model_id.split("/")[-1]
        htag = f"had{had_blk}" if had_blk > 0 else "unrot"
        ckey = f"{mshort}__{htag}__{solver}"
        if ckey in data["cells"]:
            print(f"[SKIP] {ckey}", flush=True)
            continue
        data["cells"][ckey] = run_cell(model_id, had_blk, solver)
        atomic_save(OUT_PATH, data)
    print(f"\nSUR TEST COMPLETE in {(time.perf_counter()-t0)/60.0:.1f} min -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
