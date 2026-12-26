"""
Layer-by-layer LLM PTQ pipeline supporting:
  - True Sequential intrablock quantization (q/k/v -> o_proj -> gate/up -> down_proj)
    vs Simultaneous intrablock hooks (Phase 1B ablation!)
  - Independent held-out validation Hessian H_val measurement at EVERY linear projection
    (measuring E_calib AND E_heldout BEFORE & AFTER refinement AND AFTER BF16 cast!)
  - Optional K-fold calibration Hessians H_folds for per-move directional t-stat audit
  - Optional block Walsh-Hadamard incoherence rotation (QuaRot-style)
"""

import gc
import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import get_linear_sublayers, get_sequential_sublayer_groups
from .metrics import run_decoder_layer
from .quant_ops import (
    apply_block_hadamard_hessian,
    apply_block_hadamard_right,
    cd_converged,
    eval_hessian_loss,
    fp64_group_refit,
    global_scale_qp,
    init_gurobi_worker,
    jarq_official,
    jointq_refine,
    strong_gptq,
    two_opt_analytic_refine,
    whole_group_joint_miqp,
)


@torch.no_grad()
def _collect_stage_hessians(
    layer: nn.Module,
    hidden_calib: torch.Tensor,
    hidden_val: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin: Tuple[torch.Tensor, torch.Tensor],
    stage_mods: List[Tuple[str, nn.Linear]],
    device: torch.device,
    batch_size: int = 4,
    n_folds: int = 0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, List[torch.Tensor]]]:
    """
    Collect calibration Hessian H_calib, independent held-out validation Hessian H_val,
    and optionally `n_folds` disjoint fold Hessians H_folds for `stage_mods`.
    Note: All tensors are accumulated in FP64 for exactness.
    """
    H_calib: Dict[str, torch.Tensor] = {}
    H_val: Dict[str, torch.Tensor] = {}
    H_folds: Dict[str, List[torch.Tensor]] = {}
    cnt_calib: Dict[str, int] = {}
    cnt_val: Dict[str, int] = {}
    cnt_folds: Dict[str, List[int]] = {}

    for name, mod in stage_mods:
        d_in = mod.in_features
        H_calib[name] = torch.zeros((d_in, d_in), device=device, dtype=torch.float64)
        H_val[name] = torch.zeros((d_in, d_in), device=device, dtype=torch.float64)
        cnt_calib[name] = 0
        cnt_val[name] = 0
        if n_folds > 0:
            # Store fold Hessians on CPU to keep VRAM small for down_proj (11008x11008)
            H_folds[name] = [torch.zeros((d_in, d_in), device="cpu", dtype=torch.float32) for _ in range(n_folds)]
            cnt_folds[name] = [0] * n_folds

    # 1. Calibration pass
    n_c = hidden_calib.shape[0]
    fold_size = max(1, n_c // n_folds) if n_folds > 0 else n_c
    current_fold = [0]

    def _make_calib_hook(mname: str):
        def _hook(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
            xxt = x.T @ x
            H_calib[mname].add_(xxt.to(torch.float64))
            cnt_calib[mname] += x.shape[0]
            if n_folds > 0:
                f_idx = min(current_fold[0], n_folds - 1)
                H_folds[mname][f_idx].add_(xxt.cpu())
                cnt_folds[mname][f_idx] += x.shape[0]
        return _hook

    hooks = [mod.register_forward_hook(_make_calib_hook(name)) for name, mod in stage_mods]
    for s in range(0, n_c, batch_size):
        e = min(s + batch_size, n_c)
        if n_folds > 0:
            current_fold[0] = min(s // fold_size, n_folds - 1)
        _ = run_decoder_layer(layer, hidden_calib[s:e].to(device), pos_ids, cos_sin)
    for h in hooks:
        h.remove()

    # 2. Independent held-out validation pass
    n_v = hidden_val.shape[0]

    def _make_val_hook(mname: str):
        def _hook(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
            H_val[mname].add_((x.T @ x).to(torch.float64))
            cnt_val[mname] += x.shape[0]
        return _hook

    hooks_v = [mod.register_forward_hook(_make_val_hook(name)) for name, mod in stage_mods]
    for s in range(0, n_v, batch_size):
        e = min(s + batch_size, n_v)
        _ = run_decoder_layer(layer, hidden_val[s:e].to(device), pos_ids, cos_sin)
    for h in hooks_v:
        h.remove()

    # Normalize to (2/T) X^T X
    for name, _ in stage_mods:
        H_calib[name] *= (2.0 / max(1, cnt_calib[name]))
        H_val[name] *= (2.0 / max(1, cnt_val[name]))
        if n_folds > 0:
            for f_idx in range(n_folds):
                H_folds[name][f_idx] *= (2.0 / max(1, cnt_folds[name][f_idx]))

    return H_calib, H_val, H_folds


@torch.no_grad()
def quantize_model_ptq(
    model: nn.Module,
    calib_ids: torch.Tensor,
    val_ids: torch.Tensor,
    method: str,
    bits: int = 2,
    group_size: int = 128,
    damping_rel: float = 0.01,
    true_sequential: bool = True,
    hadamard_block: int = 0,  # 0 = no rotation; e.g. 128 = block Walsh-Hadamard incoherence
    top_rows: int = 240,
    sub_block_size: int = 12,
    tlim: float = 0.03,
    n_workers: int = 16,
    collect_fold_diagnostics: bool = False,
    n_folds: int = 8,
    device: str = "cuda",
    batch_size: int = 4,
    verbose: bool = True,
) -> Dict:
    """
    Supported `method` values for Phase 1 Go/No-Go:
      - "gptq"              : Strong GPTQ (actorder + MSE clip)
      - "global_scale_qp"   : Strong GPTQ + GlobalScaleQP (1x)
      - "global_scale_qp2"  : Strong GPTQ + GlobalScaleQP (2x, invariance/idempotence check)
      - "cd_converged"      : Strong GPTQ + Converged GPU 1-opt CD + GlobalScaleQP
      - "cd_fp64_refit"     : cd_converged + Astra smoke test (exact FP64 group refit on top-K, ZERO code flips)
      - "jarq_official"     : Strong GPTQ + Official JARQ (fixed zp + joint scale LS + bounded Babai)
      - "jointq_scale"      : Strong GPTQ + Official JointQ (1-opt analytical scale elimination, fixed zp)
      - "jointq_affine"     : Strong GPTQ + JointQ-Affine (1-opt analytical (alpha, z) elimination!)
      - "two_opt_analytic"  : jointq_affine + GPU Exact 2-opt pairwise with analytical (alpha, z) elimination
      - "cd_joint_miqp"     : cd_converged + Whole-Group Joint-MIQP (require_code_change=True)
      - "jointq_miqp"       : jointq_affine + Whole-Group Joint-MIQP (require_code_change=True)
    """
    dev = torch.device(device)
    model.eval()
    t_start = time.perf_counter()

    n_c, seqlen = calib_ids.shape
    n_v = val_ids.shape[0]
    d_model = model.config.hidden_size

    # Embed calib & held-out val inputs once
    model.model.embed_tokens.to(dev)
    h_calib = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, batch_size):
        e = min(s + batch_size, n_c)
        h_calib[s:e] = model.model.embed_tokens(calib_ids[s:e].to(dev)).cpu()
    h_val = torch.empty((n_v, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_v, batch_size):
        e = min(s + batch_size, n_v)
        h_val[s:e] = model.model.embed_tokens(val_ids[s:e].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")

    model.model.rotary_emb.to(dev)
    pos_ids = torch.arange(seqlen, device=dev).unsqueeze(0)
    cos_sin = model.model.rotary_emb(h_calib[:1].to(dev), pos_ids)
    model.model.rotary_emb.to("cpu")

    needs_gurobi = method in ("cd_joint_miqp", "jointq_miqp")
    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=init_gurobi_worker) if needs_gurobi else None

    agg = {
        "method": method,
        "bits": bits,
        "group_size": group_size,
        "damping_rel": damping_rel,
        "true_sequential": true_sequential,
        "hadamard_block": hadamard_block,
        "E_calib_gptq": 0.0,
        "E_calib_final_fp64": 0.0,
        "E_calib_final_bf16": 0.0,
        "E_heldout_gptq": 0.0,
        "E_heldout_final_fp64": 0.0,
        "E_heldout_final_bf16": 0.0,
        "n_layers": len(model.model.layers),
        "n_projections": 0,
        "miqp_telemetry": {
            "n_subproblems": 0,
            "n_optimal": 0,
            "n_timeout": 0,
            "n_no_incumbent": 0,
            "n_improved_code": 0,
            "n_improved_cont_only": 0,
            "n_codes_changed": 0,
            "gain_code_local": 0.0,
            "gain_cont_only_local": 0.0,
            "solver_time_s": 0.0,
            "n_exceptions": 0,
            "all_median_gaps": [],
            "all_p90_gaps": [],
        },
        "refiner_stats": {},
        "move_diagnostics_summary": {},
    }
    all_move_diags = []

    try:
        for l_idx, layer in enumerate(model.model.layers):
            t_l0 = time.perf_counter()
            layer.to(dev)

            stages = (
                get_sequential_sublayer_groups(layer)
                if true_sequential
                else [list(get_linear_sublayers(layer).items())]
            )

            for stage_mods in stages:
                use_folds = n_folds if (collect_fold_diagnostics and needs_gurobi) else 0
                H_c_dict, H_v_dict, H_f_dict = _collect_stage_hessians(
                    layer, h_calib, h_val, pos_ids, cos_sin, stage_mods, dev,
                    batch_size=batch_size, n_folds=use_folds,
                )

                for name, mod in stage_mods:
                    W0 = mod.weight.data.to(dev, dtype=torch.float64)
                    H_c = H_c_dict[name]
                    H_v = H_v_dict[name]

                    # Optional block Walsh-Hadamard incoherence rotation on input dim
                    if hadamard_block > 0:
                        W_in = apply_block_hadamard_right(W0, hadamard_block)
                        H_c_in = apply_block_hadamard_hessian(H_c, hadamard_block)
                        H_v_in = apply_block_hadamard_hessian(H_v, hadamard_block)
                    else:
                        W_in, H_c_in, H_v_in = W0, H_c, H_v

                    # Stage 0: Strong GPTQ baseline
                    st = strong_gptq(
                        W_in, H_c_in, bits=bits, group_size=group_size,
                        damping_rel=damping_rel, actorder=True,
                    )
                    W_p, H_p = st["W_p"], st["H_p"]
                    Q_p, Qi_p = st["Q_p"], st["Qi_p"]
                    Sc, Zp = st["Sc"], st["Zp"]
                    perm, invperm = st["perm"], st["invperm"]
                    H_v_p = H_v_in[perm][:, perm]

                    # Record GPTQ errors on BOTH calib (raw undamped? No, damped H_p for train and pure H_v_p for held-out!)
                    H_c_undamped_p = H_c_in[perm][:, perm]
                    agg["E_calib_gptq"] += eval_hessian_loss(Q_p, W_p, H_c_undamped_p)
                    agg["E_heldout_gptq"] += eval_hessian_loss(Q_p, W_p, H_v_p)

                    # Apply requested refinement method
                    if method == "gptq":
                        pass
                    elif method == "global_scale_qp":
                        Q_p, Sc, Zp, info = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, use_offset=True)
                        agg["refiner_stats"]["n_clipped"] = agg["refiner_stats"].get("n_clipped", 0) + info["n_clipped"]
                        agg["refiner_stats"]["max_kkt_res"] = max(agg["refiner_stats"].get("max_kkt_res", 0.0), info["max_kkt_res"])
                    elif method == "global_scale_qp2":
                        Q_p, Sc, Zp, _ = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, use_offset=True)
                        Q_p, Sc, Zp, info = global_scale_qp(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, use_offset=True)
                        agg["refiner_stats"]["n_clipped"] = agg["refiner_stats"].get("n_clipped", 0) + info["n_clipped"]
                    elif method == "cd_converged":
                        Q_p, Qi_p, Sc, Zp, info = cd_converged(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, use_offset=True)
                        agg["refiner_stats"]["total_flips"] = agg["refiner_stats"].get("total_flips", 0) + info["total_flips"]
                    elif method == "cd_fp64_refit":
                        Q_p, Qi_p, Sc, Zp, _ = cd_converged(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, use_offset=True)
                        k_proj = top_rows if ("o_proj" in name or "down_proj" in name) else max(top_rows // 2, 60)
                        Q_p, Sc, Zp, info = fp64_group_refit(W_p, Q_p, Qi_p, Sc, Zp, H_p, group_size, top_rows=k_proj, sub_block_size=sub_block_size, use_offset=True)
                        agg["refiner_stats"]["n_improved_cont_only"] = agg["refiner_stats"].get("n_improved_cont_only", 0) + info["n_improved_cont_only"]
                        agg["refiner_stats"]["gain_cont_total"] = agg["refiner_stats"].get("gain_cont_total", 0.0) + info["gain_total"]
                    elif method == "jarq_official":
                        Q_p, Qi_p, Sc, Zp, info = jarq_official(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, n_rounds=3, use_offset=False)
                        agg["refiner_stats"]["groups_accepted"] = agg["refiner_stats"].get("groups_accepted", 0) + info["groups_accepted"]
                        agg["refiner_stats"]["codes_changed"] = agg["refiner_stats"].get("codes_changed", 0) + info["codes_changed"]
                    elif method == "jointq_scale":
                        Q_p, Qi_p, Sc, Zp, info = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, affine=False, n_rounds=2)
                        agg["refiner_stats"]["total_flips"] = agg["refiner_stats"].get("total_flips", 0) + info["total_flips"]
                    elif method == "jointq_affine":
                        Q_p, Qi_p, Sc, Zp, info = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, affine=True, n_rounds=2)
                        agg["refiner_stats"]["total_flips"] = agg["refiner_stats"].get("total_flips", 0) + info["total_flips"]
                    elif method == "two_opt_analytic":
                        Q_p, Qi_p, Sc, Zp, _ = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, affine=True, n_rounds=2)
                        k_proj = top_rows if ("o_proj" in name or "down_proj" in name) else max(top_rows // 2, 60)
                        Q_p, Qi_p, Sc, Zp, info = two_opt_analytic_refine(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size,
                            top_rows=k_proj, sub_block_size=sub_block_size, use_offset=True,
                        )
                        agg["refiner_stats"]["n_improved_code"] = agg["refiner_stats"].get("n_improved_code", 0) + info["n_improved_code"]
                        agg["refiner_stats"]["n_codes_changed"] = agg["refiner_stats"].get("n_codes_changed", 0) + info["n_codes_changed"]
                    elif method in ("cd_joint_miqp", "jointq_miqp"):
                        if method == "cd_joint_miqp":
                            Q_p, Qi_p, Sc, Zp, _ = cd_converged(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, use_offset=True)
                        else:
                            Q_p, Qi_p, Sc, Zp, _ = jointq_refine(W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size, affine=True, n_rounds=2)

                        k_proj = top_rows if ("o_proj" in name or "down_proj" in name) else max(top_rows // 2, 60)
                        H_folds_p = None
                        if use_folds > 0 and name in H_f_dict:
                            perm_cpu = perm.cpu()
                            H_folds_p = []
                            for hf in H_f_dict[name]:
                                hf_d = hf.to(dev, dtype=torch.float64)
                                if hadamard_block > 0:
                                    hf_d = apply_block_hadamard_hessian(hf_d, hadamard_block)
                                H_folds_p.append(hf_d[perm][:, perm])
                        Q_p, Qi_p, Sc, Zp, telem = whole_group_joint_miqp(
                            W_p, Q_p, Qi_p, Sc, Zp, H_p, bits=bits, group_size=group_size,
                            use_offset=True, top_rows=k_proj, sub_block_size=sub_block_size,
                            tlim=tlim, executor=executor, n_workers=n_workers,
                            require_code_change=True,
                            H_val_p=H_v_p if use_folds > 0 else None,
                            H_folds_p=H_folds_p,
                        )
                        mt = agg["miqp_telemetry"]
                        for key in ("n_subproblems", "n_optimal", "n_timeout", "n_no_incumbent",
                                    "n_improved_code", "n_improved_cont_only", "n_codes_changed",
                                    "gain_code_local", "gain_cont_only_local", "solver_time_s", "n_exceptions"):
                            mt[key] += telem[key]
                        mt["all_median_gaps"].append(telem["median_gap"])
                        mt["all_p90_gaps"].append(telem["p90_gap"])
                        if telem["move_diagnostics"]:
                            all_move_diags.extend(telem["move_diagnostics"])
                        del H_folds_p
                    else:
                        raise ValueError(f"Unknown method: {method}")

                    # Measure exact FP64 post-refinement errors
                    agg["E_calib_final_fp64"] += eval_hessian_loss(Q_p, W_p, H_c_undamped_p)
                    agg["E_heldout_final_fp64"] += eval_hessian_loss(Q_p, W_p, H_v_p)

                    # Un-permute (and un-rotate if Hadamard was applied; exact equivalence Q_H Q_H^T = I)
                    Q_unp = Q_p[:, invperm]
                    if hadamard_block > 0:
                        Q_final = apply_block_hadamard_right(Q_unp, hadamard_block)
                    else:
                        Q_final = Q_unp

                    Q_bf16 = Q_final.to(mod.weight.dtype)
                    # Measure post-BF16-cast error in original space
                    agg["E_calib_final_bf16"] += eval_hessian_loss(Q_bf16.to(torch.float64), W0, H_c)
                    agg["E_heldout_final_bf16"] += eval_hessian_loss(Q_bf16.to(torch.float64), W0, H_v)

                    mod.weight.data.copy_(Q_bf16)
                    agg["n_projections"] += 1

                    del W0, W_in, H_c_in, H_v_in, st, W_p, H_p, Q_p, Qi_p, Sc, Zp, H_v_p, Q_unp, Q_final

                del H_c_dict, H_v_dict, H_f_dict
                torch.cuda.empty_cache()

            # Propagate quantized layer outputs to next layer
            for s in range(0, n_c, batch_size):
                e = min(s + batch_size, n_c)
                h_calib[s:e] = run_decoder_layer(layer, h_calib[s:e].to(dev), pos_ids, cos_sin).cpu()
            for s in range(0, n_v, batch_size):
                e = min(s + batch_size, n_v)
                h_val[s:e] = run_decoder_layer(layer, h_val[s:e].to(dev), pos_ids, cos_sin).cpu()

            layer.to("cpu")
            torch.cuda.empty_cache()
            if verbose and ((l_idx + 1) % 9 == 0 or l_idx == len(model.model.layers) - 1):
                print(
                    f"  [{method}] layer {l_idx+1:2d}/{len(model.model.layers)} "
                    f"({time.perf_counter()-t_l0:.1f}s) | "
                    f"E_cal: {agg['E_calib_gptq']:.1f}->{agg['E_calib_final_bf16']:.1f} | "
                    f"E_val: {agg['E_heldout_gptq']:.1f}->{agg['E_heldout_final_bf16']:.1f}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    # Summarize finite MIQP telemetry
    mt = agg["miqp_telemetry"]
    if mt["n_subproblems"] > 0:
        mt["opt_rate"] = float(mt["n_optimal"] / mt["n_subproblems"])
        mt["median_gap_avg"] = float(np.mean(mt["all_median_gaps"])) if mt["all_median_gaps"] else 0.0
        mt["p90_gap_max"] = float(np.max(mt["all_p90_gaps"])) if mt["all_p90_gaps"] else 0.0
    del mt["all_median_gaps"], mt["all_p90_gaps"]

    # Summarize per-move directional t-stat vs true held-out validation gain!
    if all_move_diags:
        arr = np.array(all_move_diags, dtype=np.float64)  # cols: mean_fd, se_fd, t_stat, d_val, n_ch
        t_stats = arr[:, 2]
        d_vals = arr[:, 3]
        helpful = d_vals > 0.0
        summary = {
            "n_moves_logged": int(len(arr)),
            "frac_moves_helpful_on_heldout": float(np.mean(helpful)),
            "corr_tstat_vs_dval": float(np.corrcoef(np.clip(t_stats, -20, 20), d_vals)[0, 1]) if len(arr) > 2 else 0.0,
            "by_tstat_bucket": {},
        }
        for label, lo, hi in [("<0.5", -1e9, 0.5), ("0.5-1.0", 0.5, 1.0), ("1.0-2.0", 1.0, 2.0), ("2.0-3.0", 2.0, 3.0), (">=3.0", 3.0, 1e9)]:
            msk = (t_stats >= lo) & (t_stats < hi)
            if msk.any():
                summary["by_tstat_bucket"][label] = {
                    "count": int(msk.sum()),
                    "frac_helpful": float(np.mean(d_vals[msk] > 0.0)),
                    "mean_d_calib": float(np.mean(arr[msk, 0])),
                    "mean_d_heldout": float(np.mean(d_vals[msk])),
                }
        agg["move_diagnostics_summary"] = summary

    agg["quant_time_s"] = float(time.perf_counter() - t_start)
    del h_calib, h_val, cos_sin
    gc.collect()
    torch.cuda.empty_cache()
    return agg
