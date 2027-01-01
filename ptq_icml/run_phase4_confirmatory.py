#!/usr/bin/env python3
"""
FROZEN PHASE 4 CONFIRMATORY RUNNER — ICML 2027
Study: Restoring Signal Gain in 2-Bit LLMs with Frozen Quantization Codes

HARD G13 INTEGRITY & BLINDING GUARD:
  This script REFUSES TO EXECUTE OR TOUCH RESERVED MODELS (Llama-3.1-8B, Qwen2.5-14B) unless:
    1. `ptq_icml/CONFIRMATORY_PROTOCOL.md` has `Status: REGISTERED` and
       `Reserved-model access: ENABLED AFTER INTEGRITY VERIFICATION`.
    2. `ptq_icml/REGISTRATION_MANIFEST.json` exists and EVERY recorded SHA-256 hash matches
       the on-disk protocol, confirmatory engine, C4 manifest, and runner scripts.
    3. The git working tree is strictly clean (`git status --porcelain` is empty).

Fixed execution order (Astra Section 12 — Stage C):
  1. Llama-3.1-8B seed 101   2. Qwen2.5-14B seed 101
  3. Llama-3.1-8B seed 202   4. Qwen2.5-14B seed 202
  5. Llama-3.1-8B seed 303   6. Qwen2.5-14B seed 303
  7. Llama-3.1-8B seed 404   8. Qwen2.5-14B seed 404
  9. Llama-3.1-8B seed 505  10. Qwen2.5-14B seed 505

Primary outcomes remain concealed in raw per-window loss files until ALL 10 runs complete
(or a terminal technical failure is recorded), at which point the frozen statistical analyzer
computes the 60 seed-level differences, 12 aggregated contrasts, paired circular MBB (B=49,999,
block=8, PCG64, seed=271828), and single Holm-Bonferroni correction (FWER=0.05).
"""

import argparse
import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from ptq_icml.confirmatory_engine import (
    collect_gptq_hessian_only,
    compute_artifact_hashes,
    compute_kl_from_final_hidden,
    eval_model_layerwise,
    holm_bonferroni,
    materialize_tokens_from_manifest,
    paired_circular_mbb,
    reconstruct_weight_canonical_chunked,
    strong_gptq_lowmem,
    update_streaming_tiled,
)
from ptq_icml.data import get_sequential_sublayer_groups, load_wt2_splits
from ptq_icml.metrics import get_repro_metadata
from ptq_icml.streaming_moments import StreamingPairMoments, atomic_write_json, compute_gain_family

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

REPO_ROOT = Path("/home/kaiky/ann-ip")
PROTOCOL_PATH = REPO_ROOT / "ptq_icml" / "CONFIRMATORY_PROTOCOL.md"
MANIFEST_PATH = REPO_ROOT / "ptq_icml" / "REGISTRATION_MANIFEST.json"
C4_MANIFEST_PATH = REPO_ROOT / "ptq_icml" / "c4_confirmatory_manifest.json"
PHASE4_DIR = REPO_ROOT / "ptq_icml" / "results" / "phase4_confirmatory"

REGISTERED_SEEDS = [101, 202, 303, 404, 505]
CONTROLS = ["Base", "Global_1.05", "ER_cent"]
VARIANTS = ["Base", "Global_1.05", "ER_cent", "C_SUR"]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_g13_registration_guard(allow_dry_check: bool = False) -> Dict:
    """Hard access guard enforcing G13 pre-registration integrity before ANY reserved model access."""
    if not PROTOCOL_PATH.exists():
        raise RuntimeError(f"G13 BLOCKED: missing {PROTOCOL_PATH}")
    proto_txt = PROTOCOL_PATH.read_text(encoding="utf-8")
    is_registered = (
        "Status: REGISTERED" in proto_txt
        and "Reserved-model access: ENABLED AFTER INTEGRITY VERIFICATION" in proto_txt
    )
    if not MANIFEST_PATH.exists():
        raise RuntimeError(f"G13 BLOCKED: missing {MANIFEST_PATH}")
    reg_man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    mismatches = []
    for rel_path, expected_hash in reg_man.get("artifact_sha256", {}).items():
        fp = REPO_ROOT / rel_path
        if not fp.exists():
            mismatches.append(f"{rel_path}: MISSING")
            continue
        actual = _sha256_file(fp)
        if actual != expected_hash:
            mismatches.append(f"{rel_path}: expected {expected_hash[:12]} != actual {actual[:12]}")

    dirty = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip()

    status = {
        "protocol_registered_header": is_registered,
        "hash_mismatches": mismatches,
        "git_dirty": bool(dirty),
        "registration_id": reg_man.get("registration_id"),
    }
    if allow_dry_check:
        return status

    if not is_registered:
        raise RuntimeError("G13 BLOCKED: CONFIRMATORY_PROTOCOL.md is still DRAFT (not REGISTERED).")
    if mismatches:
        raise RuntimeError(f"G13 BLOCKED: artifact integrity mismatch: {mismatches}")
    if dirty:
        raise RuntimeError("G13 BLOCKED: git working tree is dirty! Commit clean state before Phase 4.")
    return reg_man


def _build_mask_context(model, h_probe, dev):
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
def _run_layer_exact(layer, hb, cache_pos, pos_ids, cos_sin, cm):
    bsz = hb.shape[0]
    attn_type = getattr(layer, "attention_type", "full_attention")
    mask_full = cm.get(attn_type, cm["full_attention"])
    mask_b = mask_full[:bsz] if (torch.is_tensor(mask_full) and mask_full.shape[0] != bsz) else mask_full
    pos_b = pos_ids.expand(bsz, -1)
    cos_b = (cos_sin[0].expand(bsz, -1, -1), cos_sin[1].expand(bsz, -1, -1))
    out = layer(hb, attention_mask=mask_b, position_ids=pos_b, cache_position=cache_pos, position_embeddings=cos_b)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def _get_or_compute_teacher_ref(
    model_key: str,
    repo_id: str,
    revision: str,
    wt2_test: torch.Tensor,
    c4_test: torch.Tensor,
    c4_val16: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Computes BF16 teacher argmax & final val hidden states ONCE per model (identical across all 5 seeds)."""
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PHASE4_DIR / f"_teacher_ref__{model_key}.pt"
    if cache_path.exists():
        print(f"  [TEACHER-CACHE] Loaded cached BF16 teacher reference for {model_key}.", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    t0 = time.perf_counter()
    print(f"  [TEACHER-REF] Computing BF16 teacher reference for {model_key} ({repo_id}@{revision[:10]})...", flush=True)
    model_fp = AutoModelForCausalLM.from_pretrained(repo_id, revision=revision, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model_fp.eval()
    t_wt2 = eval_model_layerwise(model_fp, wt2_test, device="cuda", batch_size=1, return_argmax=True)
    t_c4 = eval_model_layerwise(model_fp, c4_test, device="cuda", batch_size=1, return_argmax=True)
    t_val = eval_model_layerwise(model_fp, c4_val16, device="cuda", batch_size=1, return_final_hidden=True)
    ref = {
        "wt2_argmax": t_wt2["argmax_ids"],
        "c4_argmax": t_c4["argmax_ids"],
        "h_val_fp": t_val["final_h_norm"],
        "teacher_wt2_nll": torch.tensor(t_wt2["nll"], dtype=torch.float64),
        "teacher_c4_nll": torch.tensor(t_c4["nll"], dtype=torch.float64),
    }
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(ref, tmp)
    tmp.replace(cache_path)
    del model_fp, t_wt2, t_c4, t_val
    gc.collect(); torch.cuda.empty_cache()
    print(f"  [TEACHER-REF] Saved {cache_path.name} in {(time.perf_counter()-t0)/60:.1f} min.", flush=True)
    return ref


@torch.no_grad()
def run_single_confirmatory_cell(model_key: str, model_spec: Dict, seed: int, c4_manifest: Dict) -> Path:
    """
    Executes ONE registered (model, seed) cell under strict blinding:
      - Zero primary NLL/PPL printed to stdout during execution!
      - Saves raw per-window loss_sums, valid_tokens, integrity hashes, and streaming telemetry atomically.
    """
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PHASE4_DIR / f"{model_key}__seed_{seed}.json"
    if out_file.exists():
        print(f"[RESUME-SKIP] {out_file.name} already finalized.", flush=True)
        return out_file

    t0 = time.perf_counter()
    dev = torch.device("cuda")
    repo_id = model_spec["repo_id"]
    revision = model_spec["revision"]
    print(f"\n[BLIND START] {model_key} | seed={seed} | {repo_id}@{revision[:10]}", flush=True)

    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, use_fast=True)
    c4_tok = materialize_tokens_from_manifest(
        tok, c4_manifest, seed=seed, n_calib=128, calib_seqlen=512, n_val=64, n_test_windows=256, eval_seqlen=1024
    )
    wt2 = load_wt2_splits(tok, n_calib=16, n_val=8, calib_seqlen=512, eval_seqlen=1024, seed=42)

    # 1. BF16 teacher reference (cached once per model, ZERO model.to(dev)!)
    teacher_ref = _get_or_compute_teacher_ref(
        model_key, repo_id, revision, wt2["test"], c4_tok["test"], c4_tok["val"][:16]
    )

    # 2. Layer-by-layer Strong GPTQ (Had128, 2-bit, g=128) + isolated O(d_out) FP64 tiled streaming
    model = AutoModelForCausalLM.from_pretrained(repo_id, revision=revision, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    d_model = model.config.hidden_size
    c4_cal = c4_tok["calib"]
    n_c, seqlen = c4_cal.shape

    model.model.embed_tokens.to(dev)
    h_quant = torch.empty((n_c, seqlen, d_model), dtype=torch.bfloat16, device="cpu")
    for s in range(0, n_c, 1):
        h_quant[s : s + 1] = model.model.embed_tokens(c4_cal[s : s + 1].to(dev)).cpu()
    model.model.embed_tokens.to("cpu")
    h_fp = h_quant.clone()

    cache_pos, pos_ids, cos_sin, cm = _build_mask_context(model, h_quant[:1].to(dev), dev)

    states: List[Dict] = []
    base_bf16_hasher = hashlib.sha256()
    bitwise_exact = True
    total_persistent_bytes = 0
    total_stream_time_s = 0.0
    max_stream_extra_bytes = 0
    max_gptq_peak_bytes = 0
    n_layers = len(model.model.layers)

    for l_idx, layer in enumerate(model.model.layers):
        t_l = time.perf_counter()
        layer.to(dev)
        all_mods = [(n, m) for grp in get_sequential_sublayer_groups(layer) for n, m in grp]
        orig_w_cpu = {n: m.weight.data.detach().cpu().clone() for n, m in all_mods}
        orig_b_cpu = {n: (m.bias.data.detach().cpu().clone() if m.bias is not None else None) for n, m in all_mods}

        h_fp_next = torch.empty_like(h_fp)
        for s in range(0, n_c, 1):
            h_fp_next[s : s + 1] = _run_layer_exact(layer, h_fp[s : s + 1].to(dev), cache_pos, pos_ids, cos_sin, cm).cpu()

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
                    bitwise_exact = False
                mod.weight.data.copy_(W_base)
                # Incremental SHA-256 hashing avoids holding a 26 GB second copy of 14B weights in CPU RAM!
                base_bf16_hasher.update(W_base.view(torch.uint16).cpu().numpy().tobytes())
                layer_states[name] = st
                del W_base, W_id
            del H_map
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        max_gptq_peak_bytes = max(max_gptq_peak_bytes, int(torch.cuda.max_memory_allocated(dev)))

        h_q_next = torch.empty_like(h_quant)
        for s in range(0, n_c, 1):
            h_q_next[s : s + 1] = _run_layer_exact(layer, h_quant[s : s + 1].to(dev), cache_pos, pos_ids, cos_sin, cm).cpu()
        h_quant = h_q_next

        q_w_cpu = {n: m.weight.data.detach().cpu().clone() for n, m in all_mods}
        for n, m in all_mods:
            m.weight.data.copy_(orig_w_cpu[n].to(dev))
        torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = int(torch.cuda.memory_allocated(dev))
        t_st0 = time.perf_counter()

        accs = {n: StreamingPairMoments(m.out_features, device=dev) for n, m in all_mods}
        total_persistent_bytes += sum(a.persistent_state_bytes for a in accs.values())
        q_w_dev = {n: q_w_cpu[n].to(dev) for n, _ in all_mods}
        hooks = []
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
        max_stream_extra_bytes = max(max_stream_extra_bytes, int(torch.cuda.max_memory_allocated(dev)) - base_alloc)

        for n, m in all_mods:
            m.weight.data.copy_(q_w_cpu[n].to(dev))
            states.append(layer_states[n])
        h_fp = h_fp_next
        layer.to("cpu")
        del orig_w_cpu, orig_b_cpu, q_w_cpu, layer_states
        torch.cuda.empty_cache()
        if (l_idx + 1) % 8 == 0 or l_idx == n_layers - 1:
            print(f"  [BLIND QUANT] {model_key} s={seed} L{l_idx+1:2d}/{n_layers} ({time.perf_counter()-t_l:.1f}s) | "
                  f"gptq_peak={max_gptq_peak_bytes/(1024**3):.2f} GiB | stream_extra={max_stream_extra_bytes/(1024**2):.1f} MiB", flush=True)

    hashes = compute_artifact_hashes(states, None)
    hashes["base_bf16_sha256"] = base_bf16_hasher.hexdigest()
    del h_quant, h_fp, cos_sin, cm
    gc.collect(); torch.cuda.empty_cache()
    if not bitwise_exact:
        raise RuntimeError(f"TECHNICAL FAILURE: Bitwise identity failed on {model_key} seed {seed}!")

    # 3. Evaluate all 4 registered interventions blindly (NO outcome numbers printed!)
    gammas_map = {
        "Base": [torch.ones_like(st["mom_c4"]["A"]) for st in states],
        "Global_1.05": [torch.full_like(st["mom_c4"]["A"], 1.05) for st in states],
        "ER_cent": [compute_gain_family(st["mom_c4"]["A"], st["mom_c4"]["B"], st["mom_c4"]["C"], p=0.0)[0] for st in states],
        "C_SUR": [compute_gain_family(st["mom_c4"]["A"], st["mom_c4"]["B"], st["mom_c4"]["C"], p=1.0)[0] for st in states],
    }

    eval_blind = {}
    for vname in VARIANTS:
        t_v0 = time.perf_counter()
        hc = hashlib.sha256()
        for st, g in zip(states, gammas_map[vname]):
            layer = model.model.layers[st["layer"]]
            mod = layer
            for attr in st["name"].split("."):
                mod = getattr(mod, attr)
            hc.update(st["Qi_u8"].tobytes())
            W_rec = reconstruct_weight_canonical_chunked(st, g, dev, out_dtype=mod.weight.dtype, row_chunk=256)
            mod.weight.data.copy_(W_rec.cpu())
            del W_rec
            if st["orig_bias"] is not None:
                mod.bias.data.copy_(st["orig_bias"].to(dtype=mod.weight.dtype))
        torch.cuda.empty_cache()
        if hc.hexdigest() != hashes["codes_sha256"]:
            raise RuntimeError(f"TECHNICAL FAILURE: Code hash mismatch on {model_key} seed {seed} {vname}!")

        ew = eval_model_layerwise(model, wt2["test"], device="cuda", batch_size=1, teacher_argmax=teacher_ref["wt2_argmax"])
        ec = eval_model_layerwise(model, c4_tok["test"], device="cuda", batch_size=1, teacher_argmax=teacher_ref["c4_argmax"])
        ev_v = eval_model_layerwise(model, c4_tok["val"][:16], device="cuda", batch_size=1, return_final_hidden=True)
        # lm_head is strictly unquantized (identical between teacher and student!)
        kl = compute_kl_from_final_hidden(model.lm_head, model.lm_head, teacher_ref["h_val_fp"], ev_v["final_h_norm"], device="cuda")

        if not (np.isfinite(ew["loss_sums"]).all() and np.isfinite(ec["loss_sums"]).all() and math.isfinite(kl)):
            raise RuntimeError(f"TECHNICAL FAILURE: Non-finite evaluation on {model_key} seed {seed} {vname}!")

        eval_blind[vname] = {
            "wt2_loss_sums": ew["loss_sums"].tolist(),
            "wt2_valid_tokens": ew["valid_tokens"].tolist(),
            "wt2_top1": ew["top1_acc"],
            "wt2_agree": ew["teacher_agree"],
            "c4_loss_sums": ec["loss_sums"].tolist(),
            "c4_valid_tokens": ec["valid_tokens"].tolist(),
            "c4_top1": ec["top1_acc"],
            "c4_agree": ec["teacher_agree"],
            "kl_teacher": kl,
        }
        print(f"  [BLIND EVAL] {model_key} s={seed} variant={vname} finished ({time.perf_counter()-t_v0:.1f}s, finite=OK).", flush=True)

    payload = {
        "model_key": model_key,
        "repo_id": repo_id,
        "revision": revision,
        "seed": seed,
        "meta": get_repro_metadata(),
        "calib_tokens_sha256": c4_tok["calib_tokens_sha256"],
        "test_tokens_sha256": c4_tok["test_tokens_sha256"],
        "hashes": hashes,
        "bitwise_identity_exact": bitwise_exact,
        "telemetry": {
            "persistent_state_bytes": total_persistent_bytes,
            "isolated_stream_extra_peak_mb": float(max_stream_extra_bytes / (1024.0 ** 2)),
            "gptq_peak_allocated_gb": float(max_gptq_peak_bytes / (1024.0 ** 3)),
            "streaming_wall_time_s": float(total_stream_time_s),
            "cell_wall_time_s": float(time.perf_counter() - t0),
        },
        "evaluations": eval_blind,
    }
    atomic_write_json(out_file, payload)
    print(f"[BLIND COMPLETE] {model_key} seed={seed} saved ({payload['telemetry']['cell_wall_time_s']/60:.1f} min, "
          f"codes={hashes['codes_sha256'][:12]}).", flush=True)
    del model, states, teacher_ref
    gc.collect(); torch.cuda.empty_cache()
    return out_file


def unblind_and_analyze_phase4(model_keys: List[str]) -> Dict:
    """
    Frozen Phase 4 Statistical Analyzer (Astra Sections 5 & 6):
      - Loads all 10 blinded cell JSONs (2 models x 5 seeds)
      - Computes the 60 seed-level differences and 12 aggregated contrasts Dbar[m,d,c]
      - Runs paired_circular_mbb (B=49,999, block=8, PCG64, seed=271828)
      - Applies single Holm-Bonferroni correction across the 12 contrasts (FWER=0.05)
      - Classifies outcome as FULL_CONFIRMATION / PARTIAL_CONFIRMATION / UNSUPPORTED!
    """
    contrasts = []
    raw_pvals = []
    descriptive = {}
    for mkey in model_keys:
        cells = []
        for s in REGISTERED_SEEDS:
            fp = PHASE4_DIR / f"{mkey}__seed_{s}.json"
            if not fp.exists():
                raise RuntimeError(f"Cannot unblind: missing {fp}")
            cells.append(json.loads(fp.read_text()))

        # Aggregate descriptive secondary metrics across the 5 seeds
        desc_m = {}
        for v in VARIANTS:
            wt2_nlls, c4_nlls, kls, wt2_t1, c4_t1, wt2_ag, c4_ag = [], [], [], [], [], [], []
            for c in cells:
                ev = c["evaluations"][v]
                wn = float(np.sum(ev["wt2_loss_sums"]) / np.sum(ev["wt2_valid_tokens"]))
                cn = float(np.sum(ev["c4_loss_sums"]) / np.sum(ev["c4_valid_tokens"]))
                wt2_nlls.append(wn); c4_nlls.append(cn); kls.append(ev["kl_teacher"])
                wt2_t1.append(ev["wt2_top1"]); c4_t1.append(ev["c4_top1"])
                wt2_ag.append(ev["wt2_agree"]); c4_ag.append(ev["c4_agree"])
            desc_m[v] = {
                "wt2_nll_mean": float(np.mean(wt2_nlls)),
                "wt2_ppl_from_mean_nll": float(math.exp(np.mean(wt2_nlls))),
                "wt2_nll_seeds": wt2_nlls,
                "c4_nll_mean": float(np.mean(c4_nlls)),
                "c4_ppl_from_mean_nll": float(math.exp(np.mean(c4_nlls))),
                "c4_nll_seeds": c4_nlls,
                "kl_mean": float(np.mean(kls)),
                "wt2_top1_mean": float(np.mean(wt2_t1)),
                "c4_top1_mean": float(np.mean(c4_t1)),
                "wt2_agree_mean": float(np.mean(wt2_ag)),
                "c4_agree_mean": float(np.mean(c4_ag)),
            }
        descriptive[mkey] = desc_m

        for corp in ("wt2", "c4"):
            n_tok = np.asarray(cells[0]["evaluations"]["Base"][f"{corp}_valid_tokens"], dtype=np.float64)
            s_sur = np.stack([np.asarray(c["evaluations"]["C_SUR"][f"{corp}_loss_sums"], dtype=np.float64) for c in cells], axis=0)
            for ctl in CONTROLS:
                s_ctl = np.stack([np.asarray(c["evaluations"][ctl][f"{corp}_loss_sums"], dtype=np.float64) for c in cells], axis=0)
                res = paired_circular_mbb(s_sur, s_ctl, n_tok, block=8, B=49_999, seed=271828)
                contrasts.append({"model": mkey, "corpus": corp, "control": ctl, **res})
                raw_pvals.append(res["p_raw"])

    p_holm = holm_bonferroni(np.asarray(raw_pvals, dtype=np.float64), expected_len=12)
    n_supported = 0
    n_consistent = 0
    for c, ph in zip(contrasts, p_holm):
        c["p_holm"] = float(ph)
        c["statistically_supported"] = bool(c["D"] < 0.0 and ph <= 0.05)
        c["directionally_consistent"] = bool(c["negative_seeds"] == 5)
        if c["statistically_supported"]:
            n_supported += 1
        if c["statistically_supported"] and c["directionally_consistent"]:
            n_consistent += 1

    if n_consistent == 12:
        verdict = "FULL_CONFIRMATION"
    elif n_supported >= 1:
        verdict = "PARTIAL_CONFIRMATION"
    else:
        verdict = "UNSUPPORTED"

    summary = {
        "verdict": verdict,
        "n_supported": n_supported,
        "n_supported_and_consistent": n_consistent,
        "total_contrasts": 12,
        "contrasts": contrasts,
        "descriptive_secondary": descriptive,
    }
    atomic_write_json(PHASE4_DIR / "phase4_unblinded_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Frozen Phase 4 Confirmatory Runner (G13-Guarded)")
    parser.add_argument("--check-guard", action="store_true", help="Inspect G13 registration guard status without accessing models.")
    args = parser.parse_args()

    if args.check_guard:
        st = verify_g13_registration_guard(allow_dry_check=True)
        print(json.dumps(st, indent=2))
        sys.exit(0)

    reg_man = verify_g13_registration_guard(allow_dry_check=False)
    c4_manifest = json.loads(C4_MANIFEST_PATH.read_text(encoding="utf-8"))
    models_cfg = reg_man["reserved_models"]
    model_order = ["Llama-3.1-8B", "Qwen2.5-14B"]

    # Fixed interleaved execution order: seed 101 (8B, 14B) -> ... -> seed 505 (8B, 14B)
    for seed in REGISTERED_SEEDS:
        for mkey in model_order:
            run_single_confirmatory_cell(mkey, models_cfg[mkey], seed, c4_manifest)

    summary = unblind_and_analyze_phase4(model_order)
    print(f"\n[PHASE 4 UNBLINDED] Verdict: {summary['verdict']} ({summary['n_supported_and_consistent']}/12 supported & consistent)")


if __name__ == "__main__":
    main()
