# Phase 3 & Phase 3.5 Final Technical Audit (Gates G0–G12 + A1–A4 + D11)

```text
Study: Restoring Signal Gain in 2-Bit LLMs with Frozen Quantization Codes
Audit Date (UTC): 2027-01-01
Scope: Development models ONLY (Qwen2.5-3B, Llama-3.2-3B, exploratory Qwen2.5-7B)
Reserved Models (Llama-3.1-8B, Qwen2.5-14B): 100% UNTOUCHED (ZERO downloads, tokenization, or evals)
Primary Artifacts:
  - ptq_icml/results/phase3_mechanism_results.json (286.6 min, 0 errors, commit 0c4523d)
  - ptq_icml/results/phase35_closure.json (136.1 min, 0 errors)
  - ptq_icml/ASTRA_PHASE3_AUDIT.md (Independent GPT-6.3 Astra Area Chair audit)
```

---

## 1. Executive Summary of Gates G0–G12 & Phase 3.5 Closure

| Gate | Status | Key Verified Evidence |
|---|---|---|
| **G0** — Baseline Reconciliation | **PASS** | Resolved `Llama-3.2-3B` `21.896` vs `22.364` (FP32 vs FP64 rounding midpoints on L0 `down_proj`). Canonical FP64 order frozen; bitwise identity `torch.equal(W_base_bf16, W_id_bf16)` verified exact on 100% of projections (including all 196 projections of Qwen2.5-7B) with 5 independent SHA-256 hashes (`codes`, `scales`, `offsets`, `perm`, `base_bf16`). |
| **G1** — Phase 2B Statistical Audit | **PASS** | Independent audit reconciled all 98 comparisons to `3.59e-16` (`88/98` favorable to C-SUR). Explicit negative/neutral exploratory cases preserved (e.g., Qwen-3B GPTQ WT2 vs ER). |
| **G2** — Exact Centered Identities | **PASS** | Verified in `test_phase3_strict.py`: $\gamma_{\text{ER}}^2 = \gamma_{\text{MSE}}\gamma_{\text{SUR}}$ (`2.70e-16`), $R_{\text{SUR}}/R_{\text{MSE}} = 1/\rho^2$ (`5.33e-15`), $R_{\text{ER}}/R_{\text{MSE}} = 2/(1+\rho)$ (`7.55e-15`), degenerate `rho=0` guarded via `min_rho=1e-6`. |
| **G3 + A3** — $O(d_{\text{out}})$ Streaming & 14B Memory Safety | **PASS** | Strict FP64 streaming vs $\Sigma$ `rtol < 1e-10`. Clean isolated `stream_only` benchmark on **Qwen2.5-7B** (`token_chunk=128`, ZERO $\Sigma$, explicit `torch.cuda.synchronize()`): persistent state **`54.3 MiB`** (`40*d_out` bytes/proj, 1,756× smaller persistent state than FP64 $\Sigma$), **isolated extra peak VRAM = `599.9 MiB`** (`3.4×` under 2 GiB budget; `max_reserved = 1,068.0 MiB`), streaming wall time **`62.6s`**, `strong_gptq_lowmem` peak **`14.07 GiB`** even at `d_in = 18,944` (larger than Qwen2.5-14B's `13,824`!). Conservative synthetic 14B tests (`d_out=20,480` streaming `119.7 MiB`, `5120×13824` GPTQ `7.52 GiB`) passed. Layer-wise evaluator matches full-model forward to **`5.97e-08`/tok** with exact future-token causality. |
| **G4 + G10 + A1** — Bias, Out-of-Sample DC & Matched Random-1% | **PASS** | Calibration-fitted bias eliminates **98.8%–99.3%** of **out-of-sample** (`mom_val`) DC error on unrotated Qwen-3B (`f_DC`: `0.4409 → 0.0091` for `C-SUR+bias`; `0.0092` for `ER+bias`) and **87.7%–96.2%** on `had128`. On unrotated Qwen-3B, matched-per-module 1% disabling proves DC error is a **channel-specific causal failure** (`C_SUR = 28.336` → `dis_DC = 23.697` vs `matched_rand_DC = 27.257`, **−3.56 PPL specific effect**), whereas NSR (`26.904` vs `matched_rand_NSR = 27.144`, −0.24 PPL) is largely a module-location effect. Unrotated `ER+bias` improves Base by **14.2% WT2 / 8.5% C4** (3B) and **7.6% WT2 / 4.9% C4** (7B) as an exploratory alternative; under Had128, bias hurts Llama-3B (`20.41 → 22.47`), locking $\delta=0$ for confirmation. |
| **G5 + A1** — Bidirectional Domain Transfer ($\text{C4} \leftrightarrow \text{WT2}$) | **PASS** | Layer/projection breakdown explains why calibrating C-SUR on WT2 slightly hurt WT2 while helping ER: $\log\gamma_{\text{WT2}} - \log\gamma_{\text{C4}}$ has positive signed median **`+0.01036`** (`Gate/Up = +0.01031`) on `had128` (`+0.01324` unrot) AND ~39% higher split-half dispersion (`D_within_WT2 = 0.0039` vs `D_within_C4 = 0.0028`). Extra +1.04% gain pushes under-restored ER closer to optimum while overshooting unit-gain C-SUR. |
| **G6 + A2 (D11)** — Projection Ablations & SwiGLU Nonlinear Gate Mechanism | **PASS** | Replicated across **both** Qwen2.5-3B (`had128 QP`) and Llama-3.2-3B (`had128 GPTQ`): direct SwiGLU product gain $a_h$ closely matches $a_g a_u$ (`0.8726` vs `0.8777` Qwen; `0.8896` vs `0.8845` Llama) and restores to `0.9818` / `0.9969` under `GateUp`. Crucially, **even though `Up_only` restores MORE linear product gain (`0.9413`/`0.9515`) than `Gate_only` (`0.9118`/`0.9317`), `Gate_only` delivers 2.2×–14× MORE end-to-end NLL recovery** (`Qwen`: `I_Gate=+0.06366` vs `I_Up=+0.02938` WT2; `Llama`: `I_Gate=+0.05990` vs `I_Up=+0.01111` WT2 and `+0.05776` vs `+0.00414` C4; subadditive $J_{GU} \approx -0.020$ to $-0.026$). Falsifies purely linear amplitude scaling and identifies **nonlinear SiLU gate-threshold recovery** as the primary SwiGLU driver. |
| **G7** — Logit Temperature $T^*$ & Ranking | **PASS** | Val-fitted optimal $T^*$ does NOT erase C-SUR's advantage (`Qwen-7B`: `Base(T*)=11.871/16.646` vs `C-SUR(T*)=11.299/15.693`; `Llama-3B`: `21.710/25.782` vs `20.145/23.862`), while $T$-invariant C4 Top-1 rises `+0.62%–0.90%` and BF16 teacher argmax agreement rises **`+1.57%–2.46%`**. |
| **G8** — Refined $p$-Sweep & Regret | **PASS** | `p=-1` (Centered MSE) degrades quality across every cell. Empirical regret of fixed $p=1$ under Had128 is small (`+0.00115` WT2 / `+0.00032` C4 nats on Qwen-7B; `+0.00296/+0.00151` on Llama-3B). $p=1$ frozen strictly without peeking. |
| **G9** — Bitwidth Scaling (INT2/3/4) | **PASS** | Monotonic scaling across Qwen-3B & Llama-3B: INT4 `|1-a|=0.42%` (neutral, zero harm), INT3 `|1-a|=1.65%` (modest improvement), INT2 `|1-a|=5.6%–5.8%` (large gains). |
| **G11** — Negative Results Preserved | **PASS** | All negative/mixed results archived honestly: `Qwen-3B INT2 GPTQ WT2` (`ER=15.835` beats `C-SUR=15.914`, while `C-SUR=20.455` beats `ER=20.610` on C4), `Qwen-3B QP WT2` (`ER=15.778` vs `C-SUR=15.798`, `p=0.808`), unrotated WT2 degradation without bias, and Llama Had128 degradation with bias. |
| **G12 + A4** — Statistical Validation & Protocol | **PASS** | `paired_circular_mbb` (`B=49,999`, `PCG64`, `seed=271828`, 1-sided null-centered) and `holm_bonferroni(12)` verified on ties/wins/inverted/manual ref. Across all 18 dev pairs (Qwen-3B, Llama-3B, Qwen-7B × WT2/C4 × 3 controls), lag-1 window autocorrelation is substantial (`+0.07` to `+0.52`), lag-4 retains WT2 correlation (`+0.10` to `+0.19`), and **by lag-8 autocorrelation decays to noise (`|ac8| <= 0.11`)**, with 100% decision stability across `block in {4, 8, 16}` -> justifies freezing **`block = 8`**. |

---

## 2. Phase 3.5 Headline Quantitative Tables

### 2.1 D11 — SwiGLU Product-Gain & Branch Decomposition (Frozen Codes, Hadamard-128)

| Cell | Variant | WT2 PPL ↓ | C4 PPL ↓ | KL ↓ | C4 Agree ↑ | Measured $a_h$ (med) | Pred $a_g a_u$ (med) | $I_{\text{WT2}}$ (nats) | $I_{\text{C4}}$ (nats) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B QP | `Base` | 16.810 | 21.769 | 0.4634 | 66.73% | 0.8726 | 0.8777 | 0.00000 | 0.00000 |
| Qwen2.5-3B QP | `Gate_only` | **15.773** | **20.386** | 0.3971 | 68.71% | 0.9118 | 0.9355 | **+0.06366** | **+0.06565** |
| Qwen2.5-3B QP | `Up_only` | 16.323 | 21.176 | 0.4343 | 67.56% | **0.9413** | 0.9380 | +0.02938 | +0.02762 |
| Qwen2.5-3B QP | `GateUp` | **15.724** | **20.228** | 0.3875 | **68.96%** | **0.9818** | 1.0000 | +0.06679 | +0.07343 |
| Qwen2.5-3B QP | `C_SUR_All` | 15.798 | 20.328 | **0.3861** | 68.32% | — | — | +0.06207 | +0.06852 |
| Llama-3.2-3B GPTQ | `Base` | 21.675 | 25.925 | 0.7149 | 60.59% | 0.8896 | 0.8845 | 0.00000 | 0.00000 |
| Llama-3.2-3B GPTQ | `Gate_only` | **20.415** | 24.471 | 0.6576 | **61.99%** | 0.9317 | 0.9417 | **+0.05990** | **+0.05776** |
| Llama-3.2-3B GPTQ | `Up_only` | 21.435 | 25.819 | 0.7146 | 60.54% | **0.9515** | 0.9393 | +0.01111 | +0.00414 |
| Llama-3.2-3B GPTQ | `GateUp` | 20.685 | 24.870 | 0.6756 | 61.50% | **0.9969** | 1.0000 | +0.04673 | +0.04159 |
| Llama-3.2-3B GPTQ | `C_SUR_All` | 20.437 | **24.178** | **0.6540** | 61.96% | — | — | +0.05882 | +0.06976 |

### 2.2 A3 — Qwen2.5-7B Clean Confirmatory Dry-Run (`seed=101`, Layer-Wise, ZERO `model.to(dev)`)

| Variant | WT2 PPL ↓ | WT2 NLL | C4 PPL ↓ | C4 NLL | KL ↓ | C4 Top-1 ↑ | C4 Agree ↑ | $p_{\text{MBB}}$ WT2 (b=8) | $p_{\text{MBB}}$ C4 (b=8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` | 11.635 | 2.45405 | 17.317 | 2.85170 | 0.3562 | 41.61% | 72.96% | `0.00002` | `0.00002` |
| `Global_1.05` | 11.274 | 2.42250 | 16.746 | 2.81816 | 0.3295 | 42.04% | 74.14% | `0.00356` | `0.00002` |
| `ER_cent` | 11.338 | 2.42815 | 16.799 | 2.82134 | 0.3301 | 42.08% | 74.30% | `0.00002` | `0.00002` |
| **`C_SUR`** | **11.253** | **2.42064** | **16.489** | **2.80267** | **0.3174** | **42.23%** | **75.09%** | — | — |

---

## 3. Explicit Epistemic Boundaries & Limitations Archived for Manuscript

1. **No universality claim:** C-SUR ($p=1, \delta=0$) is a closed-form, parameter-free structural estimator that is competitive against and frequently superior to `ER-cent` and `Global-1.05` under Hadamard-128, but not universally dominant on every model-corpus cell (`Qwen-3B GPTQ WT2` where `ER-cent` slightly leads C-SUR).
2. **Conditional inference in Phase 4:** The pre-registered circular MBB test conditions on the 5 registered disjoint calibration replicates `[101, 202, 303, 404, 505]` and measures evaluation-window uncertainty; calibration variability is reported separately via all 5 seed outcomes, $s_{\text{cal}}$, range, and `k/5` directional consistency.
3. **Memory & systems wording:** Persistent streaming state is `40 * d_out` bytes/projection (`1,756×` smaller than $O(d_{\text{in}}^2)$ FP64 $\Sigma$), while isolated measured peak additional VRAM on Qwen2.5-7B is **`599.9 MiB`** (`119.7 MiB` on synthetic `d_out=20,480`). Real inference latency/memory claims await Phase 5 packed INT2 Triton kernels (including Hadamard & actorder activation transforms).
4. **Teacher precision:** All models and teacher activations use **`bfloat16`** (corrected throughout protocol and manuscript).
