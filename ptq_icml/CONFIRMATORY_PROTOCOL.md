# Pre-Registered Confirmatory Protocol — Phase 4 (ICML 2027)

```text
Study: Restoring Signal Gain in 2-Bit LLMs with Frozen Quantization Codes
Protocol version: 1.0-DRAFT
Status: DRAFT — NOT REGISTERED (Pending Phase 3 Audit & Freeze)
Reserved-model access (Llama-3.1-8B, Qwen2.5-14B): STRICTLY BLOCKED
```

> **Epistemic Discipline Notice:** Neither `Llama-3.1-8B` nor `Qwen2.5-14B` has been downloaded, tokenized, profiled, or evaluated during Phases 0–3. No hyperparameter, clamping threshold, bias toggle, or evaluation window may be modified after this protocol is signed and hashed.

---

## 1. Primary Confirmatory Question

Does **Centered Signal-Unbiased Restoration (C-SUR)** with theoretically fixed exponent $p = 1$ ($\gamma_j = A_j / C_j = \operatorname{Var}(y_j)/\operatorname{Cov}(y_j, z_j)$), applied channel-wise to **frozen 2-bit quantization codes** and calibrated via $O(d_{\text{out}})$ streaming paired moments, reduce evaluation negative log-likelihood (NLL) on reserved models relative to:
1. Uncorrected 2-bit baseline (`Base`, $\gamma = 1$),
2. Fixed global multiplicative rescaling (`Global`, $\gamma = 1.05$, frozen from development), and
3. Centered variance restoration (`ER-cent`, $p = 0$, $\gamma_j = \sqrt{A_j / B_j}$)?

---

## 2. Reserved Models & Frozen Quantization Settings

| Reserved Model (Base, FP16/BF16) | Rotation | Quantizer | Bits / Group | Calibration Corpus | Evaluation Corpora |
|---|---|---|---|---|---|
| `meta-llama/Llama-3.1-8B` *(or canonical unsloth/HF base mirror, exact commit SHA frozen before sign-off)* | Hadamard-128 | Strong GPTQ (`actorder=True`, `damping_rel=0.01`, MSE clip) | INT2 / `g=128` | C4 (train shard, disjoint) | WikiText-2 test (full) & C4 val (reserved) |
| `Qwen/Qwen2.5-14B` *(exact commit SHA frozen before sign-off)* | Hadamard-128 | Strong GPTQ (`actorder=True`, `damping_rel=0.01`, MSE clip) | INT2 / `g=128` | C4 (train shard, disjoint) | WikiText-2 test (full) & C4 val (reserved) |

- **Why GPTQ is the primary confirmatory quantizer:** provides an identical, widely adopted baseline across both model families. Compatibility with 2026 refiners (`GlobalScaleQP`, `JARQ`, `JointQ-Affine`) is established in development (Phase 2B / Phase 3).
- **14B Memory Policy (32 GB RTX 5090):** strict layer-wise GPU loading (`model.model.layers[l].to(dev)` one layer at a time, CPU offload otherwise) + $O(d_{\text{out}})$ `StreamingPairMoments` calibration (zero $d_{\text{in}} \times d_{\text{in}}$ covariance materialization!).

---

## 3. Frozen Interventions (Zero Post-Access Tuning)

All four variants operate on the **exact same quantized integer codes** (`codes_sha256` verified identical across variants per model and seed):

| Variant | Per-Channel Gain $\gamma_j$ | Additive Bias $\delta_j$ | Notes |
|---|---:|---:|---|
| `Base` | $1$ | $0$ | Frozen Strong GPTQ codes & scales |
| `Global-1.05` | $1.05$ | $0$ | Uniform scalar frozen from development |
| `ER-cent` ($p=0$) | $\sqrt{A_j / B_j}$ | $0$ | Centered variance restoration |
| `C-SUR` ($p=1$) | $A_j / C_j$ | $0$ | Centered unit linear signal gain |

- Applied to all 7 linear projections per decoder layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), excluding embeddings, RMSNorm, and `lm_head`.
- Native module biases (e.g., Qwen `q/k/v_proj`) are preserved strictly unscaled: `out = gamma * (x @ Q^T) + b_orig`.
- Any inclusion of `C-SUR + bias` as an auxiliary confirmatory variant must be decided **exclusively** from Phase 3 development evidence *before* signing this protocol (with corresponding Holm family expansion).

---

## 4. Numerical & Edge-Case Policy (Frozen from Phase 3 G2/G3)

For every channel $j$ of a module with finalized FP64 `StreamingPairMoments` $(A_j, B_j, C_j, \mu_{y,j}, \mu_{z,j})$:
- Valid iff $A_j > 10^{-12}\overline{A}_{\text{module}}$, $B_j > 10^{-12}\overline{B}_{\text{module}}$, and $C_j > 10^{-6}\sqrt{A_j B_j}$ (i.e., $\rho_j > 10^{-6}$, guarding against floating-point dust around $\rho = 0$).
- Degenerate channels fall back deterministically to $\gamma_j = 1.0$ and are logged in full.
- **No factor clipping** in the primary C-SUR estimator (final decision locked after Phase 3 telemetry audit).
- Non-finite outputs (`NaN`/`Inf`) or Cauchy–Schwarz violations ($|C_j| > (1+10^{-7})\sqrt{A_j B_j}$) abort the cell and are recorded as failures.

---

## 5. Multi-Seed Calibration Design & Uncertainty Separation (User Adjustment #1)

To cleanly separate **calibration-sample uncertainty** from **evaluation-text uncertainty**, every reserved model is evaluated across **5 strictly independent calibration seeds**:

```text
Registered Calibration Seeds (Phase 4): [101, 202, 303, 404, 505]
```

1. **Seed-level pairing:** Each seed $s \in \{101, 202, 303, 404, 505\}$ draws an independent calibration sample of 128 sequences (disjoint from validation/test splits; exact document IDs & SHA-256 hashes logged). Within each seed $s$, all 4 variants (`Base`, `Global-1.05`, `ER-cent`, `C-SUR`) share the **exact same quantized codes** (`codes_sha256[m, s]`).
2. **Two explicitly separated uncertainty estimates (NEVER conflated!):**
   - **Evaluation-corpus uncertainty (within each seed $s$):** Circular paired moving-block bootstrap over evaluation windows ($B = 49{,}999$ resamples, NumPy `PCG64`, seed `271828`, block length validated in Phase 3, unilateral test on $D_{m,d,c}^{(s)} = L_{\mathrm{SUR}}^{(s)} - L_c^{(s)} < 0$, Holm-corrected across the 12 primary contrasts).
   - **Calibration-sampling uncertainty (across the 5 seeds):** Report **all 5 individual seed outcomes**, the cross-seed mean $\bar{D}_{m,d,c} = \frac{1}{5}\sum_{s=1}^5 D_{m,d,c}^{(s)}$, sample standard deviation across seeds $s_{\text{cal}}$, min/max range across seeds, and exact sign consistency (`k/5` seeds negative). We explicitly acknowledge that $n=5$ seeds does not permit strong asymptotic inference on calibration randomness alone (a two-sided exact sign test on 5 pairs has minimum $p = 0.0625$) and therefore report both sources of variance transparently side by side.

---

## 6. Primary Endpoint, Family Size & Success Criteria

- **Primary endpoint:** Token-weighted evaluation NLL $L = \frac{\sum_t \ell_t}{N_{\text{valid}}}$, difference $D_{m,d,c} = L_{\mathrm{SUR}} - L_c$ (negative favors C-SUR).
- **Primary confirmatory family (12 contrasts on seed-averaged / canonical seed `101` pre-specified before sign-off):**
  $$2\text{ reserved models } (\text{Llama-3.1-8B}, \text{Qwen2.5-14B}) \times 2\text{ corpora } (\text{WT2}, \text{C4}) \times 3\text{ controls } (\text{Base}, \text{Global-1.05}, \text{ER-cent}) = 12\text{ contrasts}.$$
  Holm–Bonferroni correction at $\text{FWER} = 0.05$ (unilateral $H_1: D_{m,d,c} < 0$).
- **Secondary descriptive metrics (reported without confirmatory claims unless registered):** Perplexity, KL vs. FP16 teacher, next-token Top-1 accuracy, teacher argmax agreement, `lm-eval` 0-shot accuracy on 6 frozen tasks (`arc_challenge`, `hellaswag`, `winogrande`, `boolq`, `piqa`, `mmlu` — exact `lm-eval 0.4.13` version & prompt hashes locked), per-channel $\gamma$ distribution, calibration wall-clock time, persistent state bytes, peak VRAM, and Phase 5 real Triton INT2 packed kernel latency/memory benchmarks.
- **Interpretation rules:**
  - *Full confirmation:* all 12 primary contrasts have $D_{m,d,c} < 0$ and $p_{\text{Holm}} \le 0.05$ (and consistent direction across the 5 calibration seeds).
  - *Partial confirmation:* publish the full 12-contrast × 5-seed matrix and restrict conclusions strictly to supported cells.
  - *Failure:* publish negative results in full without altering controls or thresholds retroactively.

---

## 7. Pre-Registration Sign-Off Checklist (Gate G13 — Must Pass Before Any Access to 8B/14B)

- [ ] All Phase 3 Gates (`G0`–`G12`) completed and audited with GPT-6.3 Astra
- [ ] Exact HF commit SHAs of `Llama-3.1-8B` and `Qwen2.5-14B` locked
- [ ] Exact calibration/test data manifest & block length locked
- [ ] Operational BF16 vs FP64 streaming precision policy frozen
- [ ] `paper/icml2027/main.tex` skeleton initialized with empty confirmatory tables
- [ ] Clean git commit SHA & SHA-256 hash of protocol + analysis scripts recorded (`Status: REGISTERED`)
