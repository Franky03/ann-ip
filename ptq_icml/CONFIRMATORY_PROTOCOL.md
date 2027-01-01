# Pre-Registered Confirmatory Protocol — Phase 4 (ICML 2027)

```text
Study: Restoring Signal Gain in 2-Bit LLMs with Frozen Quantization Codes
Protocol version: 1.0
Status: REGISTERED
Registration timestamp: 2027-01-01T21:08:00Z
Registration identifier: ICML2027-CSUR-G13-v1
Primary hypotheses: 12
Calibration replicates: 5
Primary estimator: C-SUR, p=1, delta=0, All-7
Multiplicity control: Holm FWER 0.05
Reserved-model access: ENABLED AFTER INTEGRITY VERIFICATION
```

> **Epistemic Discipline Notice:** Neither `Llama-3.1-8B` nor `Qwen2.5-14B` has been downloaded, tokenized, profiled, or evaluated during Phases 0–3.5. No hyperparameter, clamping threshold, bias toggle, or evaluation window may be modified after this protocol is registered (`Status: REGISTERED`) and hashed in `ptq_icml/REGISTRATION_MANIFEST.json`.

---

## 1. Primary Confirmatory Question

Does **Centered Signal-Unbiased Restoration (C-SUR)** with theoretically fixed exponent $p = 1$ ($\gamma_j = A_j / C_j = \operatorname{Var}(y_j)/\operatorname{Cov}(y_j, z_j)$, $\delta_j = 0$), applied channel-wise across all 7 linear projections per decoder layer to **frozen 2-bit quantization codes** and calibrated via $O(d_{\text{out}})$ FP64 Chan/Welford streaming paired moments on shared BF16 teacher activations, reduce evaluation negative log-likelihood (NLL) on reserved models relative to:
1. Uncorrected 2-bit baseline (`Base`, $\gamma = 1$),
2. Fixed global multiplicative rescaling (`Global-1.05`, $\gamma = 1.05$, frozen from development), and
3. Centered variance restoration (`ER-cent`, $p = 0$, $\gamma_j = \sqrt{A_j / B_j}$)?

---

## 2. Reserved Models & Frozen Quantization Settings

| Reserved Model (Base, BF16) | Rotation | Quantizer | Bits / Group | Calibration Corpus | Evaluation Corpora |
|---|---|---|---|---|---|
| `unsloth/Meta-Llama-3.1-8B` (canonical unmodified BF16 mirror of Meta-Llama-3.1-8B; immutable commit SHA `e9a141a2091ea561b96483212645a2a05e6f99fc`) | Hadamard-128 | Strong GPTQ (`actorder=True`, `damping_rel=0.01`, `block_size=128`, 24-pt MSE clip) | INT2 / `g=128` | C4 train shard (5 strictly disjoint doc-ID partitions) | WikiText-2 test (all full 1024-tok windows) & C4 val (256 reserved 1024-tok windows, offset >= 1500) |
| `Qwen/Qwen2.5-14B` (immutable commit SHA `97e1e76335b7017d8f67c08a19d103c0504298c9`) | Hadamard-128 | Strong GPTQ (`actorder=True`, `damping_rel=0.01`, `block_size=128`, 24-pt MSE clip) | INT2 / `g=128` | C4 train shard (5 strictly disjoint doc-ID partitions) | WikiText-2 test (all full 1024-tok windows) & C4 val (256 reserved 1024-tok windows, offset >= 1500) |

- **Excluded from primary confirmation:** $p = 0.75$, `Gate/Up`-only, `ER+bias`, `C-SUR+bias`, selective channel disabling, and validation-tuned global scale. All remain development / exploratory findings only.

---

## 3. Frozen Interventions (Zero Post-Access Tuning)

All four variants operate on the **exact same frozen quantized integer codes**, group assignments, permutations, original scales, original offsets, and native module biases within each `(model, seed)` cell (verified via 5 independent SHA-256 hashes: `codes_sha256`, `scales_sha256`, `offsets_sha256`, `perm_sha256`, `base_bf16_sha256`, plus bitwise `torch.equal(W_base_bf16, W_identity_bf16)` at $\gamma=1$):

| Variant | Per-Channel Gain $\gamma_j$ | Additive Bias $\delta_j$ | Projections | Notes |
|---|---:|---:|---|---|
| `Base` | $1$ | $0$ | All-7 | Frozen Strong GPTQ codes & scales |
| `Global-1.05` | $1.05$ | $0$ | All-7 | Uniform scalar frozen from development |
| `ER-cent` ($p=0$) | $\sqrt{A_j / B_j}$ | $0$ | All-7 | Centered variance restoration |
| `C-SUR` ($p=1$) | $A_j / C_j$ | $0$ | All-7 | Centered unit linear signal gain |

- Applied to all 7 linear projections per decoder layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), excluding embeddings, RMSNorm, and `lm_head`.
- Native module biases (e.g., Qwen `q/k/v_proj`) are preserved strictly unscaled: `out = gamma * (x @ Q^T) + b_orig`.
- C-SUR introduces no additional stored gain parameters when folded into existing affine quantization metadata ($S'_{jg} = \gamma_j S_{jg}$, $Z'_{jg} = \gamma_j Z_{jg}$).

---

## 4. Data, Numerical, Execution & Edge-Case Policy

### 4.1 Data, Context and Masking Policy (Frozen)
| Split | Configuration | Details |
|---|---|---|
| Calibration (`C4 train`) | `128 x 512` tokens per seed | 5 strictly disjoint document partitions (`ptq_icml/c4_confirmatory_manifest.json`, `PCG64(3407)`, `cross_seed_doc_overlap = 0`) |
| WikiText-2 test | All complete `1024`-token windows | Full `wikitext-2-raw-v1` test split, non-overlapping |
| Reserved C4 test | `256 x 1024` tokens | `c4-validation` shard starting at valid doc `#1500` (strictly disjoint from Phase 0–3 dev C4 test docs) |
| Auxiliary validation | `64 x 512` tokens (`16` seqs for descriptive KL) | `c4-train` shard offset `#12000` (disjoint from all 5 calibration seeds) |
| Context / Token Policy | Reset per window; first token excluded; `add_special_tokens=False`; exact HuggingFace causal mask (`create_causal_mask`); `temperature = 1.0` | Validated bitwise against full-model forward (`< 1e-7` per-token NLL diff, exact future-token causality) |

### 4.2 Numerical Precision Policy (Frozen)
```text
Teacher weights: BF16
Teacher forward: BF16
Quantized forward: BF16
Paired linear outputs: BF16
Streaming accumulators: FP64 (Chan/Welford, tiled token_chunk=128)
Gain construction: FP64
Canonical weight reconstruction: FP64, exact order Q'_{p,jg} = (gamma_j * Z_{jg}) + (gamma_j * S_{jg}) * Q_{i,jg} -> invperm -> Hadamard (FP64) -> BF16 cast
Final reconstructed weights: BF16
Logits for NLL and KL: FP32 (chunked logits_token_chunk=64)
Stored NLL sums and statistical analysis: FP64
TF32: disabled (allow_tf32 = False)
Evaluation temperature: 1.0
```

### 4.3 Edge-Case & Memory Execution Policy (Frozen)
- **Channel validity:** valid iff $A_j > 10^{-12}\overline{A}_{\text{module}}$, $B_j > 10^{-12}\overline{B}_{\text{module}}$, and $C_j > 10^{-6}\sqrt{A_j B_j}$ ($\rho_j > 10^{-6}$). Degenerate channels fall back deterministically to $\gamma_j = 1.0$ and are logged in full. **No factor clipping** is applied.
- **32 GB RTX 5090 Memory Architecture (`ptq_icml/confirmatory_engine.py`):** CPU model residency (ZERO `model.to(dev)` calls), 1 decoder layer on GPU at a time, 1 active quantization projection at a time, shared per-stage GPTQ Hessian (`collect_gptq_hessian_only`), in-place diagonal jitter Cholesky (separating `torch.OutOfMemoryError` from Cholesky `RuntimeError`), tiled streaming (`token_chunk=128`), chunked FP64 reconstruction (`row_chunk=256`), and layer-wise evaluation (`batch_size=1`, `logits_token_chunk=64`).

---

## 5. Calibration Replicates and Primary Estimand

The registered calibration seeds are `[101, 202, 303, 404, 505]`.

For every reserved model and calibration seed, Strong GPTQ is independently recomputed using the registered calibration sample. All four interventions share the same frozen integer codes, group assignments, permutations, original scales, original offsets, and native biases within that model-seed pair.

Calibration samples are generated using the frozen document-ID manifest (`ptq_icml/c4_confirmatory_manifest.json`, partitioned without replacement via `PCG64(3407)` so `cross_seed_doc_overlap = 0`; we explicitly note that partitioning without replacement induces weak negative finite-pool dependence across replicates). Document IDs, sample order, token counts, and SHA-256 hashes are recorded. Calibration and evaluation documents are strictly disjoint.

Evaluation windows are identical across all calibration seeds and interventions within each model-corpus pair.

Let $S[m,d,s,v,i]$ denote the summed negative log-likelihood over the valid target tokens of evaluation window $i$, and let $N[m,d,i]$ denote its valid target-token count.

For control $c \in \{\text{Base}, \text{Global-1.05}, \text{ER-cent}\}$, define
$$D[m,d,c,s] = \frac{\sum_i \big(S[m,d,s,\mathrm{SUR},i] - S[m,d,s,c,i]\big)}{\sum_i N[m,d,i]}.$$

The primary estimand is the equally weighted average over the five registered calibration replicates:
$$\bar{D}[m,d,c] = \frac{1}{5}\sum_{s \in \{101,202,303,404,505\}} D[m,d,c,s].$$

Negative values favor C-SUR.

No individual calibration seed is designated as the primary seed. No seed may be removed, substituted, or selected based on observed performance.

The primary inference is conditional on the five registered calibration replicates. Calibration variability is reported separately for each contrast through all five individual estimates, their sample standard deviation ($s_{\mathrm{cal}}$), minimum, maximum, and the number of strictly negative estimates (`k/5`).

No population-level inference over calibration randomness or arbitrary model architectures is claimed.

---

## 6. Primary Statistical Analysis and Decision Rules

The primary family contains exactly **12 one-sided hypotheses**:
$$2\text{ reserved models } (\text{Llama-3.1-8B}, \text{Qwen2.5-14B}) \times 2\text{ evaluation corpora } (\text{WT2}, \text{C4}) \times 3\text{ controls } (\text{Base}, \text{Global-1.05}, \text{ER-cent}) = 12.$$

For every contrast:
$$H_0: \bar{D}[m,d,c] \ge 0 \qquad \text{vs.} \qquad H_1: \bar{D}[m,d,c] < 0.$$

For each model-corpus pair, perform a paired circular moving-block bootstrap over ordered evaluation windows (`ptq_icml/confirmatory_engine.py:paired_circular_mbb`):
- **Bootstrap replicates:** $B = 49{,}999$ ($p_{\min} = 1 / 50{,}000 = 0.00002$)
- **Generator & Master seed:** NumPy `PCG64`, seed `271828`
- **Block length:** `block = 8` consecutive evaluation windows (empirically justified by Phase 3.5 lag-1..8 autocorrelation & sensitivity audit at `block in {1, 4, 8, 16}`)
- **Sampling unit:** evaluation window
- **Confidence intervals:** marginal 95% basic bootstrap intervals (`[observed - q975, observed - q025]`, not simultaneous)

For each bootstrap replicate, sample $\lceil n/8 \rceil$ starting indices uniformly with replacement from $\{0,\dots,n-1\}$, expand each starting index into 8 consecutive indices with circular wraparound, and truncate the concatenation to length $n$. Use the same sampled indices across all five calibration seeds, all four interventions, and all three contrasts within the model-corpus pair. Recompute each token-weighted contrast on the resampled windows and average over the same five calibration seeds ($\bar{D}_b^*$).

The one-sided null-centered bootstrap p-value is:
$$p_{\mathrm{raw}} = \frac{1 + \operatorname{count}\big(\bar{D}_b^* - \bar{D} \le \bar{D}\big)}{50{,}000}.$$

Apply **Holm–Bonferroni correction once** across the 12 primary p-values at family-wise $\alpha = 0.05$ (`ptq_icml/confirmatory_engine.py:holm_bonferroni`). Do not perform separate confirmatory hypothesis tests for the five individual calibration seeds.

- **Statistically supported contrast:** $\bar{D} < 0$ and $p_{\mathrm{Holm}} \le 0.05$.
- **Directionally consistent contrast:** all 5 individual calibration-seed differences $D[m,d,c,s] < 0$.
- **Full confirmation:** all 12 contrasts are statistically supported and directionally consistent.
- **Partial confirmation:** at least 1 contrast is statistically supported without satisfying full confirmation (conclusions strictly restricted to supported cells).
- **Unsupported:** 0 contrasts statistically supported.
- **Mandatory transparency:** all 12 aggregated contrasts and all 60 seed-level differences are published regardless of outcome. All secondary metrics (PPL, KL vs. BF16 teacher, Top-1 accuracy, BF16 teacher argmax agreement, `lm-eval 0.4.13` 0-shot accuracy on `arc_challenge`, `hellaswag`, `winogrande`, `boolq`, `piqa`, `mmlu`, and Phase 5 Triton kernel latency/memory) are descriptive.

---

## 7. Failures, Resumption and Blinding

One deterministic resumption is permitted for an external interruption or I/O failure, using identical frozen artifacts and execution settings.

Numerical integrity failures, non-finite outputs, hash mismatches, and out-of-memory errors are recorded as technical failures. No performance-dependent execution change is allowed.

Incomplete contrasts cannot support confirmation. For multiplicity accounting, untestable primary contrasts receive $p = 1$ and are identified as missing technical outcomes.

All attempts and failures are retained.

No substitution of models, calibration seeds, controls, evaluation documents, or numerical policies is permitted.

Primary outcome metrics remain concealed (`ptq_icml/run_phase4_confirmatory.py` writes raw window sums silently without printing NLL/PPL) until the complete 10-run registered matrix (fixed interleaved order: `Llama-3.1-8B` then `Qwen2.5-14B` for seeds `101, 202, 303, 404, 505`) has finished or a terminal technical failure has been recorded.

---

## 8. Gate G13 — Registration and Access Checklist (27 Items)

- [x] 1. G0–G12 audit archived with all limitations (`ptq_icml/ASTRA_PHASE3_AUDIT.md`, `ptq_icml/PHASE3_FINAL_AUDIT.md`).
- [x] 2. D11 development-only SwiGLU diagnostic completed (`ptq_icml/results/phase35_closure.json`: nonlinear SiLU `Gate_only` drives 2.2×–14× more NLL recovery than `Up_only` across both Qwen-3B and Llama-3B).
- [x] 3. Held-out DC diagnostics use calibration-fitted parameters (`A1`: 98.8%–99.3% OOS DC reduction on unrot, 87.7%–96.2% on had128; matched-per-module 1% random control isolates −3.56 PPL channel-specific DC effect).
- [x] 4. Canonical BF16 identity verified bitwise (`torch.equal(W_base_bf16, W_identity_bf16)` exact across 100% of projections, including all 196 projections of Qwen2.5-7B).
- [x] 5. Exact model repository identifiers fixed (`unsloth/Meta-Llama-3.1-8B` and `Qwen/Qwen2.5-14B`).
- [x] 6. Immutable model and tokenizer revisions recorded (`e9a141a2091ea561b96483212645a2a05e6f99fc` and `97e1e76335b7017d8f67c08a19d103c0504298c9`, resolved via metadata-only API before any weight download).
- [x] 7. Calibration and evaluation manifests frozen (`ptq_icml/c4_confirmatory_manifest.json`).
- [x] 8. Calibration sampling algorithm hashed (`ptq_icml/confirmatory_engine.py`).
- [x] 9. Evaluation and masking policy frozen (`create_causal_mask`, 512/1024, temp=1).
- [x] 10. Exact GPTQ implementation and parameters frozen (`strong_gptq_lowmem`, `Had128`, `2-bit`, `g=128`, `actorder=True`, `damping_rel=0.01`).
- [x] 11. Operational precision and fallback policies frozen (BF16 teacher, FP64 streaming/reconstruction, `min_rho=1e-6`, no clipping).
- [x] 12. Five calibration replicates registered (`[101, 202, 303, 404, 505]`, `cross_seed_doc_overlap=0`).
- [x] 13. Twelve primary hypotheses explicitly enumerated.
- [x] 14. Circular MBB and Holm implementation tested (`ptq_icml/test_phase35_strict.py` PASS).
- [x] 15. Block-length justification archived (`A4`: across 18 dev pairs, lag-1 up to +0.52 decays into noise `|ac8| <= 0.11` by lag-8; 100% decision invariance across `block in {4, 8, 16}` -> `block = 8` frozen).
- [x] 16. Failure and resumption policy frozen (Section 7).
- [x] 17. Streaming-only memory benchmark completed on Qwen-7B (`A3`: isolated extra peak VRAM = `599.9 MiB` < 2 GiB, `max_reserved = 1,068.0 MiB`, `62.6s`, `gptq_peak = 14.07 GiB` at `d_in=18,944`).
- [x] 18. Synthetic large-layer GPTQ memory test passed (`d_out=20,480` streaming `119.7 MiB`, `5120x13824` GPTQ `7.52 GiB`).
- [x] 19. Layer-wise evaluation equivalence verified (`5.97e-08`/tok vs full model, exact future-token causality).
- [x] 20. Secondary benchmark versions and tasks frozen (`lm-eval 0.4.13`, 6 zero-shot tasks).
- [x] 21. Empty confirmatory result tables committed (`paper/icml2027/main.tex`, `tab:confirmatory_12` — 12 empty rows).
- [x] 22. Analysis and table-generation scripts frozen (`ptq_icml/run_phase4_confirmatory.py`, `ptq_icml/generate_phase4_tables.py`).
- [x] 23. Dependency and hardware manifests recorded (`ptq_icml/REGISTRATION_MANIFEST.json`).
- [x] 24. Clean git tree verified (pre-registration commit).
- [x] 25. Registration artifact SHA-256 recorded externally in `ptq_icml/REGISTRATION_MANIFEST.json`.
- [x] 26. Independent timestamped registration deposited (annotated Git tag `g13-registration-v1` pushed to `github.com:Franky03/ann-ip.git` prior to any weight download).
- [x] 27. Access guard validates registration integrity (`run_phase4_confirmatory.py:verify_g13_registration_guard`).
