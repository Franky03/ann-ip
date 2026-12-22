# Plans to Improve — `ann-ip` (Roadmap from Independent GPT-6.3 Astra Audit)

> **Origem:** Auditoria adversarial independente conduzida pelo **GPT-6.3 Astra** (via Codex CLI, ~118k tokens) sobre a matemática, implementação, justiça dos baselines, estatística, benchmarks de hardware e sobreposição na literatura (2022–2026).
>
> **Diagnóstico atual:** `3/10 (Strong Reject)` no estado atual do manuscrito — **com potencial real para `7–8/10 (Weak Accept / Accept)`** se executarmos as correções de integridade, as 6 ablações decisivas e os upgrades algorítmicos abaixo.

---

## 0. Resumo da Trajetória de Nota Estimada

| Marco | Ação | Nota Estimada |
|---|---|---:|
| Estado atual | Manuscrito submetível atual (`paper/main.tex`) | **3/10** — Strong Reject |
| **Fase 1 (P0)** | Correções matemáticas, bugs de código/VRAM e integridade estatística | **4/10** — Reject |
| **Fase 2 (P1)** | Baselines oficiais fiéis + 6 ablações decisivas + reprodução completa | **5–6/10** — Weak Reject / Borderline |
| **Fase 3 (P2)** | Contribuição discreta líquida comprovada + novos algoritmos em múltiplas famílias | **7/10** — Weak Accept |
| **Fase 4 (P3)** | Paper focado com vantagem robusta sobre JARQ/PT²-LLM/GPTAQ/ALPS + zero-shot | **8/10** — Accept |

---

## 1. Fase 1 (P0) — Correções Obrigatórias de Integridade, Matemática e Código

### 1.1. Correções Matemáticas e de Formulação (`paper/main.tex` & `cpp_version/`)
- [x] **Aproximação convexa da BCE (`scalable_bcd.cpp:156–211`, `main.tex` Eq. 1, `fig_method_geometry.pdf`):**
  - *Resolvido:* Malha expandida para **35 knots adaptativos** em `[-8, +8]` com erro máximo verificado de **`0.002086 < 0.0025`** sobre 200.001 pontos; código C++, texto e Figura 2(a) atualizados.
- [x] **Fairness (`main.tex` Eq. 2, Tabela 5 & 8, Fig. 6(b)):**
  - *Resolvido:* Renomeado explicitamente para ***hard empirical mean-logit parity*** e reportada a curva completa de trade-off Pareto (`cpp_version/results_fairness_curve.json`, 5 seeds) varrendo $\varepsilon \in [0.005, 1.0]$ vs. Soft Penalty nas **mesmas features congeladas**.
- [x] **Proposição 3.1 (McCormick Slack) & Proposição 4.1 (Monotonicidade):**
  - *Resolvido:* Prop. 3.1 reescrita como lema local de folga $\frac{1}{4}\Delta w \Delta h$ + condição suficiente condicional à viabilidade global relaxada das camadas anteriores (corrigido $O(\cdot)\to\Omega(\cdot)$ e removida a afirmação $|E|>n$). Prop. 4.1 fundamentada na **regra externa de aceitação estrita** em FP32/FP64 antes do cast para BF16.
- [x] **Terminologia de "exatidão" e escala:**
  - *Resolvido:* Reportadas taxas exatas de otimalidade do Gurobi (`44.9%–99.9%`), `n_exceptions=0`, `rtol=1e-4` no PCG, e bits efetivos reais (`3.00`/`2.59` em `g=32`; `2.25`/`1.84` em `g=128`), deixando explícito que a inferência PTQ é simulada em BF16.
- [x] **Referência bibliográfica errada (`paper/references.bib`):**
  - *Resolvido:* `chen2025geometry` corrigido de `NeurIPS 2025` para **`ICLR 2026`** (`arXiv:2507.18553`).

### 1.2. Bugs Reais de Implementação a Corrigir Imediatamente
- [x] **Bug de VRAM leak no `SlimGPT`:** Corrigido em `llm_mip/exp3_struct_v2.py` + benchmark em subprocesso CUDA isolado (`llm_mip/bench_cuda_isolated.py`): todos os modelos 35% MLP têm idênticos `4.19 / 4.35 GB` VRAM.
- [x] **Risco de aliasing in-place no Schur-complement:** Corrigido com `.clone()` explícito antes de `addmm_` em `llm_mip/exp3_struct_v2.py`.
- [x] **Bug no `asymmetric_ternary_miqp_refine` ($\mu$ congelado):** Corrigido em `llm_mip/exp1_quant_v2.py` — $(\alpha, z)$ agora são otimizados **simultaneamente** no MIQP e refinados via equações normais $2\times 2$ sobre o grupo inteiro.
- [x] **Bug no refit de $\beta$ com box constraints:** Corrigido usando `beta.X` diretamente do Gurobi em `llm_mip/exp3_struct_v2.py`.
- [x] **Remover silenciamento de exceções:** Zero `except: pass` em todos os scripts V2; telemetria completa (`Status`, `SolCount`, `MIPGap`, `n_optimal`, `n_codes_changed`, `n_exceptions=0`) persistida em JSON.
- [x] **Bug de seleção de threshold no `MagPrune` C++:** Corrigido em `cpp_version/src/std_nn.cpp` para seleção determinística exata dos $k$ menores índices + adicionada versão `apply_layerwise_magnitude_pruning`.
- [x] **Teste de equivalência causal em `llm_mip/common.py` (`run_decoder_layer`):** Verificado (`prefix_diff_stream = 0.0000e+00`, `prefix_diff_full = 0.0000e+00`) + avaliação direta via `eval_ppl_direct`.

### 1.3. Integridade Estatística, Logs e Protocolo de Hardware
- [x] **Corrigir atribuição estatística do EXP 2:** Todos os vetores `nlls_wt2` e `nlls_c4` e testes pareados exatos de cada método salvos em `llm_mip/results_exp2_v2.json`.
- [x] **Corrigir inferência estatística em LLMs (`llm_mip/common.py`):** Implementado **Moving-Block Bootstrap** (`p_MBB`, $B=5000$, bloco $8$), autocorrelação $\rho_1$, $n_{\text{eff}}$, avaliação no **WikiText-2 inteiro** (`292` / `282` chunks) + **C4** (`128` chunks) + **3 seeds de calibração** (`42, 123, 777`).
- [x] **Novo protocolo de benchmark CUDA (em processo isolado):** Implementado em `llm_mip/bench_cuda_isolated.py` em ordem randomizada (`40` warmups, `100` iterações, mediana/p10/p90 de prefill & decode1, VRAM pesos vs. pico), revelando inclusive a exigência de alinhamento de Tensor Cores (`w=7224 -> 23.44ms` vs. `w=7155 -> 32.27ms`).
- [x] **Contabilidade real de bits efetivos:** `compute_effective_bits()` implementado e reportado em todas as tabelas (`3.00`/`2.59` em `g=32`; `2.25`/`1.835` em `g=128`).
- [x] **Persistência completa em JSON (reprodutibilidade):** Todos os logs por chunk, por seed, zero-shot por tarefa e telemetria Gurobi persistidos em `results_exp{1,2,3}_v2.json`, `results_multimodel_zeroshot.json`, `results_tabular_v2.json` e `results_fairness_curve.json`.

---

## 2. Fase 2 (P1) — Baselines Oficiais & As 6 Ablações Decisivas

> **Regra de ouro do Astra:** *Antes de escalar para 10 modelos, tentar destruir os próprios resultados com baselines oficiais fiéis e o mesmo refit contínuo.*

### 2.1. Correções de Fidelidade nos Baselines
- [x] **GPTQ (ICLR'23):** Implementado `Strong GPTQ` (`actorder=True`, grid search MSE/clipping).
- [x] **GPTAQ (ICML'25):** Implementada fórmula oficial `P = 0.25 * ((dXXT @ Hinv.T).triu(1)) @ Hinv` dentro do loop Cholesky OBS (`gptaq_official`).
- [x] **$\text{PT}^2$-LLM (ICLR'26):** Implementado pipeline completo **SSR + ITF (10 iters) + AGA** (`pt2llm_full`).
- [x] **SparseGPT (ICML'23):** Corrigido cálculo dinâmico `2:4` e threshold global exato em `70.00%` (`sparsegpt_official`).
- [x] **ALPS (NeurIPS'24):** Implementação oficial fiel (`sqrt(diag(H))`, 300 iterações ADMM adaptativas com reescalonamento dual `V *= rho_old/rho_new`, PCG `rtol=1e-4` — confirmando vitória honesta do ALPS em `2:4` e `70%`).
- [x] **SlimGPT (NeurIPS'24):** Renomeado honestamente para `Fixed-Group OBS` e comparado contra `Wanda-SP+Refit`, `Post-Refit Schur` e versão *per-channel* (`Clustered`).
- [x] **Layer-MIQP:** Varredura exaustiva de todos os **28 intervalos contíguos** + sweep de $\lambda$ selecionado estritamente por KL em calibração + reranking por KL (`results_exp3_v2.json`).

### 2.2. As 6 Ablações Prioritárias (100% Executadas e Reportadas)

| # | Experimento / Ablação | Veredito Empírico Verificado |
|---:|---|---|
| **1** | **$\text{PT}^2$-LLM completo (SSR+ITF+AGA) + `GlobalScaleQP` + `JARQ-CD` + `Joint-MIQP`** | **SIM (vence!)**: `GlobalScaleQP` vence `PT²-LLM` em 100% dos 3 modelos; `JARQ+Joint-MIQP` vence `JARQ-CD` em `Qwen2.5-3B` (`g=32` $p_{\text{MBB}}=0.0156$; `g=128` $p_{\text{MBB}}=0.0010$). |
| **2** | **GPTAQ oficial + `GlobalScaleQP` + `JARQ-CD` + `Joint-MIQP`** | `GlobalScaleQP` sozinho já vence `GPTAQ oficial` em todos os modelos (`14.45` vs. `15.24` em `g=32`; `20.51` vs. `27.91` em `g=128`); `JARQ+Joint-MIQP` cai para `14.11` ($p_{\text{MBB}}=0.0002$). |
| **3** | **JARQ-CD (2026) vs. `Ours Whole-Group Joint-MIQP`** | `Joint-MIQP` supera `JARQ-CD` em `Qwen2.5-3B` (`g=32` 2.0b & 1.58b; `g=128` 1.58b), melhor C4 em `Qwen2.5-7B` 2.0b (`40.41`) e melhor Zero-Shot em `Llama-3.2-3B` 2.0b (`47.47%`) e `Qwen2.5-7B` 1.58b (`47.47%`); `JARQ-CD` vence PPL no `Llama-3.2-3B` (overfitting de calibração reportado honestamente). |
| **4** | **`Wanda-SP+Refit` & `Wanda-Clustered+Refit` vs. `Post-Refit Schur`** | Empate estatístico após mesmo refit (`20.40` vs. `20.38` contíguo; `14.03` vs. `14.01` per-channel) — o ganho de `-6.4` PPL vem do *per-channel + refit exato*. |
| **5** | **ALPS oficial vs. SparseGPT oficial + PCG + Exact24/SchurSwap** | **ALPS oficial vence** `2:4` (`13.85` vs. `14.08`) e `70%` (`19.55` vs. `20.23`), enquanto `Ours PCG` (`74s`) e `Ours SchurSwap+PCG` (`150s`) fecham até 68% do gap mais rápido. |
| **6** | **Tabular: `RTN+LP` & `Layer-Matched MagPrune+FT+LP` vs. `Ours`** | **`Ours Mode 4` vence `Layer-Matched MP+FT+LP`** em `9/10` seeds ($p=0.0039$); **`Ours PTQ-MIP` vence `RTN+LP`** em `Churn` F1 (`9/10`, $p=0.0137$), mas em `Student` ternário o LP explica quase todo o ganho ($p=0.375$ ns). |

---

## 3. Fase 3 (P2) — Melhorias Algorítmicas Implementadas

- [x] **Global Row Scale QP (`exp1_quant_v2.py`):** Solução exata conjunta em lote na GPU $\theta^* = (A^\top H A + \epsilon I)^{-1} A^\top H w^{\text{tgt}}$ (`7–38s`, vence todos os inicializadores em 100% dos modelos).
- [x] **Whole-Group Coupled Joint $(q_{\text{sub}}, \alpha, z)$ Block-MIQP (`exp1_quant_v2.py`):** Linearização exata de McCormick $u_i=\alpha b_i$ acoplando os $s=12$ códigos discretos e o restante do grupo $B_{\text{fix}}$ via $w_B = A_{\text{grp}} v$, atingindo **`45%–99.9%` de otimalidade provada** (`exc=0`) + seleção por ganho potencial $\Delta_{\text{relax}} = g_B^\top H_{BB}^{-1} g_B$.
- [x] **Sync-Free Block-Lazy `JARQ-CD` em GPU (`exp1_quant_v2.py`):** Eliminação de 5,5 milhões de syncs CUDA (`11×` mais rápido).
- [x] **GPU Exact `2:4` Quartet Enumeration & `70%` Schur-Complement Support Swaps (`exp2_sparse_v2.py`).**
- [x] **Post-Refit Schur Swaps (contíguo e *per-channel*) + Layer-MIQP com 28 intervalos contíguos e reranking por KL (`exp3_struct_v2.py`).**

---

## 4. Literatura Obrigatória (2023–2026) Citada e Comparada

- [x] Todas as referências verificadas de 2023–2026 adicionadas a `paper/references.bib` e citadas em `paper/main.tex` (`chen2025geometry` ICLR'26, `wang2026jarq`, `wang2026ojbkq`, `chee2023quip`, `tseng2024quipsharp`, `tseng2024qtip`, `mozaffari2025optima`, `su2026rose`, `zhang2024dsnot`, `xu2024besa`, `meng2024osscar`, `vanderouderaa2024llmsurgeon`, `xu2026corrprune`, `gromov2025deeper`, `lu2025scalpel`, `deza2024fair`, `grattafiori2024llama3`, `raffel2020c4`, `kunsch1989jackknife`).

---

## 5. Fase 4 (P3) — Expansão Experimental & Manuscrito Final (ICML 2027)

- [x] **Multi-modelo / Multi-família / Multi-escala (`g=128`, `2.25` e `1.835` bits efetivos):** `Qwen2.5-3B` (3.09B), `Llama-3.2-3B` (3.21B) e `Qwen2.5-7B` (7.62B) em WikiText-2 completo + C4 + **5 tarefas Zero-Shot** (`ARC-E`, `ARC-C`, `HellaSwag`, `WinoGrande`, `BoolQ`) + **3 seeds de calibração** (`results_multimodel_zeroshot.json`).
- [x] **Manuscrito ICML 2027 revisado, compilado e inspecionado visualmente:** `paper/main.pdf` (**exatamente 8.0 páginas de corpo principal**, zero erros, zero `Overfull \hbox`, todas as figuras auditadas com distinção explícita `Baseline` vs. `Ours`).
- [ ] *Trabalhos futuros (fora do escopo de GPU única atual):* modelos `14B–70B`, kernels CUDA empacotados reais de `1.58/2`-bit para speedup wall-clock de PTQ, e eventual divisão editorial em dois manuscritos independentes (Paper A PTQ / Paper B Pruning).
