# Plano Mestre Conjunto v2 (Revisado e Rigorizado) — ICML 2027

> **Histórico de revisão:** Versão v2 incorporando todas as 9 correções matemáticas e metodológicas da revisão cética pós-v1 (decomposição telescópica em 3 termos, corolários exatos e formulação angular $O(\theta^2)/O(\theta^4)$ do Teorema 1, sensibilidade residual quantitativa $\frac{\|F\|\sin\phi}{\|h+F\|}$, Teorema 3 da Distorção Energética Direcional $d_M(w)-d_M(q)$ + auditoria P0.7, risco energético fora da amostra $\mathcal{J}(\alpha)$ para shrinkage, e reconciliação histórica P0.0).

---

## 0. Posicionamento Científico e Título Alvo

**Resultado experimental mais revelador até o momento (Fase 2A-Block B, 78/104 runs ao vivo, códigos 100% congelados SHA-256):**

| Modelo / Backend | Rotação | `none` (WT2) | `euclid` ($p=1$) | `diag_hcal` ($p=1$) | `h_cal` ($p=1$) | `scalar` ($p=1$) | `seq_hcal` ($p=1$) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B / `global_scale_qp` | Unrotated | 26.082 | 13,537.4 | 424.7 | **23.263** | 23.999 | 24.131 (`23.104` em $p=0.75$) |
| Qwen2.5-3B / `gptq` | Unrotated | 39.970 | 73,658.5 | 1,443.4 | 36.781 (`34.230` em $p=0.5$) | 41.050 | **35.020** (`30.036` em $p=0.75$) |
| Qwen2.5-3B / `global_scale_qp` | Hadamard-128 | 16.901 | 16.115 | **16.042** | 16.295 | 16.472 | 16.029 |
| Qwen2.5-3B / `gptq` | Hadamard-128 | 16.516 | 16.058 | **16.000** | 16.196 | 16.291 | 16.102 |
| Llama-3.2-3B / `gptq` | Hadamard-128 | 21.896 | 20.744 | **20.551** | 21.084 | 21.532 | 22.394 |
| Llama-3.2-3B / `global_scale_qp` | Hadamard-128 | 22.662 | 21.190 | **21.060** | 21.406 | 22.329 | 21.915 |

**Direção principal adotada (Plano B como narrativa default; `t-Gate` mantido apenas se demonstrar ganho complementar expressivo no fatorial):**
> **Título alvo:** *When Better Reconstruction Hurts: Radial Attenuation and Energy Estimation in Ultra-Low-Bit Language Model Quantization*

A teoria busca explicar simultaneamente **três fenômenos unificados**:
1. Por que otimizar reconstrução quadrática local induz **atenuação radial** mesmo com dados infinitos;
2. Por que restaurar a energia paga uma **penalidade pequena e determinística** no erro local ($O(\theta^4)$ vs déficit $O(\theta^2)$);
3. Por que a escolha da **geometria do estimador $M$** pode tanto melhorar o modelo quanto causar **colapso catastrófico** ($13\text{k}$–$73\text{k}$ PPL) — e como prever/evitar isso via distorção direcional $d_M(w) - d_M(q)$.

---

## 1. Fundamentação Matemática Corrigida e Rigorosa

### 1.1. Decomposição Telescópica em 3 Termos (Otimização + Estimação + Especificação)
Defina $H = \mathbb{E}[xx^\top]$, $\widehat{H} = \frac{1}{n}X^\top X$, $R_H(Q) = \operatorname{tr}[(W-Q)H(W-Q)^\top]$, $\widehat{Q} = \arg\min_{Q\in\mathcal{Q}} R_{\widehat{H}}(Q)$, $Q_H^\star = \arg\min_{Q\in\mathcal{Q}} R_H(Q)$ e $Q_L^\star = \arg\min_{Q\in\mathcal{Q}} \mathcal{L}(Q)$. Para qualquer solução algorítmica $Q_{\text{alg}} \in \mathcal{Q}$:
$$
\mathcal{L}(Q_{\text{alg}}) - \mathcal{L}(Q_L^\star)
=
\underbrace{\mathcal{L}(Q_{\text{alg}}) - \mathcal{L}(\widehat{Q})}_{\text{Otimização}}
+
\underbrace{\mathcal{L}(\widehat{Q}) - \mathcal{L}(Q_H^\star)}_{\text{Estimação}}
+
\underbrace{\mathcal{L}(Q_H^\star) - \mathcal{L}(Q_L^\star)}_{\text{Especificação }\ge 0}.
$$
- **Rigores explícitos:** Esta é uma identidade telescópica (NÃO afirmar "falhas ortogonais"). Apenas o termo de **Especificação** é garantidamente $\ge 0$ sobre o mesmo $\mathcal{Q}$; os termos de **Otimização** e **Estimação** podem ser **negativos** quando erro de otimização ou de estimação acidentalmente evita soluções ruins do objetivo desalinhado. O desaparecimento assintótico da estimação é condicionado à consistência de $\widehat{H}$ e à estabilidade dos minimizadores.

### 1.2. Teorema 1 (Atenuação Radial, Custo Relativo Exato e Escala Angular $O(\theta^2)/O(\theta^4)$)
Para uma linha $w$ e direção quantizada fixa $q$ com $a = \|w\|_H > 0$, $b = \|q\|_H > 0$ e $\rho = \cos_H(w, q) = \frac{w^\top H q}{ab} \in (0, 1)$, escrevendo $\theta = \arccos(\rho)$:
$$
R(s) = \|w - sq\|_H^2 = a^2(1 - \rho^2) + (sb - a\rho)^2.
$$
1. **Ótimo MSE e atenuação:** $s_{\mathrm{MSE}} = \frac{a\rho}{b}$ satisfaz $\frac{\|s_{\mathrm{MSE}}q\|_H}{\|w\|_H} = \rho < 1$ e $\frac{\mathbb{E}[\hat y^2]}{\mathbb{E}[y^2]} = \rho^2$, com $R_{\mathrm{MSE}} = a^2(1-\rho^2)$. *(Nota de rigor: caracterizamos a energia no ótimo $s_{\mathrm{MSE}}$; melhorar a otimização só aumenta a atenuação quando a inicialização parte de escalas acima de $s_{\mathrm{MSE}}$.)*
2. **Restauração de segundo momento não centrado (ER):** $s_{\mathrm{ER}} = \frac{a}{b}$ produz $R_{\mathrm{ER}} = 2a^2(1-\rho)$ e excesso absoluto $R_{\mathrm{ER}} - R_{\mathrm{MSE}} = a^2(1-\rho)^2$.
3. **Corolário 1 (Custo Relativo Exato e Limite Determinístico 2×):**
   $$
   \frac{R_{\mathrm{ER}} - R_{\mathrm{MSE}}}{R_{\mathrm{MSE}}} = \frac{1 - \rho}{1 + \rho},
   \qquad
   R_{\mathrm{MSE}} \le R_{\mathrm{ER}} = \frac{2}{1+\rho} R_{\mathrm{MSE}} \le 2 R_{\mathrm{MSE}}.
   $$
   *Exemplo concreto:* para $\rho = 0.90$, recuperamos um déficit energético de **19,0%** pagando apenas **5,26%** de aumento relativo no MSE local.
4. **Corolário 2 (Assintótica Angular):** Como $1 - \cos\theta = \frac{\theta^2}{2} + O(\theta^4)$, a ER elimina um déficit energético **quadrático no erro angular** ($1-\rho^2 = \sin^2\theta = O(\theta^2)$) pagando uma penalidade **de quarta ordem** no MSE local ($a^2(1-\cos\theta)^2 = O(\theta^4)$).

### 1.3. Proposição 2 (Sensibilidade Residual Quantitativa sob Normalização — Q19)
Para a normalização vetorial idealizada $v(c) = \frac{h + c F(h)}{\|h + c F(h)\|}$ aplicada à soma residual $u(c) = h + c F(h)$:
$$
v'(1) = \frac{(I - vv^\top) F(h)}{\|h + F(h)\|},
\qquad
\|v'(1)\| = \frac{\|F(h)\| \sin\phi}{\|h + F(h)\|},
$$
onde $\phi$ é o ângulo entre o ramo residual $F(h)$ e a soma $h + F(h)$.
- **Rigores explícitos:** A sensibilidade pode ser zero quando $F(h) \parallel h$ ($\sin\phi = 0$), e cresce com (i) magnitude $\|F(h)\|$, (ii) componente ortogonal $\sin\phi$, e (iii) cancelamento na soma $\|h+F(h)\|$. A análise separa explicitamente a normalização unitária idealizada da RMSNorm real ($\epsilon$ e ganhos aprendidos $\gamma$), e **não** pressupõe acumulação monotônica entre camadas (erros podem amplificar, cancelar ou atenuar — mediremos empiricamente).

### 1.4. Teorema 3 (Distorção Energética Direcional — Explicando a Inversão Hadamard e os Colapsos)
Seja $c_M = \sqrt{\frac{w^\top M w}{q^\top M q}}$ o fator de restauração obtido sob uma métrica substituta $M \succ 0$. A energia efetivamente realizada na geometria verdadeira $H$ satisfaz exatamente:
$$
\frac{\|c_M q\|_H^2}{\|w\|_H^2}
= \frac{w^\top M w / (w^\top H w)}{q^\top M q / (q^\top H q)}
\;\Longleftrightarrow\;
\log \frac{\|c_M q\|_H^2}{\|w\|_H^2} = d_M(w) - d_M(q),
\qquad
d_M(v) := \log\frac{v^\top M v}{v^\top H v}.
$$
- **Implicação central:** Um estimador $M$ não precisa aproximar $H$ globalmente com precisão para restaurar energia bem — basta que a distorção relativa seja parecida nas direções $w$ e $q$ ($d_M(w) \approx d_M(q)$). Por outro lado, se $m H \preceq M \preceq L H$ no subespaço relevante, então $\frac{m}{L} \le \frac{\|c_M q\|_H^2}{\|w\|_H^2} \le \frac{L}{m}$ (para $M=I$: $[\kappa(H)^{-1}, \kappa(H)]$), explicando como `euclid` e `diag_hcal` podem explodir em regimes com canais extremos correlacionados (`unrot`), e permanecer estáveis após requantização sob Hadamard.

### 1.5. Seleção de Shrinkage por Risco Energético Fora da Amostra (Corrigindo viés vs. variância)
Para $H_\alpha = (1-\alpha)H_c + \alpha \operatorname{diag}(H_c)$, NÃO selecionar $\alpha$ por mera estabilidade entre folds (pois um estimador enviesado constante $c \equiv 1$ tem variância zero!). Em vez disso, minimizar o **risco energético direcional fora da amostra** sobre $M$ folds disjuntos por documento:
$$
\mathcal{J}(\alpha) = \frac{1}{M n} \sum_{m=1}^{M} \sum_{i=1}^{n} \left[ \log \frac{\big(c_i^{(-m)}(\alpha)\big)^2 \, q_i^\top H^{(m)} q_i}{w_i^\top H^{(m)} w_i} \right]^2,
\qquad
\alpha^\star = \arg\min_{\alpha \in [0, 1]} \mathcal{J}(\alpha),
$$
equilibrando simultaneamente viés e variância da restauração de energia. *(Nota: quando os códigos foram construídos usando todos os folds, $\mathcal{J}(\alpha)$ mede o risco condicional para códigos fixos; avaliação externa independente permanece obrigatória.)*

---

## 2. Fase 2.5 — Controles Críticos de Falsificação (Prioridade Imediata após Fase 2)

Implementados integralmente em `ptq_icml/run_phase25_falsification.py` com checkpoints atômicos:

| ID | Experimento | Pergunta / Correção Resolvida |
|---|---|---|
| **P0.0** | **Reconciliação de Resultados Históricos** | Explicar variável-a-variável `15.881` (`diagnose_hadamard_paradox.py`) vs `16.029`/`16.295` (`phase2a_blockB`) — `post` vs `seq`, `H_c` vs `H_p`, `Q*ratio` vs `fold_scales` — e `33.956` (Fase 1A FP64 OBS) vs `39.970` (Fase 2A FP32 OBS) no `Qwen2.5-3B unrot gptq` |
| **P0.1** | **Avaliação em Ativações FP16 Congeladas (Q9 + Q8)** | Medir separadamente os erros **relativos** por camada $E_\ell^{\mathrm{fixed}}$ (entradas FP16 idênticas), $E_\ell^{\mathrm{self}}$ (entradas próprias) e $E_\ell^{\mathrm{teacher}}$ (desvio acumulado do professor) para `gptq`, `global_scale_qp`, `cd`, `ER_post`, `ER_seq` |
| **P0.2** | **Validação Empírica do Teorema 1 (Q16–Q18)** | Medir $(r_i, \rho_i)$, custo observado vs $(1-\rho_i)/(1+\rho_i)$, decomposição radial vs angular, e razão $\mathbb{E}[y]^2/\mathbb{E}[y^2]$ (2º momento vs variância centrada) por projeção e profundidade |
| **P0.3** | **Constante Global $c$ + Controles de Granularidade + ER Permutada (Q20)** | Sweep $c \in \{0.96, 0.98, 1.00, 1.01, 1.02, 1.04, 1.06\}$, escalar por tipo de projeção, escalar por matriz, e **ER com fatores $c_i$ permutados aleatoriamente entre canais da mesma matriz** |
| **P0.4** | **Contrafactual Ortogonal de 4 Condições (A/B/C/D)** | Verificar invariância numérica exata de `Full-H` e `Euclidean` sob rotação pura (A↔B, C↔D) vs mudança causada pela requantização pós-Hadamard (A→C) |
| **P0.5 + P0.7** | **Auditoria de Distorção Energética Direcional & Autópsia dos Colapsos** | Distribuição completa (mediana, P95, P99, P99.9, max, média $D_i^2$) de $D_i(M, H_{\text{val}}) = \log\frac{c_{M,i}^2 q_i^\top H_{\text{val}} q_i}{w_i^\top H_{\text{val}} w_i}$ e fatores $c_{M,i}$ por projeção e camada para todos os estimadores (`euclid`, `diag`, `h_cal`, `h_damped`, `scalar`, `shrinkage`) |
| **P0.6** | **Auditoria Independente do `t-Gate` (Condicional)** | Split estrito por documento (`A=Proposal / B=Gate / C=Audit`) e `mean_matched` pareado — executado apenas se o fatorial da Fase 2A justificar manter o `t-Gate` |
| **P1.2** | **Intervenção Residual Pura em FP16 (Q19)** | Escalar somente $F(h) \mapsto c F(h)$ ($c \in \{0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10\}$) vs pré-RMSNorm completo vs atenção-only vs MLP-only; medir NLL, KL, rotação pós-RMSNorm e $\frac{\|F(h)\|\sin\phi}{\|h+F(h)\|}$ |
| **P1.3** | **Shrinkage $H_\alpha$ com Risco Fora da Amostra $\mathcal{J}(\alpha)$** | Sweep em 5 pontos $\alpha \in \{0, 0.25, 0.50, 0.75, 1.0\}$ (4 escalares em códigos congelados) + seleção automática de $\alpha^\star$ via $\mathcal{J}(\alpha)$ em 8 folds disjuntos |
| **P1.4** | **Hessiana Pura vs Regularizada (Q21)** | Comparar `H_c` (pura) vs `H_p` (com damping) avaliados sob $H_{\text{val}}$ independente e NLL/KL |

---

## 3. Fases 3–5 e Disciplina de Modelos Reservados

- **Disciplina de modelos (evitando contaminação de desenvolvimento, Q25):**
  - **Desenvolvimento / Diagnóstico:** `Qwen2.5-3B` e `Llama-3.2-3B`.
  - **Transferência Exploratória (Fase 2B):** `Qwen2.5-7B` (classificado explicitamente como transferência exploratória caso usado para decisões).
  - **Modelos 100% Reservados para Confirmação Final (Fase 4 — NUNCA tocados durante desenvolvimento):** **`Llama-3.1-8B`** e **`Qwen2.5-14B`** (offload por camada em 32 GB), avaliados com hiperparâmetros congelados em 5 seeds + correção de Holm em $\Delta\mathrm{NLL}$ + 6 benchmarks `lm-eval` (ARC-Challenge, HellaSwag, WinoGrande, BoolQ, PIQA, MMLU).
- **Fase 3 (Mecanismo):** Jacobiana Gauss-Newton single-layer ($\delta y^\top J^\top F_z J \delta y$) em 4 profundidades (`o_proj`, `down_proj`) + curva de $N_{\text{cal}} \in \{16, 64, 128, 512\}$ + baseline `GPTQv2` (`arXiv:2504.02692`).
- **Fase 5 (Sistemas Reais):** Packing INT2 real (`16×2-bit` em `uint32`), escalas/zeros FP16 com ER absorvido (**zero operações extras de restauração na inferência**), kernel Triton fundido (unpack + dequant + GEMM) + benchmarks de decode/prefill/memória/Pareto.
