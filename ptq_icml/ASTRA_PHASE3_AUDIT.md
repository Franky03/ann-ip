# Parecer de Area Chair — ICML 2027

## 1. Veredito executivo

**Aprovo o encerramento científico da Fase 3. Aprovo o congelamento do método. Mantenho G13 bloqueado até a conclusão de uma pequena etapa de auditoria estatística e engenharia.**

Minha recomendação é preservar integralmente os dois modelos reservados durante essa etapa.

| Decisão | Veredito |
|---|---|
| Encerramento experimental da Fase 3 | 🟢 Aprovado |
| Congelamento de C-SUR, \(p=1,\delta=0\), All-7 | 🟢 Aprovado |
| Investigação adicional de expoentes | 🔴 Encerrar |
| Diagnóstico adicional de SwiGLU | 🟡 Um único experimento |
| Registro imediato do protocolo atual | 🔴 Bloqueado |
| Desenvolvimento do executor da Fase 4 | 🟢 Autorizado |
| Acesso a Llama-3.1-8B e Qwen2.5-14B | 🔴 Bloqueado até G13 |
| Desenvolvimento do kernel Triton em modelos de desenvolvimento | 🟢 Autorizado |
| Redação do artigo | 🟢 Começar imediatamente |

### Nota científica atual

| Dimensão | Nota |
|---|---:|
| Originalidade matemática | 5,5/10 |
| Originalidade experimental | 8,5/10 |
| Qualidade da fundamentação teórica | 8,0/10 |
| Profundidade das ablações | 9,0/10 |
| Evidência mecanística | 7,5/10 |
| Rigor estatístico atual | 6,0/10 |
| Reprodutibilidade atual | 6,5/10 |
| Relevância prática demonstrada | 7,0/10 |
| **Avaliação global atual** | **7/10 — Accept** |
| Potencial após confirmação e kernel convincente | **8/10 — Strong Accept** |

Essa é minha avaliação simulada como revisor, sem pretensão de prever decisões oficiais do ICML.

Minha posição mudou em relação à auditoria anterior. A contribuição experimental ficou substancialmente mais interessante com a descoberta de Gate/Up, a decomposição DC e os contraexemplos em que ER vence.

**O resultado mais valioso da Fase 3 é a caracterização das condições em que restaurar ganho funcional ajuda ou prejudica um LLM quantizado.**

---

# 2. Auditoria independente de G0–G12

Consegui localizar e inspecionar o [commit `0c4523d`](https://github.com/Franky03/ann-ip/commit/0c4523d4812d1511b490b5f17deb3a3e61d9e5c7) pelo GitHub após a falha do sandbox local e a rejeição automática das solicitações de leitura local. Examinei o protocolo, o blueprint, os scripts, os testes e os JSONs das Fases 2B e 3.

Também recalculei diferenças de NLL diretamente dos resultados salvos. Não executei os modelos nem alterei arquivos.

## 2.1. Resultado dos gates

| Gate | Resultado | Parecer |
|---|---|---|
| G0 — Baseline Llama | 🟢 PASS | Reconstrução canônica consistente |
| G1 — Auditoria estatística 2B | 🟢 PASS com ressalva | Reconciliei as 98 comparações |
| G2 — Identidades matemáticas | 🟢 PASS | Identidades corretas |
| G3 — Streaming | 🟡 PASS matemático | Benchmark de memória contaminado |
| G4 — Bias | 🟢 PASS | Contraexemplo unrotated especialmente relevante |
| G5 — Transferência | 🟡 PASS experimental | Faltam controles de interpretação e manifestos |
| G6 — Projeções | 🟢 PASS | Localização funcional convincente |
| G7 — Temperatura e ranking | 🟢 PASS | Explicação exclusivamente por temperatura rejeitada |
| G8 — Família de expoentes | 🟢 PASS | \(p=1\) defensável, sem otimalidade universal |
| G9 — Bitwidth | 🟢 PASS | Evidência forte de dependência da precisão |
| G10 — DC e NSR | 🟡 PASS experimental | Corrigir diagnóstico fora da amostra |
| G11 — Resultados negativos | 🟢 PASS | Preservados |
| G12 — Protocolo e manuscrito | 🟡 Parcial | Estrutura criada, registro ainda incompleto |
| G13 — Pré-registro verificável | 🔴 HOLD | Resolver antes de qualquer acesso reservado |

Não encontrei motivo para repetir integralmente as 286,6 minutos da Fase 3.

Encontrei, entretanto, problemas concretos que precisam entrar no próximo commit.

---

## 2.2. G1 — Resolvi a inconsistência da Fase 2B

Inspecionei o [executor da Fase 2B](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/run_phase2b_csur_transfer.py#L293-L307), a [implementação estatística](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/metrics.py#L217-L295) e os resultados salvos.

Os sete controles efetivamente comparados eram:

- `baseline_none`
- `global_c_1.05`
- `ER_hcal_p1.0`
- `ER_centered_var`
- `ER_diag_p1.0`
- `C_SUR_permuted`
- `C_SUR_scalar_mat`

Os expoentes \(p=0.5\) e \(p=1.5\) estavam fora dessas comparações.

Minha reconciliação numérica das 98 comparações encontrou:

| Verificação | Resultado |
|---|---:|
| Comparações auditadas | 98 |
| Direção favorável a C-SUR | 88/98 |
| Erro máximo na reconstrução da diferença de NLL | \(3,59\times10^{-16}\) |
| P-values no piso de resolução | 91/98 |
| Piso efetivo | \(1/5001\) |

A direção antiga era `NLL_controle - NLL_SUR`, positiva quando C-SUR vence. O bootstrap antigo era bilateral, não circular, com 5.000 reamostragens e blocos de quatro janelas.

Portanto, G1 está reconciliado, mas há resultados negativos importantes.

| Fase 2B, Had128 GPTQ, WT2 | Ganho de NLL de C-SUR | \(p_{\rm MBB}\) bilateral |
|---|---:|---:|
| Qwen-7B vs Global 1.05 | +0,000424 | 0,5205 |
| Qwen-3B vs Global 1.05 | +0,000838 | 0,4053 |
| Qwen-3B vs ER-cent | **−0,003068** | **0,0064** |
| Qwen-3B vs Scalar-Matrix | +0,000612 | 0,4571 |

Esses valores são exploratórios e precedem a correção FP64.

**A superioridade sobre Global e ER é precisamente a hipótese científica que permanece aberta para a Fase 4.**

---

## 2.3. G0 — Uma ressalva adicional sobre a reconstrução

O código atual reconstrói os pesos em FP64 corretamente.

Entretanto, a operação:

```python
h_id = apply_frozen_intervention(...)
assert h_id == base_hash
```

verifica o hash dos códigos inteiros de entrada. Ela é insuficiente para demonstrar identidade numérica dos pesos reconstruídos.

O próprio incidente que originou G0 demonstra por que isso importa.

Acrescentaria verificações independentes de:

```text
codes_sha256
scales_sha256
offsets_sha256
permutation_sha256
base_reconstructed_bf16_sha256
```

Para \(\gamma=1,\delta=0\), exigir também:

```python
assert torch.equal(W_base_bf16, W_identity_bf16)
```

Há ainda uma segunda questão de rastreabilidade. O [JSON da Fase 3](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/results/phase3_mechanism_results.json) registra:

```text
git_commit = 0b3360da99e1616f38a553920b418d322b1ffebe
git_dirty = true
```

Isso é compatível com código desenvolvido e posteriormente incorporado ao commit `0c4523d`. Contudo, o JSON sozinho não estabelece que o código executado corresponde exatamente ao commit publicado.

Para G13, exigir árvore limpa e hashes dos arquivos efetivamente executados.

---

# 3. As três bandeiras vermelhas científicas mais importantes

## 3.1. Qwen-3B GPTQ — ER realmente vence C-SUR em WT2

Recalculei diretamente do JSON da Fase 3.

| Métrica | Base | ER-cent | C-SUR | Melhor |
|---|---:|---:|---:|---|
| WT2 PPL | 16,5159 | **15,8351** | 15,9141 | ER |
| C4 PPL | 21,5527 | 20,6096 | **20,4547** | C-SUR |
| KL | 0,4527 | 0,4051 | **0,3932** | C-SUR |
| WT2 Top-1 | 44,43% | **44,89%** | 44,83% | ER |
| WT2 Teacher Agreement | 65,00% | **65,81%** | 65,45% | ER |
| C4 Teacher Agreement | 67,00% | **68,22%** | 68,19% | ER |

Na convenção confirmatória proposta:

\[
D=L_{\mathrm{SUR}}-L_{\mathrm{ER}}.
\]

Temos:

\[
D_{\mathrm{WT2}}=+0,0049762,
\]

\[
D_{\mathrm{C4}}=-0,0075415.
\]

É uma inversão real de ranking entre corpora.

### Minha interpretação

ER oferece um compromisso entre restauração de sinal e amplificação do resíduo.

Como

\[
\frac{\gamma_{\mathrm{SUR}}}{\gamma_{\mathrm{ER}}}
=\frac{1}{\rho},
\]

C-SUR sempre amplifica adicionalmente os canais válidos com \(\rho<1\).

Para \(\rho=0,9684\), a amplificação adicional é de aproximadamente 3,26%.

Essa pequena diferença pode ser funcionalmente relevante quando repetida em muitas projeções e camadas.

O desenvolvimento sugere que a intensidade ótima depende do corpus, da arquitetura, do quantizador e da distribuição dos resíduos.

**Não alteraria \(p=1\).** Alteraria a alegação científica.

A hipótese defensável é que a restauração de ganho unitário constitui uma intervenção estrutural, fechada e competitiva, cuja vantagem sobre a restauração de variância deve ser testada empiricamente.

---

## 3.2. Por que calibrar em WT2 piorou o próprio WT2?

Há um detalhe particularmente importante na implementação da transferência.

O GPTQ/QP continua calibrado em C4. Apenas os momentos que determinam \(\gamma\) são recalibrados em WT2.

Isso é metodologicamente correto para isolar a transferência da intervenção.

Os resultados completos da célula B são mais informativos do que a comparação isolada de C-SUR.

| Calibração dos ganhos | Método | WT2 PPL | C4 PPL |
|---|---|---:|---:|
| C4 | ER | 15,909 | 20,638 |
| C4 | C-SUR | 15,907 | **20,430** |
| WT2 | ER | **15,781** | 20,687 |
| WT2 | C-SUR | 16,256 | 20,818 |

Observe que **ER calibrado em WT2 é o melhor desses quatro métodos em WT2**.

Portanto, uma explicação baseada simplesmente em menor qualidade dos dados de calibração WT2 seria insuficiente.

A identidade relevante é:

\[
a_{S\rightarrow T,j}
=
\gamma_{S,j}\frac{C_{T,j}}{A_{T,j}}
=
\frac{\gamma_{S,j}}{\gamma_{T,j}}.
\]

Quando calibramos em WT2, impomos ganho unitário na amostra WT2 de calibração. Essa restrição local pode ser excessiva para a função de perda global.

Três hipóteses permanecem plausíveis:

1. A calibração C4 fornece uma regularização incidental da intensidade dos ganhos.
2. A estimação em WT2 apresenta maior variabilidade nos canais funcionalmente importantes.
3. A distribuição de erros produzida pelos códigos otimizados em C4 favorece determinados ganhos transferidos.

O experimento atual não identifica qual delas domina.

### Controle barato que eu acrescentaria

Com os momentos já calculáveis no desenvolvimento, registrar por camada e projeção:

\[
r_j=\log\gamma_{\mathrm{WT2},j}
-\log\gamma_{\mathrm{C4},j}.
\]

Reportar:

- mediana assinada;
- média ponderada por \(A_j\);
- quantis extremos;
- resultados separados para Gate/Up;
- dispersão split-half dentro de WT2 e dentro de C4.

O código atual calcula o controle split-half apenas em C4.

Esse diagnóstico dispensa uma nova busca de hiperparâmetros.

---

## 3.3. A maior ressalva do diagnóstico DC

Encontrei no [código do diagnóstico](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/run_phase3_mechanism.py#L727-L770) uma questão que eu corrigiria antes de escrever a seção mecanística.

A função:

```python
_compute_dc_nsr_diagnostics(frozen_state, "mom_val")
```

recalcula \(\gamma\) e \(\delta\) usando os próprios momentos de validação.

Consequentemente, o erro DC após bias pode ser praticamente zero por construção.

Isso não demonstra que o bias estimado na calibração elimina o erro DC em dados independentes.

### Correção obrigatória

Separar explicitamente a origem dos parâmetros e a origem da avaliação.

```python
def diagnostics(
    frozen_state,
    fit_key="mom_c4",
    eval_key="mom_val",
):
    ...
```

Calcular:

\[
\gamma_j=\frac{A_{j,\mathrm{cal}}}{C_{j,\mathrm{cal}}},
\]

\[
\delta_j=
\mu_{y,j,\mathrm{cal}}
-\gamma_j\mu_{z,j,\mathrm{cal}},
\]

e avaliar:

\[
R_{\mathrm{DC,val}}
=
\left(
\gamma_j\mu_{z,j,\mathrm{val}}
+\delta_j
-\mu_{y,j,\mathrm{val}}
\right)^2.
\]

Fazer isso para ER e C-SUR.

Preservar o diagnóstico existente, identificado como `oracle_refit_on_eval`, exclusivamente para esclarecer o limite ótimo local.

As avaliações end-to-end de PPL existentes continuam informativas, pois ali os ganhos e os biases foram efetivamente ajustados na calibração.

### Outro resultado que merece atenção

Encontrei estes valores no JSON:

| Modelo | Rotação | \(f_{\rm DC}\) Base | \(f_{\rm DC}\) C-SUR | Aumento relativo de \(R_{\rm DC}\) |
|---|---|---:|---:|---:|
| Qwen-3B | Had128 | 0,0077 | 0,1388 | +2.117% |
| Qwen-3B | Unrot | 0,0970 | 0,4910 | +861% |
| Qwen-7B | Had128 | 0,0054 | 0,1239 | +2.671% |
| Qwen-7B | Unrot | 0,0443 | 0,1393 | +269% |
| Llama-3B | Had128 | 0,0379 | 0,0448 | +26% |

Os maiores aumentos percentuais de erro DC aparecem justamente em duas células bem-sucedidas.

Isso ocorre, em parte, porque o denominador inicial é muito pequeno.

Portanto:

> A magnitude relativa do crescimento de DC, isoladamente, não constitui um preditor confiável de falha funcional.

A explicação precisa considerar magnitude absoluta, concentração por canal, NSR, tipo de projeção e propagação downstream.

Também ajustaria o controle aleatório de desativação para reproduzir exatamente a quantidade de canais selecionados por camada e projeção em cada intervenção dirigida. Atualmente os extremos são escolhidos globalmente, enquanto o controle aleatório desativa aproximadamente 1% de cada módulo.

---

# 4. Descoberta principal I — SwiGLU e atenuação multiplicativa

Considero essa a descoberta mecanística mais interessante da Fase 3.

## 4.1. O efeito é realmente grande

Recalculei a fração de recuperação usando NLL.

\[
F_{\mathrm{GateUp}}
=
\frac{L_{\mathrm{Base}}-L_{\mathrm{GateUp}}}
{L_{\mathrm{Base}}-L_{\mathrm{All}}}.
\]

| Modelo Had128 | WT2 | C4 |
|---|---:|---:|
| Qwen-3B QP | **110,0%** | **105,2%** |
| Llama-3B GPTQ | **79,9%** | **71,8%** |

Esse resultado sustenta uma alegação específica de concentração do benefício funcional nas projeções Gate/Up.

A evidência atual envolve duas configurações Had128. Ainda seria prematuro declarar uma propriedade universal de arquiteturas SwiGLU.

## 4.2. Explicação matemática correta

Considere:

\[
g=W_gx,\qquad u=W_ux,
\]

\[
h=\operatorname{SiLU}(g)\odot u.
\]

Uma aproximação simplificada da quantização é:

\[
\hat g=a_g g+\varepsilon_g,
\qquad
\hat u=a_u u+\varepsilon_u.
\]

Aqui estou omitindo os deslocamentos de média para isolar a hipótese multiplicativa.

Então:

\[
\hat h=
\operatorname{SiLU}(a_g g+\varepsilon_g)
\odot(a_u u+\varepsilon_u).
\]

Na região positiva aproximadamente linear da SiLU e desprezando resíduos:

\[
\hat h\approx a_g a_u h.
\]

Se ambos os ganhos forem 0,944:

\[
a_ga_u\approx0,891.
\]

Uma atenuação individual de 5,6% pode produzir aproximadamente 10,9% de atenuação no produto.

Essa é uma aproximação local. A SiLU não é positivamente homogênea, e os resíduos dos dois ramos podem ser dependentes.

Uma aproximação de primeira ordem mais geral é:

\[
\Delta h
\approx
u\,\operatorname{SiLU}'(g)\Delta g
+
\operatorname{SiLU}(g)\Delta u.
\]

Isso fornece uma hipótese falsificável sobre a sensibilidade combinada dos dois ramos.

### Cuidado com a novidade

[Song et al., 2026](https://arxiv.org/abs/2612.43177) já investigam apagamento de sinal e a concentração do dano em MLPs com gating. [Tepper et al., 2026](https://arxiv.org/abs/2612.17676) estudam uma família próxima de ganhos com códigos congelados.

A contribuição distintiva deste trabalho precisa enfatizar:

- quantização weight-only INT2;
- correção específica por canal de saída;
- códigos GPTQ congelados;
- localização por intervenções nas projeções;
- comportamento do produto SwiGLU;
- condições de falha associadas a DC e NSR.

---

## 4.3. O único experimento mecanístico extra que aprovo

### D11 — SwiGLU product-gain diagnostic

Executar exclusivamente em:

- Qwen2.5-3B Had128 QP;
- Llama-3.2-3B Had128 GPTQ.

Manter os códigos, calibração e ganhos já definidos.

| Variante | Gate | Up |
|---|---|---|
| Base | Original | Original |
| Gate-only | C-SUR | Original |
| Up-only | Original | C-SUR |
| Gate+Up | C-SUR | C-SUR |

Base e Gate+Up já existem. São apenas **quatro novas avaliações end-to-end** considerando os dois modelos.

Em paralelo, nas ativações compartilhadas do professor, medir:

\[
h_{\mathrm{fp}}=\operatorname{SiLU}(g)\odot u,
\]

\[
h_v=\operatorname{SiLU}(g_v)\odot u_v.
\]

Calcular diretamente o ganho funcional do produto:

\[
a_{h,j}^{(v)}
=
\frac{
\operatorname{Cov}(h_{\mathrm{fp},j},h_{v,j})
}{
\operatorname{Var}(h_{\mathrm{fp},j})
}.
\]

Reportar a distribuição por camada, juntamente com a energia residual e a diferença em relação à aproximação \(a_ga_u\).

Calcular ainda:

\[
J_{GU}
=
I_{\mathrm{GateUp}}
-I_{\mathrm{Gate}}
-I_{\mathrm{Up}},
\]

onde:

\[
I_v=L_{\mathrm{Base}}-L_v.
\]

### Por que isso é decisivo?

O \(J\) atual mede interação agregada entre quatro grupos de projeções. Ele não identifica especificamente a interação interna entre Gate e Up.

Esse novo diagnóstico permite distinguir três explicações:

- contribuição predominantemente de Gate;
- contribuição predominantemente de Up;
- recuperação conjunta do produto não linear.

Mesmo se \(J_{GU}\leq0\), o experimento permanece cientificamente útil.

**Após D11, encerrar a exploração mecanística.**

Não adicionaria Gate-only ou Gate+Up à família confirmatória.

---

# 5. Descoberta principal II — ER+bias e a fronteira unrotated

A segunda descoberta merece uma seção própria no artigo.

## 5.1. A decomposição unifica os resultados

Para cada canal:

\[
R(\gamma,\delta)
=
\underbrace{A-2\gamma C+\gamma^2B}_{R_{\mathrm{cent}}}
+
\underbrace{(\gamma\mu_z+\delta-\mu_y)^2}_{R_{\mathrm{DC}}}.
\]

O bias ótimo para um ganho fixo é:

\[
\delta^\star=\mu_y-\gamma\mu_z.
\]

A tabela conceitual central do artigo deveria ser:

| Método | Ganho funcional | Custo centrado relativo ao mínimo | Correção DC |
|---|---:|---:|---|
| MSE-cent | \(\rho^2\) | \(1\) | Não |
| ER-cent | \(\rho\) | \(2/(1+\rho)\) | Não |
| C-SUR | \(1\) | \(1/\rho^2\) | Não |
| ER+bias | \(\rho\) | \(2/(1+\rho)\) | Sim, na calibração |
| C-SUR+bias | \(1\) | \(1/\rho^2\) | Sim, na calibração |

Para canais com correlação reduzida, o custo adicional de C-SUR pode ser considerável.

| \(\rho\) | \(R_{\rm SUR}/R_{\rm MSE}\) | \(R_{\rm ER}/R_{\rm MSE}\) |
|---:|---:|---:|
| 0,99 | 1,020 | 1,005 |
| 0,95 | 1,108 | 1,026 |
| 0,90 | 1,235 | 1,053 |
| 0,80 | 1,563 | 1,111 |
| 0,70 | 2,041 | 1,176 |

ER+bias oferece uma possibilidade natural de corrigir deslocamentos de média preservando um ganho mais conservador.

## 5.2. O resultado empírico é forte

| Modelo Unrot QP | Base WT2 | C-SUR WT2 | ER+bias WT2 | Redução vs Base |
|---|---:|---:|---:|---:|
| Qwen-3B | 26,082 | 27,018 | **22,384** | **14,2%** |
| Qwen-7B | 19,673 | 20,945 | **18,188** | **7,6%** |

| Modelo Unrot QP | Base C4 | C-SUR C4 | ER+bias C4 | Redução vs Base |
|---|---:|---:|---:|---:|
| Qwen-3B | 26,808 | 26,003 | **24,532** | **8,5%** |
| Qwen-7B | 21,735 | 21,378 | **20,660** | **4,9%** |

Essa reprodução em duas escalas é valiosa.

Minha recomendação é apresentar ER+bias como **uma alternativa exploratória para o regime sem rotação**, derivada da mesma decomposição de risco.

Não promoveria essa alternativa a um algoritmo adaptativo nesta submissão.

Uma regra que escolhesse automaticamente ER+bias ou C-SUR a partir de um limiar de DC exigiria desenvolvimento adicional e validação independente.

Também evitaria a afirmação universal de que bias prejudica Had128. Em Qwen-7B Had128, por exemplo, C-SUR+bias melhora ligeiramente C4 e KL, enquanto piora WT2.

A escolha de \(\delta=0\) continua defensável por simplicidade, ausência de parâmetros aditivos extras e comportamento agregado no desenvolvimento.

---

# 6. G13 — Decisão final sobre o protocolo

## 6.1. Congelar definitivamente a intervenção

**Sim, manter C-SUR \(p=1,\delta=0\), aplicado às sete projeções.**

| Parâmetro | Decisão congelada |
|---|---|
| Expoente | \(p=1\) |
| Bias adicional | \(\delta=0\) |
| Projeções | Q, K, V, O, Gate, Up, Down |
| Rotação | Hadamard-128 |
| Quantizador | Strong GPTQ |
| Bits | 2 |
| Group size | 128 |
| GPTQ block size | 128 |
| Actorder | True |
| Damping relativo | 0,01 |
| MSE clipping | Grade existente de 24 pontos |
| Ganhos | Específicos por canal |
| Referência | Ativações compartilhadas do professor BF16 |
| Acumuladores | FP64 |
| Clipping de \(\gamma\) | Nenhum |
| Temperatura primária | 1 |
| Bias nativo | Preservado sem multiplicação |

Excluir da confirmação primária:

- \(p=0.75\);
- Gate+Up-only;
- ER+bias;
- C-SUR+bias;
- desativação seletiva de canais;
- escolha de escala por validação.

O incentivo para escolher \(p=0.75\) agora é precisamente o motivo para preservar \(p=1\).

---

## 6.2. Edições exatas em `CONFIRMATORY_PROTOCOL.md`

O [protocolo atual](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/CONFIRMATORY_PROTOCOL.md) contém uma ambiguidade inaceitável:

> seed-averaged / canonical seed `101` pre-specified before sign-off

Remover integralmente essa alternativa.

Minha proposta é substituir as seções 5 e 6 pelo conteúdo abaixo, mantendo o documento em inglês.

### Substituição da seção 5

```markdown
## 5. Calibration Replicates and Primary Estimand

The registered calibration seeds are [101, 202, 303, 404, 505].

For every reserved model and calibration seed, Strong GPTQ
is independently recomputed using the registered calibration
sample. All four interventions share the same frozen integer
codes, group assignments, permutations, original scales,
original offsets and native biases within that model-seed pair.

Calibration samples are generated using the frozen sampling
algorithm. Document IDs, sample order, token counts and hashes
are recorded. Any overlap across calibration replicates is
reported. Calibration and evaluation documents are disjoint.

Evaluation windows are identical across all calibration seeds
and interventions within each model-corpus pair.

Let S[m,d,s,v,i] denote the summed negative log-likelihood
over the valid target tokens of evaluation window i, and let
N[m,d,i] denote its valid target-token count.

For control c, define

D[m,d,c,s] =
    sum_i (S[m,d,s,SUR,i] - S[m,d,s,c,i])
    / sum_i N[m,d,i].

The primary estimand is the equally weighted average over
the five registered calibration replicates

Dbar[m,d,c] = mean_s D[m,d,c,s].

Negative values favor C-SUR.

No individual calibration seed is designated as the primary
seed. No seed may be removed, substituted or selected based
on observed performance.

The primary inference is conditional on the five registered
calibration replicates. Calibration variability is reported
separately for each contrast through all five estimates,
their sample standard deviation, minimum, maximum and the
number of strictly negative estimates.

No population-level inference over calibration randomness
or model architectures is claimed.
```

### Substituição da seção 6

```markdown
## 6. Primary Statistical Analysis and Decision Rules

The primary family contains exactly 12 one-sided hypotheses.

2 reserved models × 2 evaluation corpora × 3 controls.

The controls are Base, Global-1.05 and ER-cent.

For every contrast:

H0: Dbar >= 0
H1: Dbar < 0

For each model-corpus pair, perform a paired circular
moving-block bootstrap over ordered evaluation windows.

Bootstrap replicates: 49,999
Generator: NumPy PCG64
Master seed: 271828
Block length: 8 consecutive evaluation windows
Sampling unit: evaluation window
Confidence intervals: marginal 95% basic bootstrap intervals

For each bootstrap replicate, sample ceil(n/8) starting
indices uniformly with replacement from {0,...,n-1}.
Expand each starting index into eight consecutive indices
with circular wraparound and truncate the concatenation to n.

Use the same sampled indices for all five calibration seeds,
all four interventions and all three contrasts within the
model-corpus pair.

Recompute each token-weighted contrast on the resampled
windows and average over the same five calibration seeds.

Let Dbar_b_star denote this bootstrap estimate.

The one-sided null-centered bootstrap p-value is

p = (1 + count(Dbar_b_star - Dbar <= Dbar)) / 50000.

Apply Holm-Bonferroni correction once across the 12
primary p-values at family-wise alpha = 0.05.

Do not perform separate confirmatory hypothesis tests for
the five calibration seeds.

A contrast is statistically supported if Dbar < 0 and its
Holm-adjusted p-value is at most 0.05.

A contrast is directionally consistent if all five
individual calibration-seed differences are strictly negative.

Full confirmation requires all 12 contrasts to be statistically
supported and directionally consistent.

Partial confirmation requires at least one statistically
supported contrast without satisfying full confirmation.

If no contrast is statistically supported, the primary
confirmatory claim is unsupported.

All 12 contrasts and all 60 seed-level differences must be
reported regardless of outcome.

All confidence intervals are marginal and are not interpreted
as simultaneous confidence intervals.

All additional metrics and sensitivity analyses are descriptive.
```

A proposta de bloco de oito janelas vem do blueprint. Sua adequação ainda precisa ser documentada em desenvolvimento antes da assinatura.

---

## 6.3. Como interagem os 12 contrastes e as cinco sementes

Este é o desenho definitivo.

```text
2 modelos
  × 5 sementes
  × 4 intervenções
  × 2 corpora
  = 80 avaliações modelo-semente-método-corpus

2 modelos
  × 5 sementes
  × 3 controles
  × 2 corpora
  = 60 diferenças individuais

2 modelos
  × 3 controles
  × 2 corpora
  = 12 estimativas médias

12 estimativas médias
  → 12 p-values
  → uma única correção Holm
```

Não realizar:

- 60 testes confirmatórios separados;
- votação entre sementes;
- média de p-values;
- seleção da melhor semente;
- concatenação das cinco avaliações como se fossem cinco corpora independentes;
- escolha retrospectiva entre bootstrap por semente e bootstrap agregado.

### Implementação estatística de referência

```python
import numpy as np

def paired_circular_mbb(
    loss_sums_sur,
    loss_sums_control,
    valid_tokens,
    *,
    block=8,
    B=49_999,
    seed=271828,
):
    sur = np.asarray(loss_sums_sur, dtype=np.float64)
    ctl = np.asarray(loss_sums_control, dtype=np.float64)
    n_tok = np.asarray(valid_tokens, dtype=np.float64)

    if sur.shape != ctl.shape or sur.ndim != 2:
        raise ValueError("Expected paired [seed, window] arrays")

    n_seeds, n = sur.shape

    if n_seeds != 5 or n_tok.shape != (n,):
        raise ValueError("Invalid registered design")

    if n < block or np.any(n_tok <= 0):
        raise ValueError("Insufficient evaluation windows")

    if not all(np.isfinite(x).all() for x in (sur, ctl, n_tok)):
        raise ValueError("Non-finite evaluation data")

    delta = sur - ctl
    d_seed = delta.sum(axis=1) / n_tok.sum()
    observed = d_seed.mean()

    # Mean paired loss sum across calibration replicates.
    d_window = delta.mean(axis=0)

    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty(B, dtype=np.float64)

    n_blocks = (n + block - 1) // block
    offsets = np.arange(block)

    for start in range(0, B, 256):
        stop = min(B, start + 256)

        starts = rng.integers(
            0, n, size=(stop - start, n_blocks)
        )

        idx = (
            starts[:, :, None] + offsets[None, None, :]
        ) % n

        idx = idx.reshape(stop - start, -1)[:, :n]

        boot[start:stop] = (
            d_window[idx].sum(axis=1)
            / n_tok[idx].sum(axis=1)
        )

    centered = boot - observed
    extreme = int(np.count_nonzero(centered <= observed))
    p = (extreme + 1) / (B + 1)

    q025, q975 = np.quantile(centered, [0.025, 0.975])

    return {
        "D": float(observed),
        "seed_differences": d_seed.tolist(),
        "calibration_sd": float(d_seed.std(ddof=1)),
        "negative_seeds": int((d_seed < 0).sum()),
        "ci95_basic": [
            float(observed - q975),
            float(observed - q025),
        ],
        "extreme_count": extreme,
        "p_raw": float(p),
    }


def holm12(pvalues):
    p = np.asarray(pvalues, dtype=np.float64)

    if p.shape != (12,) or not np.isfinite(p).all():
        raise ValueError("Exactly 12 finite p-values required")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid p-value")

    order = np.argsort(p, kind="stable")
    ordered = p[order]

    adjusted = np.minimum(
        1.0,
        np.maximum.accumulate(
            ordered * np.arange(12, 0, -1)
        ),
    )

    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result
```

Esse código é uma proposta de implementação para o novo executor. Ainda precisa ser testado em desenvolvimento.

O menor p-value possível será:

\[
p_{\min}=0,00002.
\]

O menor limiar de Holm será:

\[
\frac{0,05}{12}=0,0041667.
\]

A resolução de Monte Carlo é adequada. Isso não garante que a aproximação bootstrap tenha boa calibração com poucos blocos efetivos.

### Limitação estatística que deve aparecer no artigo

O teste mede a incerteza associada ao texto de avaliação, condicionado às cinco calibrações registradas.

Se o objetivo fosse demonstrar superioridade sobre uma população arbitrária de amostras de calibração, cinco sementes seriam insuficientes para uma conclusão robusta com esse nível de multiplicidade.

Essa limitação precisa ser explicitamente reconhecida.

---

# 7. Outras alterações obrigatórias do protocolo

## 7.1. Dados, contexto e separação

Há uma divergência entre o blueprint e a execução da Fase 3.

| Configuração | Fase 3 executada | Blueprint confirmatório |
|---|---:|---:|
| Calibração | 128 × 512 | 128 × 2.048 |
| Avaliação WT2 | Janelas de 1.024 | Integral |
| Avaliação C4 | 128 × 1.024 | 256 × 2.048 |

Minha recomendação conservadora para preservar comparabilidade é registrar:

| Conjunto | Configuração |
|---|---|
| Calibração | 128 × 512 tokens C4 por semente |
| WT2 | Todas as janelas completas de 1.024 tokens |
| C4 | 256 × 1.024 tokens, em documentos reservados |
| Validação auxiliar | 64 × 512 tokens, separada |
| Contexto | Reiniciado por janela |
| Primeiro token | Excluído da perda |
| BOS/EOS | Política explícita e congelada |
| Máscara | Causal |
| Temperatura | 1 |

A escolha de 512/1.024 é uma recomendação minha para evitar introduzir uma mudança adicional de regime na confirmação. Um estudo de contexto longo pode ficar como análise secundária.

### Atenção ao carregador C4

O [carregador atual](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/data.py#L161-L195) utiliza:

```python
train_skip = (seed % 7) * 150
```

e constrói pools de tokens potencialmente sobrepostos.

Isso não garante amostras documentais disjuntas entre as cinco sementes. Tampouco constitui um manifesto verificável de documentos.

Eu substituiria esse mecanismo por amostragem reproduzível baseada em IDs documentais e um pool de calibração previamente congelado.

Se desejarem independência por desenho, utilizem cinco amostragens independentes do mesmo pool, registrando sobreposições. Se preferirem cinco subconjuntos documentalmente disjuntos, registrem o particionamento sem reposição e descrevam corretamente a dependência induzida.

Também reservaria documentos C4 ainda não utilizados pela Fase 3. WT2 já foi amplamente examinado durante o desenvolvimento, de modo que a confirmação mede principalmente generalização entre modelos.

## 7.2. Política numérica

O protocolo precisa declarar inequivocamente:

```text
Teacher weights: BF16
Teacher forward: BF16
Quantized forward: BF16
Paired linear outputs: BF16
Streaming accumulators: FP64
Gain construction: FP64
Canonical weight reconstruction: FP64
Final reconstructed weights: BF16
Logits for NLL and KL: FP32
Stored NLL sums and statistical analysis: FP64
TF32: disabled
Evaluation temperature: 1
```

O código atual carrega o professor em BF16. Portanto, corrigir todas as referências a `FP16 teacher` no protocolo, nas figuras e no artigo.

Congelar ainda a ordem de reconstrução:

\[
Q'_{p,jg}
=
(\gamma_j Z_{jg})
+
(\gamma_j S_{jg})Q_{i,jg}.
\]

Aplicar a permutação inversa e a transformação Hadamard em FP64 antes do cast final.

Essa ordem importa devido à experiência de G0.

## 7.3. Falhas e retomadas

Acrescentar uma seção explícita:

```markdown
## Failures, Resumption and Blinding

One deterministic resumption is permitted for an external
interruption or I/O failure, using identical frozen artifacts
and execution settings.

Numerical integrity failures, non-finite outputs, hash
mismatches and out-of-memory errors are recorded as technical
failures. No performance-dependent execution change is allowed.

Incomplete contrasts cannot support confirmation.
For multiplicity accounting, untestable primary contrasts
receive p=1 and are identified as missing technical outcomes.

All attempts and failures are retained.

No substitution of models, calibration seeds, controls,
evaluation documents or numerical policies is permitted.

Primary outcome metrics remain concealed until the complete
registered matrix has finished or a terminal technical
failure has been recorded.
```

Distinguir sempre falha técnica de ausência de efeito científico.

---

# 8. Receita de memória para Qwen2.5-14B em uma RTX 5090

## 8.1. Descoberta crítica sobre os 7,6 GB

O benchmark atual mistura streaming com a construção da referência quadrática.

Na [implementação das linhas 424–478](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/run_phase3_mechanism.py#L424-L478), o pico é registrado depois de alocar:

```python
sig_x_acc = {
    n: torch.zeros(
        (m.in_features, m.in_features),
        device=dev,
        dtype=torch.float64,
    )
    for n, m in all_mods
}
```

Isso inclui simultaneamente as matrizes de referência das sete projeções nas camadas selecionadas.

O mesmo trecho também mantém:

- acumuladores completos;
- acumuladores das duas metades;
- ativações intermediárias;
- matrizes \(X^\top X\);
- temporários FP32 e FP64.

**Os 7.599 MiB reportados não representam o pico isolado do estimador streaming.**

O tempo também inclui parte do custo de computação das referências, e a medição não possui sincronização CUDA explícita nas duas extremidades.

A [documentação CUDA do PyTorch](https://docs.pytorch.org/docs/stable/notes/cuda.html) descreve o caráter assíncrono dessas operações.

### Correção do benchmark

Separar três execuções:

| Modo | Finalidade |
|---|---|
| `stream_only` | Tempo e pico real da calibração |
| `sigma_reference` | Custo da referência quadrática |
| `strict_equivalence` | Comparação matemática FP64 |

No modo de produção:

```python
collect_sigma_bench = False
collect_wt2_moments = False
collect_val_moments = False
split_halves = False
```

Manter apenas o acumulador necessário à intervenção.

Usar:

```python
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

baseline = torch.cuda.memory_allocated()
start = time.perf_counter()

run_streaming_pass()

torch.cuda.synchronize()

elapsed = time.perf_counter() - start
peak = torch.cuda.max_memory_allocated()

extra = peak - baseline
```

Registrar também `max_memory_reserved` e a memória livre mínima observada no dispositivo.

A redução de 1.756× é defensável como razão teórica entre estados persistentes agregados nas representações comparadas. Ela não pode ser apresentada como redução medida do pico total de VRAM.

---

## 8.2. Arquitetura obrigatória do executor

Eu não usaria o executor atual diretamente no 14B.

Ele contém chamadas a `model.to(dev)` em avaliação, coleta do professor e cálculo de KL. Essas chamadas podem consumir praticamente toda a GPU com os pesos.

A arquitetura adequada é:

```text
CPU / NVMe
 ├── Pesos BF16 originais
 ├── Códigos inteiros congelados
 ├── Scales + offsets + permutações
 ├── Hidden states BF16
 ├── Acumuladores finalizados
 └── Checkpoints atômicos

RTX 5090
 ├── Uma camada decoder
 ├── Uma projeção em processamento
 ├── Microbatch de ativações
 ├── Buffers temporários
 └── Acumulador streaming correspondente
```

### Configuração que congelaria

```yaml
execution:
  device: cuda:0
  model_residency: cpu
  gpu_decoder_layers: 1
  gpu_active_quantization_projections: 1

  calibration_batch_size: 1
  evaluation_batch_size: 1

  calibration_sequence_length: 512
  evaluation_sequence_length: 1024

  streaming_token_chunk: 128
  reconstruction_row_chunk: 256
  logits_token_chunk: 64

  use_cache: false
  output_hidden_states: false
  output_attentions: false

  teacher_dtype: bfloat16
  weight_dtype: bfloat16
  moment_dtype: float64
  reconstruction_dtype: float64
  logits_dtype: float32

  collect_sigma_reference: false
  collect_split_halves: false
  collect_validation_moments: false

  tf32: false
```

São parâmetros propostos para validação em desenvolvimento antes do registro.

---

## 8.3. Como manter o streaming abaixo de 2 GiB adicionais

O estado persistente é:

\[
M_{\mathrm{state}}=40d_{\mathrm{out}}\text{ bytes}.
\]

O pico temporário depende também do número de tokens materializados simultaneamente.

Como teste sintético conservador, utilizar \(d_{\mathrm{out}}=20.480\).

| Alocação | Memória |
|---|---:|
| Cinco vetores FP64 | 0,78 MiB |
| 128 × 20.480 BF16 | 5 MiB |
| 128 × 20.480 FP64 | 20 MiB |
| Cinco buffers equivalentes em FP64 | 100 MiB |
| Uma matriz quadrática FP64 de dimensão 20.480 | **3,125 GiB** |

A implementação deve particionar os tokens **antes** da materialização dos dois resultados das projeções.

```python
@torch.no_grad()
def update_streaming_tiled(
    x,
    W_fp,
    W_q,
    accumulator,
    token_chunk=128,
):
    x = x.reshape(-1, x.shape[-1])

    for x_block in x.split(token_chunk, dim=0):
        y = F.linear(x_block, W_fp, bias=None)
        z = F.linear(x_block, W_q, bias=None)

        accumulator.update(y, z)

        del y, z
```

Para uma redução adicional, reutilizar os buffers centralizados em FP64.

Eliminar cópias simultâneas de `orig_weights`, `Q_bf16` e pesos já residentes sempre que forem redundantes.

### Critério de aprovação

Antes de acessar o 14B:

1. Demonstrar streaming isolado abaixo de 2 GiB adicionais no Qwen-7B.
2. Demonstrar o mesmo em uma camada sintética de dimensões conservadoras.
3. Medir o pico total do processo separadamente.
4. Verificar equivalência numérica do caminho particionado.

O orçamento inferior a 2 GiB parece perfeitamente plausível para o estimador. Ainda não existe medição que o garanta no modelo reservado.

---

## 8.4. O verdadeiro risco de OOM — Strong GPTQ

Este é o ponto de engenharia mais urgente.

C-SUR elimina a necessidade de materializar \(\Sigma\) para estimar os ganhos. O GPTQ continua dependendo de uma Hessiana de dimensão quadrática.

Inspecionei [Strong GPTQ](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/quant_ops.py#L112-L223) e [collect_stage_stats](https://github.com/Franky03/ann-ip/blob/0c4523d/ptq_icml/phase2_engine.py#L743-L816).

O caminho atual pode manter simultaneamente:

```text
H_raw
H
H_p
L
Hinv
Hinv_chol
torch.eye(...)
H_val
temporários da transformação Hadamard
```

Além disso, `collect_stage_stats` aloca `H_v` mesmo quando a Fase 3 fornece uma validação fictícia para executar o GPTQ.

### Alterações obrigatórias

1. Criar `collect_gptq_hessian_only`.
2. Remover `H_val`, folds e estatísticas desnecessárias.
3. Compartilhar a Hessiana entre Q/K/V e entre Gate/Up quando as entradas forem idênticas.
4. Processar uma projeção por vez.
5. Liberar referências temporárias antes da fatoração seguinte.
6. Remover a construção explícita de uma matriz identidade para adicionar jitter.
7. Executar reconstruções em blocos de linhas.
8. Transferir imediatamente códigos e metadados finalizados para CPU.
9. Separar erros de CUDA OOM de falhas numéricas de Cholesky.

A última alteração é importante porque o código atual captura `RuntimeError` genericamente durante as tentativas de fatoração.

Se a implementação GPU continuar excedendo o orçamento em testes sintéticos, utilizar uma fatoração FP64 em CPU para o estágio problemático, validada e congelada antes do registro.

Não introduzir essa alternativa depois de observar resultados reservados.

---

## 8.5. Avaliação segura em memória

Utilizar sempre execução layer-wise para 8B e 14B.

```text
1. Embeddings → hidden states na CPU
2. Carregar uma camada na GPU
3. Executar todas as janelas em microbatches
4. Escrever os hidden states resultantes na CPU
5. Descarregar a camada
6. Repetir até o último decoder
7. Aplicar RMSNorm e lm_head em blocos
8. Acumular NLL, Top-1 e agreement
9. Descartar logits imediatamente
```

Para KL, salvar os hidden states finais do professor e reconstruir os logits do professor e do estudante em blocos pequenos.

Isso evita manter o tensor completo de log-probabilidades do professor em memória.

Acrescentar um teste de equivalência entre o executor layer-wise e o forward padrão dos modelos de desenvolvimento, incluindo verificação de causalidade por perturbação de tokens futuros.

Essa verificação é particularmente importante porque `run_decoder_layer` depende do comportamento causal do backend de atenção selecionado.

### Memória de host

Recomendo 96–128 GiB de RAM se disponíveis. Com menos memória, usar `memmap`, carregamento por shards e persistência incremental em NVMe.

Colocar os pesos BF16 completos na CPU e simultaneamente manter cópias redundantes do modelo pode transferir o problema de memória para a RAM.

---

# 9. Checklist final de G13

Eu substituiria o checklist atual por este.

```markdown
## G13 — Registration and Access Gate

- [ ] G0–G12 audit archived with all limitations.
- [ ] D11 development-only SwiGLU diagnostic completed.
- [ ] Held-out DC diagnostics use calibration-fitted parameters.
- [ ] Canonical BF16 identity verified bitwise.
- [ ] Exact model repository identifiers fixed.
- [ ] Immutable model and tokenizer revisions recorded.
- [ ] Calibration and evaluation manifests frozen.
- [ ] Calibration sampling algorithm hashed.
- [ ] Evaluation and masking policy frozen.
- [ ] Exact GPTQ implementation and parameters frozen.
- [ ] Operational precision and fallback policies frozen.
- [ ] Five calibration replicates registered.
- [ ] Twelve primary hypotheses explicitly enumerated.
- [ ] Circular MBB and Holm implementation tested.
- [ ] Block-length justification archived.
- [ ] Failure and resumption policy frozen.
- [ ] Streaming-only memory benchmark completed.
- [ ] Synthetic large-layer GPTQ memory test passed.
- [ ] Layer-wise evaluation equivalence verified.
- [ ] Secondary benchmark versions and prompts frozen.
- [ ] Empty confirmatory result tables committed.
- [ ] Analysis and table-generation scripts frozen.
- [ ] Dependency and hardware manifests recorded.
- [ ] Clean git tree verified.
- [ ] Registration artifact SHA-256 recorded.
- [ ] Independent timestamped registration deposited.
- [ ] Access guard validates registration integrity.
```

O manuscrito atual possui a seção confirmatória, mas ainda contém comentários reservando seu preenchimento. Criaria efetivamente as 12 linhas vazias da tabela antes da assinatura.

### Registro verificável

Utilizar um depósito com anterioridade verificável, preservando o anonimato da submissão.

O pacote deve conter o protocolo, scripts, configurações, manifestos, testes, ambiente e geração das tabelas.

Evitar autorreferência de hashes. O hash final do pacote e o SHA do commit devem constar em um manifesto externo ao conteúdo que está sendo identificado.

Os identificadores imutáveis dos modelos devem vir de metadados já disponíveis conforme a política de acesso do blueprint. Se ainda estiverem indisponíveis, formalizem uma exceção estritamente limitada à resolução de metadados antes da assinatura, sem download de pesos, configuração operacional ou tokenização.

### Cabeçalho final

Somente depois de completar esses passos:

```text
Protocol version: 1.0
Status: REGISTERED
Registration timestamp: <UTC>
Registration identifier: <immutable identifier>
Primary hypotheses: 12
Calibration replicates: 5
Primary estimator: C-SUR, p=1, delta=0, All-7
Multiplicity control: Holm FWER 0.05
Reserved-model access: ENABLED AFTER INTEGRITY VERIFICATION
```

Até esse momento, manter `DRAFT`.

---

# 10. Fase 5 — Kernel INT2 real

O kernel é particularmente importante porque o método tem uma propriedade prática elegante.

Na representação afim utilizada:

\[
Q_{jg}=Z_{jg}+S_{jg}Q_{i,jg}.
\]

A intervenção pode ser incorporada diretamente:

\[
S'_{jg}=\gamma_j S_{jg},
\]

\[
Z'_{jg}=\gamma_j Z_{jg}.
\]

Assim:

\[
Q'_{jg}=Z'_{jg}+S'_{jg}Q_{i,jg}.
\]

Isso permite utilizar o mesmo formato de armazenamento e o mesmo kernel entre Base, ER e C-SUR.

## 10.1. O detalhe que pode invalidar uma demonstração de eficiência

A representação canônica atual desfaz Hadamard e permutação para reconstruir pesos densos BF16.

No kernel packed, os códigos permanecem na base rotacionada e permutada.

O caminho de inferência deve incorporar a transformação correspondente das ativações:

\[
x_{\mathrm{packed}}=(xH)P,
\]

usando a convenção de permutação validada contra a reconstrução densa.

Portanto, o benchmark precisa incluir:

- transformação Hadamard das ativações;
- permutação actorder;
- leitura dos códigos INT2;
- descompactação;
- escalas e offsets;
- multiplicação matricial;
- bias nativo.

Medir apenas o GEMM sem contabilizar as transformações produziria uma estimativa incompleta de latência.

## 10.2. Formato de armazenamento

Com dois metadados FP16 por grupo de 128 pesos:

\[
b_{\mathrm{linear}}
=
2+\frac{16+16}{128}
=
2,25\text{ bits/peso}.
\]

Acrescentar o custo de permutações, padding, alinhamento, embeddings e `lm_head` nos números efetivos.

A expressão correta no artigo é:

> C-SUR introduces no additional stored gain parameters when folded into the existing affine quantization metadata.

A quantização dos próprios metadados para FP16/BF16 pode introduzir diferenças em relação ao caminho canônico. Medir e publicar esse efeito.

## 10.3. Matriz mínima de benchmark

| Implementação | Finalidade |
|---|---|
| Dense BF16 | Referência de qualidade e velocidade |
| Dense reconstructed INT2 | Referência numérica |
| Packed INT2 Base | Baseline implantável |
| Packed INT2 ER | Controle de restauração |
| Packed INT2 C-SUR | Método proposto |

Testar:

| Cenário | Configuração |
|---|---|
| Decode | \(M=1,2,4,8,16\) |
| Prefill | \(M=128,512,2048\) |
| Microbenchmark | Todas as sete projeções |
| End-to-end | Camada completa e modelo |
| Repetições | Warm-up seguido de pelo menos 100 medições por microbenchmark |
| Métricas | Mediana, p95, throughput, memória e bytes reais |

Utilizar CUDA Events e registrar versões de Triton, CUDA e PyTorch.

A comparação mais importante para a contribuição específica de C-SUR é a latência do mesmo kernel packed com e sem os ganhos incorporados.

Não prometer aceleração sobre BF16 antes de medi-la.

---

# 11. Estrutura recomendada do artigo

Manteria o título atual.

## **Restoring Signal Gain in 2-Bit LLMs with Frozen Quantization Codes**

### Tese central

A otimização local de reconstrução pode produzir atenuação funcional prejudicial em LLMs quantizados agressivamente. A restauração de ganho por canal oferece uma intervenção fechada sobre códigos congelados, com benefícios concentrados em determinados componentes e limitações explicáveis pela amplificação de resíduos e deslocamentos de média.

### Contribuições

1. **Teórica.** Caracterização unificada da restauração de ganho, variância, MSE e erro DC no espaço de ativações centralizadas.
2. **Empírica.** Evidência de que a restauração funcional pode melhorar qualidade end-to-end apesar do aumento de erro local.
3. **Mecanística.** Localização do benefício em projeções Gate/Up e caracterização da fronteira de falha unrotated.
4. **Algorítmica.** Estimação streaming com estado linear e incorporação das correções nos metadados existentes.
5. **Confirmatória.** Replicação pré-registrada em duas famílias e cinco calibrações, caso G13 seja concluído e os experimentos executados.

### Figuras prioritárias

| Figura | Conteúdo |
|---|---|
| 1 | Paradoxo entre erro local e NLL global |
| 2 | Geometria MSE, ER e C-SUR |
| 3 | Curvas de \(p\) e arrependimento empírico |
| 4 | Ablação Gate/Up e ganho do produto SwiGLU |
| 5 | Fronteira DC/NSR e recuperação por bias |
| 6 | Atenuação e benefícios em INT2/3/4 |
| 7 | Forest plot dos 12 contrastes confirmatórios |
| 8 | Memória e latência do caminho packed |

### Afirmações que eu removeria

- “C-SUR is universally optimal.”
- “C-SUR always beats centered variance restoration.”
- “Bias is harmful under rotation.”
- “The SwiGLU mechanism is proven.”
- “The method reduces peak VRAM by 1,756×.”
- “C-SUR has zero inference overhead.”

As últimas duas podem ser reformuladas depois das medições de sistemas.

---

# 12. Plano de execução exato e ordenado

## Etapa A — Fase 3.5, fechamento técnico

**Executar agora, exclusivamente com modelos de desenvolvimento.**

### A1. Corrigir integridade e diagnósticos

- [ ] Verificação bitwise da reconstrução identidade.
- [ ] Hash de códigos, escalas, offsets e permutações.
- [ ] Corrigir nomenclatura do professor para BF16.
- [ ] Corrigir diagnóstico DC fora da amostra.
- [ ] Registrar transferência por camada e projeção.
- [ ] Preservar os resultados originais.

### A2. Executar D11

- [ ] Gate-only e Up-only em Qwen-3B.
- [ ] Gate-only e Up-only em Llama-3B.
- [ ] Ganho funcional do produto SwiGLU.
- [ ] Interação \(J_{GU}\).
- [ ] Encerrar definitivamente a exploração de variantes.

### A3. Validar o executor confirmatório

- [ ] Separar benchmark streaming e referência Sigma.
- [ ] Implementar atualização por chunks.
- [ ] Implementar Hessiana exclusiva do GPTQ.
- [ ] Implementar avaliação layer-wise.
- [ ] Testar equivalência numérica.
- [ ] Testar maior camada sintética.
- [ ] Testar o caminho completo no Qwen-7B.

### A4. Validar a análise estatística

- [ ] Salvar perdas somadas por janela e contagens.
- [ ] Implementar bootstrap circular unilateral.
- [ ] Testar empates, sinais invertidos e efeitos conhecidos.
- [ ] Validar Holm contra implementação independente.
- [ ] Inspecionar dependência temporal no desenvolvimento.
- [ ] Justificar bloco 8, com sensibilidade descritiva em 4 e 16.
- [ ] Congelar scripts de tabelas e figuras.

O JSON atual remove os vetores privados de perdas por janela por meio de `_strip_private`. Será necessário preservá-los em novos artefatos para essa validação.

---

## Etapa B — Registro G13

- [ ] Atualizar `CONFIRMATORY_PROTOCOL.md`.
- [ ] Criar `PHASE3_FINAL_AUDIT.md`.
- [ ] Criar manifestos imutáveis.
- [ ] Criar as 12 linhas vazias da tabela confirmatória.
- [ ] Congelar ambiente.
- [ ] Verificar árvore Git limpa.
- [ ] Gerar pacote de registro.
- [ ] Obter timestamp verificável.
- [ ] Ativar a verificação automática de integridade.

**Somente após B, liberar os modelos reservados.**

---

## Etapa C — Fase 4

Executar em ordem fixa.

| Ordem | Modelo | Semente |
|---:|---|---:|
| 1 | Llama-3.1-8B | 101 |
| 2 | Qwen2.5-14B | 101 |
| 3 | Llama-3.1-8B | 202 |
| 4 | Qwen2.5-14B | 202 |
| 5 | Llama-3.1-8B | 303 |
| 6 | Qwen2.5-14B | 303 |
| 7 | Llama-3.1-8B | 404 |
| 8 | Qwen2.5-14B | 404 |
| 9 | Llama-3.1-8B | 505 |
| 10 | Qwen2.5-14B | 505 |

Para cada execução:

1. Validar o pacote de registro.
2. Gerar a amostra de calibração.
3. Quantizar uma única vez.
4. Persistir os códigos congelados.
5. Calcular momentos streaming.
6. Executar Base, Global, ER e C-SUR.
7. Salvar perdas por janela e métricas secundárias.
8. Verificar integridade.
9. Ocultar resultados científicos durante a execução restante.

Ao concluir a matriz:

10. Calcular as 60 diferenças individuais.
11. Calcular os 12 contrastes agregados.
12. Executar MBB e Holm.
13. Publicar a matriz integral.
14. Classificar o resultado conforme as regras registradas.

Não utilizar a primeira semente como piloto para modificar o restante da execução.

---

## Etapa D — Fase 5

- [ ] Packing INT2 real.
- [ ] Testes exatos de pack/unpack.
- [ ] Incorporação de escala e offset.
- [ ] Hadamard e permutação na inferência.
- [ ] Kernel Triton para decode.
- [ ] Kernel Triton para prefill.
- [ ] Equivalência funcional contra referência densa.
- [ ] Benchmark de memória e latência.
- [ ] Avaliação da perda induzida por metadados reduzidos.
- [ ] Integração dos resultados no artigo.

O desenvolvimento inicial dessa etapa pode acontecer durante a preparação de G13, usando somente modelos de desenvolvimento.

---

# 13. Minha decisão final como Area Chair

A pesquisa está em um ponto em que continuar arbitrariamente a exploração começa a ameaçar a força da confirmação.

Vocês já possuem:

- uma identidade matemática elegante;
- uma intervenção determinística;
- uma família de baselines competitiva;
- evidência negativa preservada;
- uma localização funcional interessante em SwiGLU;
- um contraexemplo reproduzido em duas escalas;
- uma estratégia de implementação com baixo estado adicional;
- dois modelos ainda reservados, segundo o histórico informado.

O risco científico mais importante agora é que C-SUR melhore substancialmente a baseline e apresente vantagens inconsistentes sobre ER e Global 1.05.

Isso seria uma **confirmação parcial potencialmente publicável**, desde que o artigo delimite corretamente a contribuição e não transforme resultados seletivos em uma alegação universal.

| Resultado futuro | Minha avaliação provável |
|---|---|
| 12/12 confirmados, mecanismo e kernel convincentes | 8–9/10 |
| Benefícios consistentes sobre Base e Global, ER misto | 7–8/10 |
| Benefícios sobre Base, empates frequentes com ER e Global | 6–7/10 |
| Falha generalizada nos reservados | 4–5/10 |
| Alteração pós-acesso dos controles ou método | Comprometimento da confirmação |

**Minha ordem final é congelar o método agora, executar D11 e as correções técnicas, completar G13 e então iniciar a Fase 4.**

Não alterei o protocolo, não registrei o estudo e não acessei pesos, tokenizadores ou configurações dos modelos reservados. A auditoria foi realizada sobre os artefatos publicados do projeto, com as recomendações de implementação e memória ainda sujeitas aos testes indicados.