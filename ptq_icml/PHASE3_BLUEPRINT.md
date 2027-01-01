# Fase 3 — Blueprint experimental para o ICML 2027

**Título de trabalho:** *Restoring Signal Gain in 2-Bit LLMs with Frozen Quantization Codes*

Minha recomendação é organizar a Fase 3 em torno de uma pergunta científica central:

> Por que uma correção que deliberadamente aumenta o erro quadrático centrado local em relação à solução ótima de mínimos quadrados pode melhorar substancialmente a qualidade global de um LLM quantizado?

Essa é, na minha avaliação, a oportunidade científica mais interessante dos resultados da Fase 2B. Temos uma identidade matemática exata, evidência experimental promissora e um contraexemplo natural particularmente informativo no regime sem rotação.

O objetivo agora é estabelecer os limites dessa explicação e tentar falsificá-la.

**Restrições preservadas**

- Exclusivamente Qwen2.5-3B, Llama-3.2-3B e Qwen2.5-7B exploratório.
- Llama-3.1-8B e Qwen2.5-14B permanecem intocados, inclusive para testes de memória, tokenização ou carregamento.
- Uma RTX 5090, execução offline, orçamento de 120–240 minutos.
- Códigos de quantização congelados em todas as comparações internas.
- Separação explícita entre exploração e confirmação.

**Estado desta entrega.** Consegui verificar numericamente as identidades em dados sintéticos. A aprovação automática para leitura do repositório e criação dos arquivos locais foi rejeitada após uma falha de inicialização do sandbox. Por isso, apresento abaixo o blueprint, o algoritmo e os rascunhos do protocolo e do artigo diretamente na resposta. Não executei modelos, não alterei o workspace e não realizei o pré-registro.

---

# 0. Auditoria obrigatória antes da Fase 3

## 0.1. Duas inconsistências importantes nos resultados da Fase 2B

Antes de qualquer nova execução, precisamos esclarecer a composição dos sete baselines utilizados no bootstrap.

| Célula | Comparação | C-SUR | Concorrente | Melhor PPL |
|---|---|---:|---:|---|
| Qwen-7B GPTQ WT2 | \(p=0.5\) | 11.327 | **11.323** | \(p=0.5\) |
| Qwen-7B QP C4 | \(p=1.5\) | 15.702 | **15.684** | \(p=1.5\) |
| Qwen-7B GPTQ WT2 | Global 1.05 | **11.327** | 11.332 | C-SUR, por pouco |
| Qwen-7B GPTQ KL | \(p=1.5\) | 0.2264 | **0.2249** | \(p=1.5\) |

Se os sete baselines excluem os outros expoentes da família, os resultados podem estar perfeitamente consistentes.

Se incluem esses expoentes, precisamos revisar a direção do teste, o alinhamento das perdas e a interpretação dos p-values.

Para toda comparação, padronizar:

\[
d_t=\ell_t^{\mathrm{SUR}}-\ell_t^{\mathrm{control}}.
\]

Portanto,

- \(\bar d<0\) favorece C-SUR.
- \(\bar d>0\) favorece o controle.
- Um p-value bilateral pequeno pode indicar uma diferença significativa desfavorável a C-SUR.

Também verificaria se \(0.0002\) representa o piso de resolução do bootstrap. Com 4.999 reamostragens e correção de Monte Carlo, por exemplo, esse é precisamente o menor p-value possível.

**Guardar sempre** a diferença observada, intervalo de confiança, direção, número de reamostragens, contagem de extremos e p-value ajustado.

A afirmação de que QP corrigido supera GPTQ corrigido também exige comparação pareada direta. Em C4, a vantagem observada corresponde a apenas aproximadamente \(0.000318\) nat/token.

---

## 0.2. Diagnóstico de um minuto para o Llama-3.2-3B

A diferença entre 21.896 e 22.364 equivale a:

\[
\Delta\mathrm{PPL}=2.14\%,
\qquad
\Delta\mathrm{NLL}
=\log(22.364/21.896)
=0.021149.
\]

É grande demais para simplesmente assumir que seja ruído numérico.

### Procedimento de triagem

| Tempo | Verificação |
|---|---|
| 0–10 s | Comparar configurações serializadas e commits dos dois experimentos |
| 10–20 s | Comparar hashes dos tokens, máscaras, número de alvos e comprimento de contexto |
| 20–35 s | Comparar hashes previamente armazenados de códigos, escalas, rotações e calibração |
| 35–50 s | Executar os dois avaliadores sobre as mesmas duas janelas e o mesmo artefato, se já carregado |
| 50–60 s | Comparar NLL por janela e testar identidade com \(\gamma=1,\delta=0\) |

Checklist específico para o Llama:

```text
[ ] Modelo base versus Instruct
[ ] Revisão e tokenizer
[ ] BOS automático e BOS manual
[ ] Separadores entre documentos
[ ] context_length e stride
[ ] Última janela parcial
[ ] Máscara e deslocamento dos labels
[ ] Média ponderada por número de tokens
[ ] Calibração, seed e ordem dos documentos
[ ] Seed e sinais da rotação Had128
[ ] Artefato GPTQ efetivamente carregado
[ ] Group size, damping, act-order e clipping
[ ] FP16/BF16 e backend de atenção
[ ] model.eval(), dropout e use_cache
[ ] Estado residual de hooks ou correções anteriores
```

### Árvore de diagnóstico

| Observação | Diagnóstico |
|---|---|
| Tokens ou máscaras diferentes | Protocolo de avaliação diferente |
| Tokens iguais, códigos diferentes | Artefatos quantizados diferentes |
| Códigos iguais, escalas ou rotações diferentes | Modelo efetivo diferente |
| Artefato idêntico, perdas diferentes | Avaliador, precisão ou estado |
| Perdas por janela idênticas, PPL diferente | Agregação incorreta |
| \(\gamma=1\) altera significativamente a saída | Bug no caminho de intervenção |

**Gate P0:** eleger um único artefato canônico, versioná-lo e reproduzir a baseline correspondente.

A triagem pode levar um minuto quando os metadados e o modelo estão disponíveis. A reconciliação definitiva pode exigir uma reavaliação completa. Não escolher entre 21.896 e 22.364 pela conveniência do resultado.

---

# 1. Fundamento matemático unificado

Todos os dez entregáveis devem compartilhar a mesma definição de sinal.

Considere uma projeção linear e um canal de saída \(j\). Omitindo o índice para simplificar:

\[
y=w^\top x,\qquad z=q^\top x,
\]

onde \(w\) é o peso original e \(q\) é o peso quantizado reconstruído, ambos expressos na mesma base.

Para a identificação local do mecanismo, utilizar exatamente a mesma entrada \(x\) para os dois produtos.

Defina:

\[
\begin{aligned}
\mu_y&=\mathbb E[y],&
\mu_z&=\mathbb E[z],\\
A&=\operatorname{Var}(y),&
B&=\operatorname{Var}(z),\\
C&=\operatorname{Cov}(y,z),&
\rho&=\frac{C}{\sqrt{AB}}.
\end{aligned}
\]

Utilizaremos momentos populacionais, com divisor \(N\).

A família completa é:

\[
\boxed{
\gamma(p)=\sqrt{\frac AB}\rho^{-p}
}
\]

para \(A,B,C>0\).

| \(p\) | Método | Fator |
|---:|---|---|
| -1 | MSE centrado | \(C/B\) |
| 0 | ER centrado | \(\sqrt{A/B}\) |
| 0.5 | Intermediário | \(\sqrt{A/B}/\sqrt{\rho}\) |
| 1 | C-SUR | \(A/C\) |
| 1.5 | Sobrecorreção experimental | \(\sqrt{A/B}/\rho^{1.5}\) |

A propriedade mais importante para o paper é obtida definindo o ganho funcional como a inclinação da regressão de \(z\) sobre \(y\):

\[
a=\frac{\operatorname{Cov}(z,y)}
        {\operatorname{Var}(y)}
=\frac CA.
\]

Após a correção,

\[
\boxed{
a_{\mathrm{corrected}}(p)
=\gamma(p)a
=\rho^{1-p}.
}
\]

Portanto,

| Método | Ganho funcional corrigido |
|---|---:|
| MSE centrado | \(\rho^2\) |
| ER centrado | \(\rho\) |
| C-SUR | \(1\) |

**Essa é a identidade central que eu colocaria no corpo principal do artigo.**

Ela explica exatamente o que cada método restaura na distribuição de calibração, sem assumir que restaurar esse ganho necessariamente minimiza a perplexidade.

---

# 2. Entregável 1 — Bias, C-SUR + bias e ER + bias

## A. Definição matemática

Se a camada original possui bias \(b\), escrever:

\[
Y=y+b,
\qquad
\widehat Y=\gamma z+b+\delta.
\]

A correção ótima da média, para \(\gamma\) fixo, é:

\[
\boxed{
\delta^*(\gamma)=\mu_y-\gamma\mu_z.
}
\]

Isso implica:

\[
\mathbb E[\widehat Y-Y]=0
\]

na calibração.

### Variantes obrigatórias

| Variante | \(\gamma\) | \(\delta\) |
|---|---:|---:|
| Base | \(1\) | \(0\) |
| Bias-only | \(1\) | \(\mu_y-\mu_z\) |
| ER-cent | \(\sqrt{A/B}\) | \(0\) |
| ER-cent + bias | \(\sqrt{A/B}\) | \(\mu_y-\gamma_{\rm ER}\mu_z\) |
| C-SUR | \(A/C\) | \(0\) |
| C-SUR + bias | \(A/C\) | \(\mu_y-\gamma_{\rm SUR}\mu_z\) |
| MSE-cent | \(C/B\) | \(0\) |
| MSE + bias | \(C/B\) | \(\mu_y-\gamma_{\rm MSE}\mu_z\) |

Preservar adicionalmente `ER_hcal` e `C_SUR_scalar_mat` como controles positivos no regime sem rotação.

### Como aplicar corretamente

**Projeções sem bias**

\[
W_{\rm eff}=\operatorname{diag}(\gamma)Q,
\qquad
b_{\rm eff}=\delta.
\]

**Projeções com bias nativo**

\[
W_{\rm eff}=\operatorname{diag}(\gamma)Q,
\qquad
b_{\rm eff}=b+\delta.
\]

Em pseudocódigo:

```python
z = linear(x, W_quant, bias=None)
out = gamma * z + original_bias + delta
```

Se só for possível interceptar a saída já contendo bias:

```python
out = gamma * (module_output - original_bias)
out = out + original_bias + delta
```

Aplicar simplesmente `gamma * module_output` altera o bias nativo e introduz uma intervenção adicional.

### Armadilhas importantes

- Corrigir Q/K antes de RoPE.
- Corrigir Gate/Up antes da não linearidade e do produto multiplicativo.
- Corrigir O e Down antes da soma residual.
- Respeitar a base efetiva das rotações, inclusive em transformações fundidas.
- Em quantização afim, verificar que a transformação multiplica toda a reconstrução do peso, incluindo offsets pertinentes.
- Não recalibrar os fatores após corrigir camadas anteriores na comparação mecanística principal.

Para preservar a identificação local, calcular todos os momentos usando ativações originais do professor. Uma calibração sequencial com ativações quantizadas pode ser avaliada separadamente se sobrar orçamento.

## B. Matriz mínima

| Modelo | Rotação | Solver | Prioridade |
|---|---|---|---|
| Qwen-3B | Unrot | QP | P0 |
| Qwen-7B | Unrot | QP | P0 |
| Qwen-7B | Had128 | QP | P0 |
| Qwen-3B | Had128 | QP | P0 |
| Llama-3B | Had128 | GPTQ | P1 |

O pareamento QP com e sem Had128 é fundamental para separar o efeito da rotação do efeito do solver.

## C. Matriz de falsificação da falha unrotated

A falha observada no Qwen-7B é particularmente interessante:

\[
\Delta_{\rm WT2}=+0.08002\ {\rm nat/token}
\]

e

\[
\Delta_{\rm C4}=-0.01334\ {\rm nat/token}.
\]

A mesma correção produz efeitos de sinais opostos dependendo do corpus.

| Hipótese | Predição | Evidência que a enfraquece |
|---|---|---|
| H1. Erro DC | C-SUR + bias recupera WT2 e reduz erro DC held-out | DC desaparece localmente, mas WT2 continua degradado |
| H2. Domain shift | Calibrar em WT2 recupera WT2, com instabilidade dos fatores entre domínios | Fatores estáveis e falha independentemente da calibração |
| H3. Canais extremos | Intervenção seletiva nos canais extremos recupera a qualidade | Remover canais extremos produz efeito semelhante ao controle aleatório |
| H4. Sensibilidade de projeção | A degradação concentra-se em um grupo, como Q/K ou Gate/Up | Degradação distribuída por todos os grupos |
| H5. Granularidade excessiva | Fator escalar por matriz é mais robusto que o fator por canal | Correção por canal permanece superior após controles |
| H6. Variância de estimação | Aumentar calibração estabiliza fatores e recupera WT2 | Fatores convergem e a falha persiste |
| H7. Interações não lineares | Grupos isolados melhoram, mas a composição completa degrada | Efeito completo aproximadamente explicado pelos grupos |

As hipóteses podem coexistir.

**Minha hipótese inicial** é uma interação entre erro de média, mudança de distribuição e canais de alta influência. O desempenho superior de `ER_hcal` e `C_SUR_scalar_mat` torna essa hipótese plausível, ainda sem identificação causal.

---

# 3. Entregável 2 — Transferência bidirecional C4 ↔ WT2

## A. Separação dos dados

Construir seis conjuntos imutáveis.

| Corpus | Calibração | Validação | Teste |
|---|---|---|---|
| WT2 | Train | Validation | Test |
| C4 | Train-A | Train-B | Validation reservado |

Para C4, usar documentos disjuntos por identificador. Para WT2, preservar as divisões oficiais e impedir sobreposição acidental de janelas.

Se houver um terceiro corpus offline com separações confiáveis, utilizá-lo exclusivamente para transferência adicional. Não vejo necessidade de baixar dados para esta etapa.

### O detalhe metodológico mais importante

Na comparação principal, **manter o mesmo artefato quantizado**.

Se recalibrarmos simultaneamente o solver GPTQ/QP e C-SUR ao trocar o domínio, perderemos a identificação do efeito estimado.

A matriz deve ser:

| Calibração de \(\gamma\) | Teste WT2 | Teste C4 |
|---|---|---|
| C4 | Transferência | In-domain |
| WT2 | In-domain | Transferência |

Os pesos quantizados são idênticos nas quatro células.

Se o artefato original foi quantizado usando C4, declarar esse fato. A transferência mede a portabilidade da correção condicional ao artefato.

## Estabilidade dos fatores

Por canal:

\[
r_j=\frac{\gamma_{S,j}}{\gamma_{T,j}},
\qquad
u_j=\log r_j.
\]

Reportar:

\[
\operatorname{median}(|u_j|),
\quad
P_{95}(|u_j|),
\quad
P_{99}(|u_j|).
\]

Além disso:

- Correlação de Spearman entre os fatores.
- Concordância por camada e tipo de projeção.
- Fração dos canais com discrepância superior a 5%, 10% e 20%.
- Distribuição ponderada por energia de referência.
- Estabilidade das correções de bias.

Há uma identidade especialmente útil para esta experiência:

\[
\boxed{
a_{S\rightarrow T,j}
=
\gamma_{S,j}\frac{C_{T,j}}{A_{T,j}}
=
\frac{\gamma_{S,j}}{\gamma_{T,j}}.
}
\]

Assim, a razão entre fatores é exatamente o ganho funcional transferido no domínio alvo para C-SUR sem clipping.

Analogamente, para o bias:

\[
e_{\rm DC,S\rightarrow T}
=
\gamma_S\mu_{z,T}+\delta_S-\mu_{y,T}.
\]

Com o bias calibrado na origem:

\[
e_{\rm DC,S\rightarrow T}
=
\gamma_S(\mu_{z,T}-\mu_{z,S})
-(\mu_{y,T}-\mu_{y,S}).
\]

Isso separa matematicamente transferência de ganho e transferência de média.

### Controle contra ruído amostral

Dividir a calibração em duas metades independentes e medir:

\[
D_{\rm within}
=
\operatorname{median}
\left|
\log\frac{\gamma_{S_1}}{\gamma_{S_2}}
\right|.
\]

Comparar com \(D_{\rm cross}\), calculado entre domínios com o mesmo tamanho de amostra.

Sem esse controle, poderíamos confundir instabilidade estatística com domain shift.

## B. Matriz mínima

- Qwen-3B Had128 QP.
- Qwen-3B Unrot QP.
- Qwen-7B Unrot QP.
- Llama-3B Had128 GPTQ.

Variantes principais:

```text
base
ER_cent
C_SUR
C_SUR+bias
```

Acrescentar `bias_only` no unrotated.

## C. Interpretação

| Resultado | Conclusão permitida |
|---|---|
| Estável entre domínios e melhora nos dois testes | Evidência favorável à portabilidade |
| Ganho estável, bias instável | Mudança predominantemente de média |
| Ganho instável, bias pouco relevante | Mudança na geometria centrada |
| \(D_{\rm cross}\approx D_{\rm within}\) | Evidência insuficiente de instabilidade específica de domínio |
| WT2 recupera após calibração WT2 | Suporte para dependência de distribuição |
| WT2 continua degradado mesmo in-domain | Procurar mecanismo adicional |

Como limiar exploratório de estabilidade, proponho mediana de discrepância multiplicativa até 2% e P95 até 10%. Reportar as distribuições completas independentemente do limiar.

---

# 4. Entregável 3 — Ablação por grupo de projeção

## A. Grupos

| Grupo | Módulos corrigidos |
|---|---|
| Q/K | `q_proj`, `k_proj` |
| V/O | `v_proj`, `o_proj` |
| Gate/Up | `gate_proj`, `up_proj` |
| Down | `down_proj` |
| O+Down | `o_proj`, `down_proj` |
| All | Todas as sete projeções |

Excluir embeddings, RMSNorm e `lm_head`.

O grupo O+Down é especialmente informativo por corresponder às duas saídas que alimentam diretamente os caminhos residuais.

### Hipóteses específicas

**Q/K**

Mudanças de escala podem alterar a distribuição dos logits de atenção. Para canais individuais, o efeito depende também da geometria Q/K e de RoPE.

Registrar entropia média da atenção e RMS pré-softmax em uma pequena amostra fixa.

**V/O**

Mede a transmissão de sinal pelo ramo de atenção.

**Gate/Up**

A presença de SiLU e do produto entre ramos permite amplificação não linear das mudanças de escala.

**Down e O+Down**

Testam a hipótese de que o equilíbrio de magnitude entre ramos residuais é parte importante do efeito.

### Quantificação das interações

Definir:

\[
I_G=L_{\rm base}-L_G.
\]

Para os quatro grupos disjuntos:

\[
J=
I_{\rm All}-
\left(
I_{QK}+I_{VO}+I_{GU}+I_D
\right).
\]

- \(J>0\) indica superaditividade agregada.
- \(J<0\) indica subaditividade ou interferência.
- \(J\approx0\) indica comportamento aproximadamente aditivo na escala de NLL.

Não incluir O+Down nessa soma, pois há sobreposição.

## B. Matriz mínima

| Modelo | Configuração | Execuções adicionais |
|---|---|---:|
| Qwen-3B | Had128 QP | 5 |
| Qwen-3B | Unrot QP | 5 |
| Llama-3B | Had128 GPTQ | 5 |

Base e All devem ser reutilizados.

Se houver tempo, acrescentar testes leave-one-group-out para os dois grupos mais relevantes, selecionados exclusivamente em validação.

## C. Interpretação

| Resultado | Implicação |
|---|---|
| O+Down captura grande parte de All | Suporte à hipótese de magnitude residual |
| Q/K domina o benefício | Investigar atenção e suas escalas |
| Gate/Up domina a falha unrotated | Investigar saturação e produto multiplicativo |
| All supera substancialmente cada grupo | Evidência de benefício distribuído |
| All degrada enquanto grupos isolados melhoram | Evidência de interação prejudicial |

Não interpretar a contribuição de um grupo isolado como atribuição causal exclusiva.

---

# 5. Entregável 4 — Controle de temperatura global

Este é um dos controles mais importantes para a credibilidade do paper.

## A. Definição

Para logits \(l_t\), definir:

\[
P_T(k|x_t)=
\frac{\exp(l_{t,k}/T)}
{\sum_v\exp(l_{t,v}/T)}.
\]

Selecionar:

\[
T^*=
\arg\min_{T>0}
\frac1{N_{\rm val}}
\sum_t
-\log P_T(x_{t+1}|x_t).
\]

Proponho otimizar a temperatura inversa:

\[
\beta=1/T,
\]

porque a NLL é convexa em \(\beta\):

\[
L''(\beta)
=
\frac1N
\sum_t
\operatorname{Var}_{P_\beta}(l_t)
\geq0.
\]

### Procedimento recomendado

- Intervalo fixo \(T\in[0.5,2.0]\).
- Otimização determinística em validação.
- Ajuste separado para cada variante e domínio.
- Registrar se o ótimo atingir a borda.
- Congelar \(T^*\) antes do teste.
- Armazenar apenas logits de validação necessários ou processá-los em blocos.

Para economia de GPU, uma grade vetorizada seguida de refinamento determinístico sobre logits já calculados é suficiente.

### Comparações obrigatórias

| Variante | \(T=1\) | \(T=T^*\) |
|---|---|---|
| Base | Sim | Sim |
| Global 1.05 | Sim | Sim |
| ER-cent | Sim | Sim |
| C-SUR | Sim | Sim |

A comparação crucial é:

\[
L_{\rm test}(\mathrm{SUR},T^*_{\rm SUR})
-
L_{\rm test}(\mathrm{base},T^*_{\rm base}).
\]

## Top-1 e concordância com o professor

Acurácia de próximo token:

\[
\mathrm{Acc}_1=
\frac1N
\sum_t
\mathbf 1
[
\arg\max_k l_{t,k}=x_{t+1}
].
\]

Concordância com o professor:

\[
\mathrm{Agree}_{\rm FP16}
=
\frac1N
\sum_t
\mathbf 1
[
\arg\max_k l^Q_{t,k}
=
\arg\max_k l^{\rm FP16}_{t,k}
].
\]

Usar as mesmas posições, máscaras e contextos do cálculo de PPL.

O deslocamento correto é:

```python
predictions = logits[:, :-1].argmax(dim=-1)
targets = input_ids[:, 1:]
```

Aplicar a máscara aos alvos válidos.

Para qualquer temperatura positiva:

\[
\arg\max l=\arg\max(l/T).
\]

Portanto, uma melhora real de top-1 ou concordância não pode ser reproduzida por temperatura escalar positiva.

## B. Matriz mínima

- Qwen-3B Had128 QP.
- Qwen-7B Had128 QP.
- Llama-3B Had128 GPTQ.
- Qwen-7B Unrot QP, se couber.

## C. Falsificação

| Resultado | Interpretação |
|---|---|
| Vantagem de PPL desaparece após \(T^*\), sem ganho de ranking | Explicação por temperatura continua plausível |
| Vantagem permanece após \(T^*\) | Temperatura global é insuficiente |
| Top-1 e concordância melhoram | Evidência de alteração benéfica de ranking |
| Concordância melhora, top-1 estável | Aproximação do professor sem ganho demonstrado de acurácia |
| PPL melhora, ranking piora | Benefício probabilístico com possível custo de ranking |

Para alegar equivalência após temperatura, utilizar uma margem de equivalência predefinida. Ausência de significância, isoladamente, não demonstra equivalência.

---

# 6. Entregável 5 — Refino da família \(\gamma(p)\)

## A. Grade proposta

\[
\boxed{
p\in
\{-1,0,0.5,0.75,0.875,1,1.125,1.25,1.5\}.
}
\]

Adicionar \(p=2\) somente como stress test exploratório, se houver orçamento.

A implementação numericamente estável é:

\[
\log\gamma(p)
=
\frac12(\log A-\log B)
-p\log\rho.
\]

Para os pontos especiais, usar diretamente:

```python
gamma_mse = C / B
gamma_er  = sqrt(A / B)
gamma_sur = A / C
```

Isso facilita os testes de identidade.

Ajustar \(p\) exclusivamente em validação. Congelar antes do teste qualquer expoente escolhido por desempenho.

O ponto \(p=1\) continua sendo o método principal definido teoricamente.

## B. Matriz mínima

| Modelo | Configuração | Grade |
|---|---|---|
| Qwen-3B | Had128 QP | Completa |
| Llama-3B | Had128 GPTQ | Completa |
| Qwen-7B | Had128 QP | Refinamento |
| Qwen-3B | Unrot QP | \(-1,0,0.5,1,1.5\) |

Reutilizar resultados anteriores somente quando todos os hashes de avaliação coincidirem.

## C. Interpretação

| Resultado | Implicação |
|---|---|
| Região favorável ampla em torno de 1 | Robustez do princípio de restauração de ganho |
| \(p=1\) vence a grade | Melhor ponto discreto observado nessa experiência |
| \(p>1\) vence consistentemente | Investigar compensação adicional ou efeitos não locais |
| \(p<1\) vence consistentemente | Investigar compromisso entre ganho e amplificação de ruído |
| \(p=-1\) minimiza MSE, mas perde PPL | Evidência direta de desalinhamento entre objetivos |
| \(p=-1\) também vence PPL | Enfraquece a hipótese de vantagem de restauração unitária |

A Fase 2B já sugere que o ótimo de perplexidade pode variar por corpus. Não devemos reivindicar um ótimo contínuo universal em \(p=1\).

---

# 7. Entregável 6 — Bitwidth scaling INT2 / INT3 / INT4

## A. Decomposição exata

Considere os sinais centrados:

\[
z_c=ay_c+\varepsilon,
\qquad
a=\frac CA,
\qquad
\operatorname{Cov}(y_c,\varepsilon)=0.
\]

Então:

\[
B=a^2A+\operatorname{Var}(\varepsilon).
\]

Definindo:

\[
k=\frac{\sigma_z}{\sigma_y},
\]

obtemos:

\[
\boxed{a=\rho k}
\]

e:

\[
\boxed{
\gamma_{\rm SUR}
=\frac1a
=\frac1{\rho k}.
}
\]

Também:

\[
\frac{\operatorname{Var}(\varepsilon)}
{a^2A}
=
\frac1{\rho^2}-1.
\]

Outra identidade útil:

\[
\operatorname{NMSE}_{\rm base}
=
1+k^2-2\rho k
=
(1-a)^2+k^2(1-\rho^2).
\]

Isso separa duas componentes distintas:

1. Desvio de ganho funcional.
2. Resíduo ortogonal ao sinal de referência.

A primeira hipótese experimental é que INT2 apresente maior desvio de ganho do que INT3 e INT4.

Não devemos supor que \(\rho\) determine sozinho a atenuação. Dois canais podem ter correlações iguais e ganhos funcionais diferentes.

## B. Matriz mínima

| Modelo | Rotação | Solver | Bits |
|---|---|---|---|
| Qwen-3B | Had128 | GPTQ | 2, 3, 4 |
| Llama-3B | Had128 | GPTQ | 2, 3, 4 |

Manter constantes group size, calibração, seed, rotação e política de quantização, alterando apenas o necessário para o bitwidth.

Variantes:

```text
base
ER_cent
C_SUR
```

Não é necessário repetir o sweep completo para INT3 e INT4.

### Estatísticas por bitwidth

- Mediana e quantis de \(a\).
- Fração dos canais com \(a<1\).
- Mediana de \(|1-a|\).
- Distribuição de \(\rho\).
- Distribuição de \(k\).
- Percentis de \(\gamma_{\rm SUR}\).
- Fração do erro atribuível à componente de ganho.
- \(\Delta\mathrm{NLL}\), PPL, KL e ranking.

Para comparar modelos, apresentar também resultados estratificados por camada e projeção.

## C. Interpretação

| Resultado | Conclusão |
|---|---|
| Menor precisão aumenta \(|1-a|\) e benefício de C-SUR | Suporte à hipótese de atenuação dependente da precisão |
| \(\rho\) melhora, mas \(a\) permanece distante de 1 | Correlação elevada é insuficiente para garantir ganho correto |
| INT4 já apresenta \(a\approx1\) e benefício desprezível | Escopo particularmente relevante para baixa precisão |
| Ganho melhora mesmo com \(a\approx1\) | Investigar mecanismos adicionais |
| C-SUR prejudica INT3/4 | Delimitar explicitamente a aplicabilidade |

Uma tendência monotônica observada em três bitwidths é evidência descritiva. Não constitui uma lei universal de escala.

---

# 8. Entregável 7 — Low-correlation channels e decomposição DC

## A. Decomposição exata do erro

Para qualquer fator e correção aditiva:

\[
\boxed{
\mathbb E[(\gamma z+\delta-y)^2]
=
\underbrace{
A-2\gamma C+\gamma^2B
}_{R_{\rm centered}}
+
\underbrace{
(\gamma\mu_z+\delta-\mu_y)^2
}_{R_{\rm DC}}.
}
\]

Calcular os termos tanto na calibração quanto em dados independentes.

Registrar:

\[
f_{\rm DC}
=
\frac{\sum_jR_{{\rm DC},j}}
{\sum_j(R_{{\rm centered},j}+R_{{\rm DC},j})}.
\]

E, principalmente:

\[
\Delta R_{\rm DC}
=
R_{\rm DC}(\gamma_{\rm SUR})
-R_{\rm DC}(1).
\]

Uma grande participação de DC no erro total pode existir mesmo antes da intervenção. O aumento induzido pela correção é mais informativo para diagnosticar o problema.

### Bins de correlação

```text
rho <= 0
0 < rho < 0.50
0.50 <= rho < 0.70
0.70 <= rho < 0.80
0.80 <= rho < 0.90
0.90 <= rho < 0.95
0.95 <= rho < 0.99
0.99 <= rho <= 1
```

Mesmo com zero canais degenerados, ainda pode existir uma cauda de correlação positiva suficientemente baixa para produzir fatores problemáticos.

Registrar também os percentis:

```text
min, p0.1, p1, p5, p25, p50, p75, p95, p99, p99.9, max
```

### Diagnóstico de influência

Classificar canais por:

\[
s_j^{\rm noise}
=
A_j(\rho_j^{-2}-1),
\]

\[
s_j^{\rm DC}
=
(\gamma_j\mu_{z,j}-\mu_{y,j})^2,
\]

e

\[
s_j^{\rm scale}=|\log\gamma_j|.
\]

Esses critérios medem aspectos diferentes.

### Intervenção seletiva

No regime unrotated, testar:

1. C-SUR completo.
2. Desativar a correção no 1% de menor \(\rho\).
3. Desativar no 1% de maior erro DC previsto.
4. Desativar no 1% de maior \(|\log\gamma|\).
5. Desativar em 1% aleatório, estratificado por camada e projeção.

O conjunto de canais deve ser escolhido usando calibração, nunca as perdas do teste.

Usar pelo menos três sementes para o controle aleatório, se viável.

## B. Matriz mínima

- Qwen-3B Unrot QP.
- Qwen-7B Unrot QP.
- Qwen-3B Had128 QP como controle.

## C. Interpretação

| Resultado | Implicação |
|---|---|
| Remoção por DC supera remoção aleatória | Evidência de concentração em canais com erro de média |
| Remoção por baixa correlação supera os demais | Evidência de amplificação de resíduos |
| Remoção por \(|\log\gamma|\) é superior | Possível sensibilidade a fatores extremos |
| Nenhuma intervenção seletiva recupera WT2 | Causa provavelmente mais distribuída |
| Bias recupera WT2 sem remoção seletiva | Fortalece a explicação por média |
| Correção seletiva só funciona após mudança de domínio | Investigar interação outlier × distribuição |

O teste de remoção seletiva é muito mais informativo que apresentar somente histogramas.

---

# 9. Entregável 8 — Teoria e validação numérica

## Proposição 1 — A família interpola três objetivos

O risco centrado é:

\[
R(\gamma)=A-2\gamma C+\gamma^2B.
\]

A solução de mínimos quadrados satisfaz:

\[
\frac{\partial R}{\partial\gamma}
=-2C+2\gamma B=0.
\]

Logo:

\[
\boxed{\gamma_{\rm MSE}=C/B.}
\]

Igualar as variâncias fornece:

\[
\gamma^2B=A
\quad\Longrightarrow\quad
\boxed{\gamma_{\rm ER}=\sqrt{A/B}.}
\]

Restaurar o ganho funcional fornece:

\[
\frac{\gamma C}{A}=1
\quad\Longrightarrow\quad
\boxed{\gamma_{\rm SUR}=A/C.}
\]

As três soluções pertencem à família proposta.

---

## Proposição 2 — Identidade da média geométrica

\[
\gamma_{\rm MSE}\gamma_{\rm SUR}
=
\frac CB\frac AC
=
\frac AB.
\]

Portanto:

\[
\boxed{
\gamma_{\rm ER}^2
=
\gamma_{\rm MSE}\gamma_{\rm SUR}.
}
\]

Quando \(0<\rho\leq1\):

\[
\gamma_{\rm MSE}
\leq
\gamma_{\rm ER}
\leq
\gamma_{\rm SUR}.
\]

ER é exatamente o ponto médio no espaço logarítmico entre as outras soluções.

---

## Proposição 3 — Risco exato da família

Substituindo \(\gamma(p)\):

\[
\boxed{
\frac{R(p)}{A}
=
1-2\rho^{1-p}+\rho^{-2p}.
}
\]

Consequentemente:

\[
R_{\rm MSE}=A(1-\rho^2),
\]

\[
R_{\rm ER}=2A(1-\rho),
\]

\[
R_{\rm SUR}=A(\rho^{-2}-1).
\]

Para \(0<\rho<1\):

\[
\boxed{
\frac{R_{\rm SUR}}{R_{\rm MSE}}
=
\frac1{\rho^2}.
}
\]

E:

\[
\boxed{
\frac{R_{\rm ER}}{R_{\rm MSE}}
=
\frac2{1+\rho}.
}
\]

### Magnitude prática da penalidade de MSE

| \(\rho\) | \(R_{\rm ER}/R_{\rm MSE}\) | \(R_{\rm SUR}/R_{\rm MSE}\) |
|---:|---:|---:|
| 0.99 | 1.005 | 1.020 |
| 0.95 | 1.026 | 1.108 |
| 0.90 | 1.053 | 1.235 |
| 0.80 | 1.111 | 1.563 |
| 0.70 | 1.176 | 2.041 |
| 0.50 | 1.333 | 4.000 |

Essa tabela fornece uma justificativa matemática clara para o diagnóstico da cauda de baixa correlação.

### Proposição 4 — Ganho versus resíduo amplificado

Sob a decomposição ortogonal:

\[
z_c=ay_c+\varepsilon,
\]

C-SUR produz:

\[
\gamma_{\rm SUR}z_c
=
y_c+\frac{\varepsilon}{a}.
\]

Portanto, a solução restaura exatamente a componente alinhada com o sinal de referência na calibração e simultaneamente reescala o resíduo.

**O trade-off é mensurável e falsificável.**

---

## Casos de borda

| Condição | Tratamento |
|---|---|
| \(A=0\) | Ganho de referência indefinido |
| \(B=0\) | Canal quantizado constante |
| \(C\leq0\) | Fora do domínio positivo da família |
| \(\rho=1\) | Três fatores coincidem, riscos centrados são zero |
| \(\rho\approx1\) | Evitar razões numéricas entre riscos quase nulos |
| \(\rho\rightarrow0^+\) | C-SUR torna-se mal condicionado |
| \(\rho>1\) por arredondamento mínimo | Corrigir apenas dentro da tolerância documentada |
| NaN ou Inf | Interromper e registrar diagnóstico |

Em \(\rho=1\), as razões entre riscos são formalmente \(0/0\), embora os limites sejam 1.

Também é importante distinguir as identidades por canal das razões calculadas após somar os riscos de muitos canais.

## Validação numérica que já realizei

Executei uma verificação sintética independente com:

- 513 amostras.
- 13 dimensões de entrada.
- 32 canais.
- Entradas e pesos arredondados para BF16.
- Quatro tamanhos de lote, incluindo lote unitário.
- 128 combinações de canal e particionamento.
- Acumulação FP64.

| Identidade ou momento | Maior erro relativo observado |
|---|---:|
| Variância \(A\) | \(2.02\times10^{-15}\) |
| Variância \(B\) | \(1.85\times10^{-15}\) |
| Covariância \(C\) | \(1.68\times10^{-15}\) |
| \(\gamma_{\rm SUR}\) streaming vs. \(\Sigma\) | \(2.30\times10^{-15}\) |
| Média geométrica | \(4.04\times10^{-16}\) |
| Razão de risco SUR/MSE | \(2.39\times10^{-15}\) |
| Razão de risco ER/MSE | \(2.09\times10^{-15}\) |
| Decomposição centrada + DC | \(2.06\times10^{-14}\) |

Esse teste verifica a álgebra e a fusão de momentos em FP64. Ainda é necessário o teste de equivalência contra o código real do projeto, incluindo canais mal condicionados.

---

# 10. Entregável 9 — Streaming numericamente estável \(O(d_{\rm out})\)

## A. Algoritmo Chan/Welford vetorizado

A implementação precisa armazenar somente:

\[
N,\quad
\mu_y,\quad
\mu_z,\quad
M_{yy},\quad
M_{zz},\quad
M_{yz}.
\]

Os cinco últimos são vetores de dimensão \(d_{\rm out}\).

Considere dois estados \(a,b\).

Defina:

\[
N=N_a+N_b,
\]

\[
\Delta_y=\mu_{y,b}-\mu_{y,a},
\qquad
\Delta_z=\mu_{z,b}-\mu_{z,a},
\]

\[
f=\frac{N_aN_b}{N}.
\]

Atualizações:

\[
\mu_y
=
\mu_{y,a}+\frac{N_b}{N}\Delta_y,
\]

\[
\mu_z
=
\mu_{z,a}+\frac{N_b}{N}\Delta_z,
\]

\[
M_{yy}
=
M_{yy,a}+M_{yy,b}+f\Delta_y^2,
\]

\[
M_{zz}
=
M_{zz,a}+M_{zz,b}+f\Delta_z^2,
\]

\[
M_{yz}
=
M_{yz,a}+M_{yz,b}+f\Delta_y\Delta_z.
\]

Finalmente:

\[
A=M_{yy}/N,\quad
B=M_{zz}/N,\quad
C=M_{yz}/N.
\]

Essa formulação evita a subtração instável entre segundos momentos brutos e quadrados de médias.

## Implementação de referência

```python
import torch


class StreamingPairMoments:
    def __init__(self, d_out, device):
        self.n = 0

        def zeros():
            return torch.zeros(
                d_out,
                device=device,
                dtype=torch.float64,
            )

        self.my = zeros()
        self.mz = zeros()
        self.myy = zeros()
        self.mzz = zeros()
        self.myz = zeros()

    @torch.no_grad()
    def update(self, y, z):
        if y.shape != z.shape:
            raise ValueError("Incompatible paired outputs")

        d = self.my.numel()
        if y.shape[-1] != d:
            raise ValueError("Unexpected output dimension")

        y = y.reshape(-1, d).to(torch.float64)
        z = z.reshape(-1, d).to(torch.float64)

        m = y.shape[0]
        if m == 0:
            return

        by = y.mean(dim=0)
        bz = z.mean(dim=0)

        yc = y - by
        zc = z - bz

        syy = (yc * yc).sum(dim=0)
        szz = (zc * zc).sum(dim=0)
        syz = (yc * zc).sum(dim=0)

        n = self.n
        total = n + m

        dy = by - self.my
        dz = bz - self.mz

        f = (n * m) / total

        self.myy.add_(syy + f * dy.square())
        self.mzz.add_(szz + f * dz.square())
        self.myz.add_(syz + f * dy * dz)

        self.my.add_(dy * (m / total))
        self.mz.add_(dz * (m / total))

        self.n = total

    def finalize(self):
        if self.n < 2:
            raise ValueError("Insufficient samples")

        A = self.myy / self.n
        B = self.mzz / self.n
        C = self.myz / self.n

        return {
            "n": self.n,
            "mu_y": self.my.clone(),
            "mu_z": self.mz.clone(),
            "A": A,
            "B": B,
            "C": C,
        }
```

Esta é uma implementação de referência para integração e testes. Para produção, reduzir o tamanho dos blocos e reutilizar buffers temporários.

## O ponto crucial sobre BF16 e equivalência FP64

Existem dois testes diferentes.

### Teste 1 — Equivalência matemática estrita

Utilizar:

```python
X64 = X_bf16.to(torch.float64)
W64 = W_bf16.to(torch.float64)
Q64 = Q_reconstructed.to(torch.float64)

Y64 = X64 @ W64.T
Z64 = X64 @ Q64.T
```

A referência matricial é:

```python
Xc = X64 - X64.mean(dim=0)
Sigma = Xc.T @ Xc / Xc.shape[0]

A_ref = ((W64 @ Sigma) * W64).sum(dim=1)
B_ref = ((Q64 @ Sigma) * Q64).sum(dim=1)
C_ref = ((W64 @ Sigma) * Q64).sum(dim=1)
```

Comparar com o streaming aplicado a `Y64`, `Z64`.

Esse teste valida:

\[
\operatorname{Var}(Xw)=w^\top\Sigma w
\]

e:

\[
\operatorname{Cov}(Xw,Xq)=w^\top\Sigma q.
\]

### Teste 2 — Equivalência operacional

Se a GPU calcula:

```python
Y = X_bf16 @ W_bf16.T
Z = X_bf16 @ Q_bf16.T
```

e posteriormente converte as saídas para FP64, já ocorreu arredondamento durante a formação de Y e Z.

O acumulador FP64 preserva a qualidade estatística dos valores recebidos. Ele não recupera os bits perdidos anteriormente.

Portanto, comparar:

1. Streaming FP64 versus momentos diretos FP64 das mesmas saídas.
2. Fatores operacionais versus referência de produtos FP64.
3. Impacto na PPL e KL das diferenças operacionais.

Não exigir igualdade bit a bit entre operações matematicamente equivalentes com ordens de redução distintas.

## Critérios P0 de aprovação

| Teste | Critério proposto |
|---|---|
| Momentos FP64 bem condicionados | `rtol=1e-10`, tolerância absoluta escalada |
| Fatores FP64 bem condicionados | `rtol=1e-10` |
| Particionamentos diferentes | Mesmos critérios |
| Identidade com \(\gamma=1,\delta=0\) | Mesmo caminho numérico da baseline |
| Canais degenerados | Fallback explícito e contagem correta |
| NaN e Inf | Nenhum aceito silenciosamente |
| Comparação operacional | Reportar quantis e impacto em NLL |
| Estado persistente | Crescimento linear em \(d_{\rm out}\) |

Para covariâncias próximas de zero, usar erro absoluto normalizado por \(\sqrt{AB}\). Para fatores mal condicionados, reportar o condicionamento e avaliar separadamente.

Testar dados sintéticos com:

```text
rho = 1, 0.999999, 0.99, 0.9, 0.5, 0.01, 0, -0.5
médias grandes
variâncias muito pequenas
canais constantes
último lote parcial
lotes unitários
ordens alternativas de fusão
```

## Complexidade e memória

| Método | Estado estatístico |
|---|---|
| Covariância explícita | \(O(d_{\rm in}^2)\) |
| Streaming proposto | \(O(d_{\rm out})\) |

Em FP64, cinco vetores de saída consomem:

\[
40d_{\rm out}\ \text{bytes}.
\]

| Dimensão | \(\Sigma\) FP64 quadrada | Streaming com mesma dimensão |
|---:|---:|---:|
| 4.096 | 128 MiB | 160 KiB |
| 8.192 | 512 MiB | 320 KiB |
| 16.384 | 2 GiB | 640 KiB |

A afirmação \(O(d_{\rm out})\) aplica-se ao estado persistente dos momentos por projeção. Os buffers temporários dependem do tamanho de lote, e os produtos lineares continuam tendo custo computacional próprio.

### Implementação eficiente na RTX 5090

Eu não utilizaria GEMMs FP64 em todas as projeções durante toda a calibração sem antes medir o custo.

Recomendação:

- FP64 completo para os testes de equivalência, em subconjuntos representativos.
- Produtos operacionais em precisão validada.
- Acumulação e fusão dos momentos em FP64.
- Blocos de 128–512 tokens, ajustados por benchmark.
- Processar uma camada ou pequeno conjunto de projeções por vez.
- Reutilizar saídas do professor quando numericamente compatíveis.
- Medir pico real de memória e tempo de calibração.

O paper pode reivindicar a redução assintótica de memória após a validação. A ausência de overhead mensurável de inferência exige benchmark do caminho implantado.

---

# 11. Matriz consolidada — Uma RTX 5090 em 2–4 horas

## 11.1. Células de desenvolvimento

| ID | Modelo | Rotação | Solver | Finalidade |
|---|---|---|---|---|
| A | Qwen-3B | Had128 | GPTQ | Bitwidth e referência |
| B | Qwen-3B | Had128 | QP | Mecanismo principal |
| C | Qwen-3B | Unrot | QP | Falsificação principal |
| D | Llama-3B | Had128 | GPTQ | Generalização entre famílias |
| E | Qwen-7B | Unrot | QP | Reprodução da falha crítica |
| F | Qwen-7B | Had128 | QP | Controle pareado de rotação |

Não repetiria JARQ e JointQ-Affine em toda a Fase 3. Os resultados fornecidos da Fase 2B já justificam utilizá-los na discussão de compatibilidade com diferentes solvers.

Se houver orçamento, uma verificação de streaming em um deles agrega valor com custo limitado.

## 11.2. Cobertura

| Entregável | A | B | C | D | E | F |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Bias | | ✓ | ✓ | ✓ | ✓ | ✓ |
| Transferência | | ✓ | ✓ | ✓ | ✓ | |
| Projeções | | ✓ | ✓ | ✓ | | |
| Temperatura | | ✓ | | ✓ | ◇ | ✓ |
| Sweep \(p\) | | ✓ | ✓ | ✓ | | ✓ |
| Bitwidth | ✓ | | | ✓ | | |
| DC/outliers | | ✓ | ✓ | | ✓ | |
| Identidades | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Streaming | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

◇ representa extensão condicionada ao orçamento.

## 11.3. Avaliação em duas etapas

### Screening exploratório

- Calibração inicial de 32 janelas de 2.048 tokens.
- Validação de 8–16 janelas fixas por domínio.
- Mesmas janelas para todas as variantes.
- Diagnósticos de estabilidade cumulativa em 8, 16 e 32 janelas.
- Resultados explicitamente identificados como screening.

### Verificação principal de desenvolvimento

- Calibração de 64–128 janelas, conforme estabilidade.
- WT2 test integral para os contrastes centrais.
- Subconjunto C4 maior, fixado antes da avaliação.
- Bootstrap pareado apenas sobre resultados com quantidade suficiente de blocos.

Não apresentar testes de significância baseados em oito janelas como evidência confirmatória.

## 11.4. Orçamento de execução

| Etapa | Orçamento-alvo |
|---|---:|
| Auditoria e equivalência numérica | 8 min |
| Carregamento, momentos e cache | 25 min |
| Bias e investigação unrotated | 30 min |
| Transferência | 20 min |
| Projeções | 22 min |
| Sweep refinado | 20 min |
| Temperatura e ranking | 15 min |
| INT3 e INT4 | 35 min |
| Intervenções seletivas | 15 min |
| Avaliação ampliada e bootstrap | 25 min |
| Margem operacional | 15 min |
| **Total planejado** | **230 min** |

Esses tempos são alocações de orçamento, ainda sem benchmark da máquina. O maior risco é a construção dos artefatos INT3/4 caso não estejam disponíveis offline.

### Gate de runtime

Antes da bateria inteira, medir o custo real de:

```text
Uma camada de calibração
Um forward de 2.048 tokens no 3B
Um forward de 2.048 tokens no 7B
Uma avaliação de variante
Uma construção de artefato INT3/4
```

Estimar:

\[
t_{\rm total}
=
\sum_c
\left[
t_{\rm load,c}
+t_{\rm quant,c}
+t_{\rm stats,c}
+n_{\rm eval,c}t_{\rm eval,c}
\right].
\]

Se a estimativa superar 240 minutos, reduzir primeiro as avaliações exploratórias de 7B, reutilizar momentos, diminuir o screening e preservar pelo menos uma execução de cada entregável obrigatório.

Nunca substituir uma célula por outra em função da direção do resultado.

---

# 12. Checkpoints JSON atômicos e reprodutibilidade

Estrutura recomendada:

```text
phase3/
├── configs/
│   ├── dev_matrix.json
│   ├── data_manifest.json
│   └── numerical_policy.json
├── src/
│   ├── streaming_moments.py
│   ├── gain_family.py
│   ├── interventions.py
│   ├── evaluation.py
│   ├── temperature.py
│   └── paired_bootstrap.py
├── tests/
│   ├── test_sigma_equivalence.py
│   ├── test_gain_identities.py
│   ├── test_bias_identity.py
│   └── test_evaluation_identity.py
├── artifacts/
│   ├── moments/
│   ├── per_window_losses/
│   └── checkpoints/
├── reports/
│   ├── phase3_results.csv
│   └── phase3_diagnostics.json
├── CONFIRMATORY_PROTOCOL.md
└── paper/
    └── icml2027/
        └── main.tex
```

### Escrita atômica de referência

```python
import json
import os
import tempfile
from pathlib import Path


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp = tempfile.mkstemp(
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                obj,
                f,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp, path)

        dir_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
```

### Campos mínimos

```json
{
  "schema_version": 1,
  "phase": "3",
  "status": "completed",
  "cell_id": "C",
  "model": "Qwen2.5-3B",
  "rotation": "unrot",
  "solver": "global_scale_qp",
  "bits": 2,
  "variant": "C_SUR_bias",
  "p": 1.0,
  "calibration_domain": "C4",
  "evaluation_domain": "WT2",
  "git_commit": null,
  "config_sha256": null,
  "codes_sha256": null,
  "scales_sha256": null,
  "tokens_sha256": null,
  "moments_sha256": null,
  "n_valid_tokens": null,
  "sum_nll": null,
  "top1_correct": null,
  "teacher_agreement_count": null,
  "temperature": 1.0,
  "degenerate_channels": null,
  "clamped_channels": null,
  "runtime_seconds": null,
  "peak_memory_bytes": null
}
```

Os valores `null` acima são placeholders do esquema, que devem ser preenchidos para uma execução válida.

Guardar perdas por janela em arquivos binários separados com hash associado. Não serializar grandes tensores diretamente em JSON.

Ao retomar, aceitar um checkpoint somente se coincidirem os hashes da configuração, dos dados, do artefato e da implementação relevante.

---

# 13. Entregável 10 — Rascunho de `CONFIRMATORY_PROTOCOL.md`

Minha recomendação é um desenho confirmatório conservador, com uma única família de hipóteses primárias e nenhuma busca de hiperparâmetros nos modelos reservados.

O conteúdo abaixo constitui uma proposta de registro. Todos os campos dependentes da implementação precisam ser resolvidos na Fase 3, antes da assinatura.

---

## CONFIRMATORY_PROTOCOL.md

### 1. Status

```text
Study: Restoring Signal Gain in 2-Bit LLMs
Protocol version: 1.0
Status: DRAFT — NOT REGISTERED
Reserved-model access: BLOCKED
```

### 2. Pergunta confirmatória

C-SUR com expoente fixo \(p=1\), aplicado a códigos de 2 bits congelados, reduz a NLL em modelos de desenvolvimento independente, comparado à baseline quantizada, ER centrado e escala global de 1.05?

### 3. Modelos e configurações

| Modelo reservado | Rotação | Quantização | Calibração | Testes |
|---|---|---|---|---|
| Llama-3.1-8B | Had128 | GPTQ INT2 | C4 | WT2 e C4 |
| Qwen2.5-14B | Had128 | GPTQ INT2 | C4 | WT2 e C4 |

Usar versões base.

Escolho GPTQ como solver confirmatório principal por fornecer uma comparação comum às duas famílias. A generalização para outros solvers fica documentada pelas experiências de desenvolvimento.

Se desejarem incluir QP na confirmação, isso deve ser decidido antes do registro e acompanhado da expansão explícita da família de testes.

### 4. Intervenções congeladas

| Variante | Definição |
|---|---|
| Base | \(\gamma=1\) |
| Global | \(\gamma=1.05\) |
| ER-cent | \(\gamma=\sqrt{A/B}\) |
| C-SUR | \(\gamma=A/C\) |

Todas com:

- Mesmo artefato quantizado por modelo.
- Mesmos códigos e escalas iniciais.
- Mesmas sete projeções.
- Bias nativo preservado.
- Sem bias corretivo adicional.
- \(T=1\).
- Sem busca de \(p\).
- Sem seleção de camadas.
- Sem tuning após acesso aos modelos reservados.

A inclusão de bias como variante confirmatória adicional deve ser decidida exclusivamente com evidência de desenvolvimento e antes da assinatura.

### 5. Política numérica

Proposta inicial:

\[
A_j>10^{-12}\overline A_{\rm module},
\]

\[
B_j>10^{-12}\overline B_{\rm module},
\]

\[
C_j>0.
\]

Se não satisfeitas, utilizar identidade naquele canal e registrar o evento.

- Sem clipping de fatores no método principal proposto.
- Falhas não finitas interrompem a célula.
- Violações numéricas relevantes de Cauchy–Schwarz interrompem a célula.
- Nenhuma exclusão posterior de canais com base em métricas de teste.
- Precisão operacional e fallback final congelados após as verificações da Fase 3.

### 6. Dados

Proposta para congelamento:

| Uso | Amostras |
|---|---|
| Calibração C4 | 128 janelas de 2.048 tokens |
| Avaliação WT2 | Teste integral |
| Avaliação C4 | 256 janelas de até 2.048 tokens |

Os documentos e o algoritmo de construção das janelas serão congelados antes do acesso.

Registrar:

- Revisões dos corpora.
- Hash dos textos e identificadores.
- Ordem dos documentos.
- Separadores e normalização textual.
- Política de BOS/EOS.
- Comprimento de contexto.
- Tratamento da última janela.
- Máscaras e padding.
- Algoritmo de amostragem.
- Deduplicação entre calibração e teste.
- Semente mestra proposta `3407`.

Os hashes dos tokens específicos dos modelos reservados serão produzidos somente após o registro, por um pipeline já congelado.

Declarar explicitamente que os corpora WT2 e C4 foram utilizados durante o desenvolvimento. A confirmação mede generalização entre modelos reservados. Não constitui uma descoberta em corpora inteiramente inéditos.

### 7. Métrica primária

\[
L=\frac{\sum_t\ell_t}{N_{\rm valid}}.
\]

Para cada modelo \(m\), corpus \(d\) e controle \(c\):

\[
D_{m,d,c}
=
L_{\rm SUR}-L_c.
\]

Hipóteses unilaterais:

\[
H_0:D_{m,d,c}\geq0,
\]

\[
H_1:D_{m,d,c}<0.
\]

A família contém:

\[
2\ {\rm modelos}
\times
2\ {\rm corpora}
\times
3\ {\rm controles}
=
\boxed{12\ {\rm contrastes}}.
\]

### 8. Métricas secundárias

- PPL.
- KL entre professor FP16 e modelo quantizado.
- Top-1 de próximo token.
- Concordância argmax com o professor.
- Distribuição de \(\gamma\).
- Canais degenerados.
- Memória e tempo de calibração.

As métricas secundárias são descritivas, exceto se uma família inferencial secundária for especificada antes do registro.

### 9. Bootstrap pré-especificado

Proposta para validação na Fase 3:

```text
Método: circular paired moving-block bootstrap
Unidade: janela de avaliação
Comprimento do bloco: 8 janelas
Reamostragens: 49.999
Gerador: NumPy PCG64
Seed: 271828
Teste: unilateral
FWER: 0.05
Correção: Holm
IC: 95% bilateral básico
```

Validar o comprimento do bloco através da estrutura de dependência observada exclusivamente no desenvolvimento, antes de congelá-lo.

Para janelas com tamanhos diferentes, calcular a diferença pela razão entre somas de perdas e contagens.

Em cada reamostragem, utilizar os mesmos índices para todas as variantes.

Para o bootstrap centrado sob a hipótese nula:

\[
p=
\frac{
1+\sum_{b=1}^{B}
\mathbf 1[D_b^*-D\leq D]
}{
B+1
}.
\]

O IC básico marginal é:

\[
\left[
D-q_{0.975}(D^*-D),
D-q_{0.025}(D^*-D)
\right].
\]

A correção de Holm aplica-se aos 12 p-values. Os intervalos marginais devem ser identificados como tais.

Quando a quantidade de blocos independentes efetivos for insuficiente, registrar inferência insuficiente. O bootstrap não sustenta generalização sobre uma população de arquiteturas ou sementes com apenas dois modelos reservados.

### 10. Critério de sucesso confirmatório

**Sucesso integral**

Todos os 12 contrastes apresentam:

\[
D_{m,d,c}<0
\]

e:

\[
p_{\rm Holm}\leq0.05.
\]

**Resultado parcial**

Alguns contrastes satisfazem os critérios. Publicar a matriz completa e limitar as conclusões aos contrastes sustentados.

**Falha de replicação integral**

Qualquer contraste obrigatório que não satisfaça o critério impede a declaração de sucesso integral.

Não substituir retrospectivamente o baseline principal pelo controle mais conveniente.

### 11. Falhas e retomadas

- Uma retomada automática permitida para falha externa ou de I/O, preservando artefatos e configurações.
- OOM, NaN ou incompatibilidade de integridade são registrados como falhas.
- Nenhuma alteração adaptativa orientada pelos resultados.
- Batch, microbatch e política de memória definidos antes do registro.
- Preservar todas as tentativas.
- Não substituir um modelo reservado por outro.

### 12. Regra de acesso e cegamento

Antes de qualquer acesso aos modelos reservados:

- [ ] Protocolo completo.
- [ ] Manuscrito inicial criado.
- [ ] Matriz experimental congelada.
- [ ] Configuração do solver congelada.
- [ ] Identificação imutável dos modelos definida a partir de informações já disponíveis.
- [ ] Política de precisão congelada.
- [ ] Manifestos de calibração e teste congelados.
- [ ] Bootstrap testado em desenvolvimento.
- [ ] Scripts de análise e geração de tabelas congelados.
- [ ] Testes de identidade e equivalência aprovados.
- [ ] Commit limpo registrado.
- [ ] Hash SHA-256 do pacote completo registrado.
- [ ] Autores e data UTC registrados.
- [ ] Registro com anterioridade verificável concluído.
- [ ] Verificação automática de integridade antes da liberação do executor.

Proponho ainda que as métricas dos modelos reservados permaneçam ocultas até a conclusão da matriz ou a ocorrência de uma falha terminal documentada.

Um arquivo Markdown local, isoladamente, não estabelece anterioridade verificável.

Qualquer mudança após o primeiro acesso precisa ser documentada como desvio e suas análises identificadas separadamente como exploratórias.

---

# 14. Esqueleto inicial do manuscrito ICML 2027

Criar o documento antes da liberação da Fase 4, preservando os espaços destinados aos resultados confirmatórios.

```latex
\documentclass{article}
\usepackage{amsmath,amssymb,booktabs}

\title{Restoring Signal Gain in 2-Bit LLMs
with Frozen Quantization Codes}

\author{Anonymous Authors}

\begin{document}
\maketitle

\begin{abstract}
We investigate whether restoring the linear gain
of quantized projections improves language modeling
when discrete quantization codes remain fixed.
We derive a family of closed-form corrections
connecting least-squares fitting, variance matching,
and unit-gain restoration.
% Insert registered estimates after confirmation.
\end{abstract}

\section{Introduction}

\section{Related Work}

\section{Signal Gain in Quantized Projections}

\subsection{Centered Signal Geometry}

\subsection{A Unified Family of Corrections}

\subsection{The Cost of Unit-Gain Restoration}

\subsection{Mean Error and Affine Correction}

\section{Streaming Estimation}

\subsection{Stable Paired Moment Accumulation}

\subsection{Computational Complexity}

\subsection{Numerical Equivalence}

\section{Development Experiments}

\subsection{Experimental Setup}

\subsection{Frozen-Code Baselines}

\subsection{Projection-Level Ablations}

\subsection{Domain Transfer}

\subsection{Temperature and Ranking Controls}

\subsection{Bitwidth Scaling}

\subsection{Unrotated Failure Cases}

\section{Pre-Registered Replication}

% Registration identifier.
% Frozen experimental design.
% Complete results after unblinding.

\section{Limitations and Broader Impact}

\section{Conclusion}

\appendix

\section{Proofs}

\section{Numerical Validation}

\section{Complete Experimental Results}

\section{Reproducibility Details}

\end{document}
```

Utilizar inicialmente uma classe LaTeX genérica e migrar posteriormente para o template oficial aplicável ao ICML 2027.

## Figuras prioritárias

| Figura | Conteúdo | Função científica |
|---|---|---|
| Fig. 1 | Geometria de MSE, ER e SUR | Introduzir a contribuição teórica |
| Fig. 2 | Ganho funcional e erro em função de \(p\) | Demonstrar o trade-off |
| Fig. 3 | NLL versus \(p\), com WT2 e C4 | Verificar robustez empírica |
| Fig. 4 | Decomposição DC e falha unrotated | Mostrar limites e falsificação |
| Fig. 5 | Ganho e correlação em INT2/3/4 | Delimitar o regime de aplicabilidade |
| Fig. 6 | Transferência \(\gamma_S/\gamma_T\) | Demonstrar estabilidade |
| Fig. 7 | Memória de calibração medida | Validar contribuição de engenharia |

## Tabelas prioritárias

1. Resultados confirmatórios completos.
2. Comparações contra solvers e controles da Fase 2B.
3. Bias e falha unrotated.
4. Temperatura, top-1 e concordância.
5. Ablações por projeção.
6. Equivalência numérica e consumo de recursos.

---

# 15. Critérios finais de encerramento da Fase 3

| Gate | Condição de encerramento |
|---|---|
| G0 | Diferença de baseline Llama reconciliada |
| G1 | Direção e composição dos testes da Fase 2B auditadas |
| G2 | Identidades matemáticas verificadas no código real |
| G3 | Streaming FP64 equivalente à referência \(\Sigma\) |
| G4 | Bias-only, ER+bias e SUR+bias avaliados |
| G5 | Transferência bidirecional concluída |
| G6 | Seis grupos de projeção avaliados |
| G7 | Controle de temperatura e ranking concluído |
| G8 | Sweep incluindo \(p=-1\) concluído |
| G9 | INT2/3/4 avaliados |
| G10 | Diagnóstico DC e intervenções em canais extremos concluídos |
| G11 | Resultados negativos preservados |
| G12 | Manuscrito inicial e protocolo completos |
| G13 | Registro verificável concluído antes do acesso reservado |

Um experimento que falsifica nossa hipótese conta como experimento concluído. O gate exige integridade metodológica, independentemente da direção dos resultados.

---

# 16. Minha recomendação científica final para a Antigravity

Eu estruturaria o artigo em torno de três contribuições.

### Contribuição 1 — Teórica

Uma família unificada que conecta mínimos quadrados, restauração de variância e restauração de ganho funcional:

\[
\boxed{
\gamma(p)=
\frac{\sigma_y}{\sigma_z}\rho^{-p},
\qquad
a_{\rm corrected}(p)=\rho^{1-p}.
}
\]

Com uma caracterização exata do custo local:

\[
\boxed{
R_{\rm SUR}/R_{\rm MSE}=1/\rho^2.
}
\]

### Contribuição 2 — Empírica

Investigar se a restauração do ganho funcional melhora a modelagem de linguagem sob códigos congelados, incluindo controles contra temperatura, escala global, momento DC, transferência de domínio e efeitos de projeção.

O resultado unrotated deve permanecer no corpo principal caso seja reproduzido. Ele ajuda a estabelecer o domínio de validade do método.

### Contribuição 3 — Algorítmica

Estimar os fatores por momentos pareados em streaming, com estado estatístico linear em \(d_{\rm out}\), sem materializar a covariância completa de entrada.

---

**A afirmação científica que os resultados atuais justificam investigar é a seguinte:**

> A restauração do ganho funcional constitui um objetivo distinto da minimização do erro quadrático local. Em LLMs de 2 bits, essa distinção pode ter consequências relevantes para a qualidade global do modelo, especialmente em regimes de quantização com rotação.

A Fase 3 deve determinar até onde essa afirmação resiste às tentativas de falsificação. A Fase 4 deverá medir sua replicabilidade sob um protocolo congelado.

Até lá, manter abertas as três questões fundamentais: a explicação causal completa, a localização do ótimo contínuo de perplexidade e o overhead efetivamente medido de inferência.