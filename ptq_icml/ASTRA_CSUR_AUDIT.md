# Auditoria científica — C-SUR | ICML 2027

**Parecer simulado de Area Chair, considerando a literatura disponível até 31 de dezembro de 2026.**

Minha avaliação mudou substancialmente com os resultados do C-SUR. Vocês têm agora uma contribuição experimental potencialmente publicável em uma conferência de primeira linha. Entretanto, encontrei anterioridade matemática muito mais próxima do que os trabalhos tradicionais de PTQ sugerem.

A principal ameaça à submissão deixou de ser a qualidade dos resultados experimentais e passou a ser **a delimitação precisa da novidade científica**.

| Dimensão | Avaliação atual |
|---|---|
| Originalidade da identidade matemática | 2/10 |
| Originalidade da aplicação específica a LLM W2A16 | 7,5/10 |
| Qualidade dos controles de falsificação apresentados | 8,5/10 |
| Evidência experimental de eficácia | 8/10 |
| Evidência de generalização | 5/10 |
| Potencial de impacto prático | 8,5/10 |
| **Score simulado atual** | **6/10 — Weak Accept, com ressalvas importantes** |
| **Potencial após validação completa** | **8/10 — Strong Accept, condicional** |

Essas notas são uma simulação de julgamento científico, sem pressupor uma rubrica oficial da ICML 2027.

**Limitação da auditoria:** consultei artigos e preprints pela web, incluindo os trabalhos de dezembro de 2026. A tentativa de inspeção do repositório local foi bloqueada pelo ambiente de execução, e a solicitação de acesso falhou. Também não encontrei o repositório no GitHub conectado. Portanto, auditei as fórmulas e os resultados fornecidos, sem verificar independentemente os scripts, os checkpoints ou os 116 blocos experimentais.

---

# 1. Novelty & Literature Check

## 1.1. A descoberta mais importante da auditoria

Existem **três trabalhos extremamente próximos** que precisam entrar obrigatoriamente na discussão de anterioridade.

### 🔴 A. Erez (2026) — equivalência matemática exata

[A Note on Scaling in Randomly Rotated Quantization and Its Connection to the CDEF +1 Pythagorean Relation — arXiv:2609.08759](https://arxiv.org/pdf/2609.08759)

Este é o trabalho mais perigoso para uma reivindicação de novidade teórica.

Na seção 2.2, equações (4)–(6), Uri Erez apresenta explicitamente o coeficiente de reconstrução com ganho unitário:

\[
\alpha_U=\frac{P_X}{r_{XY}}.
\]

Onde, para variáveis centralizadas,

\[
P_X=\mathbb E[X^2],
\qquad
r_{XY}=\mathbb E[XY].
\]

Substituindo

\[
X=y-\mathbb E[y],
\qquad
Y=\hat y-\mathbb E[\hat y],
\]

obtemos imediatamente:

\[
\boxed{
\alpha_U
=
\frac{\operatorname{Var}(y)}
{\operatorname{Cov}(y,\hat y)}
=
\gamma^{\mathrm{C-SUR}}
}
\]

**É exatamente a mesma identidade.**

O artigo também apresenta a decomposição em sinal e ruído ortogonal, a relação com a solução MMSE e a interpretação geométrica pitagórica. Além disso, distingue explicitamente ganho unitário de ausência de viés condicional.

A linhagem remonta à teoria clássica de processamento estatístico de sinais e comunicações, passando também por [EDEN, ICML 2022](https://proceedings.mlr.press/v162/vargaftik22a).

**Consequência editorial:** eu rejeitaria uma submissão que apresentasse essa identidade como um novo teorema fundamental de quantização sem reconhecer essa literatura.

O espaço de contribuição permanece na adaptação operacional ao problema específico de quantização de pesos de Transformers.

---

### 🔴 B. Song et al. (2026) — sobreposição conceitual e experimental muito alta

[Bits Are Cheap, Dimensions Are Not: Compression Hurts Language Models by Erasing Their Own Signal — arXiv:2612.43177](https://arxiv.org/pdf/2612.43177)

Submetido em **27 de dezembro de 2026**.

Este trabalho antecipa uma parcela significativa da narrativa científica proposta.

A equação (1) do artigo decompõe representações comprimidas em subespaços:

\[
\hat x_k=(1-a_k)x_k+n_k,
\]

com

\[
1-a_k=
\frac{\mathbb E\langle\hat x_k,x_k\rangle}
{\mathbb E\|x_k\|^2}.
\]

Para um subespaço unidimensional centralizado:

\[
1-a_i=
\frac{\operatorname{Cov}(y_i,\hat y_i)}
{\operatorname{Var}(y_i)}.
\]

Logo,

\[
\boxed{\gamma_i^{\mathrm{C-SUR}}=\frac1{1-a_i}}
\]

A equivalência é direta.

O artigo também demonstra que:

- Aumentar MSE pode reduzir significativamente KL.
- Quantizadores MSE-ótimos podem atenuar o sinal original.
- Erros alinhados com o sinal têm consequências diferentes de ruído ortogonal.
- Restaurar amplitude pode melhorar o comportamento funcional.
- A escala de ganho unitário surge como limite de uma penalização anisotrópica.

Na seção 5, os autores aplicam uma correção \(1/(1-D_b)\) aos valores de KV cache.

### O que permanece diferente?

| Aspecto | Song et al. | C-SUR proposto |
|---|---|---|
| Objeto principal | Representações internas e KV cache | Pesos quantizados de projeções lineares |
| Granularidade | Subespaços e blocos comprimidos | Canal de saída individual |
| Estatística operacional | Atenuação de representações e distorção por bit | Covariância empírica entre saídas FP e quantizadas |
| Quantizador | Diversos compressores | GPTQ e refinamento de escalas INT2 |
| Implementação | Reconstrução de representações e KV | Reparametrização offline das escalas de pesos |
| Códigos INT2 congelados de todas as projeções | Não é o experimento central | Sim |
| Comparação Full-H, Diag-H, rotações e escala global | Não é a contribuição central | Sim |

**Meu julgamento:** sobreposição conceitual muito alta, com espaço real para uma contribuição metodológica e experimental distinta.

Uma frase como *“we are the first to discover that quantization erases signal and that restoring it improves language models”* já está comprometida.

---

### 🔴 C. Tepper et al. (2026) — a família MSE, ER e SUR já aparece na literatura

[Fix the Code, Tune the Gain: A Gain–Shape Family for Embedding Quantization — arXiv:2612.17676](https://arxiv.org/abs/2612.17676)

Esse trabalho coloca três critérios na mesma família geométrica:

1. Ganho de projeção que minimiza MSE.
2. Ganho que preserva a norma.
3. Ganho que remove o viés de produtos internos.

Também observa que os códigos podem permanecer fixos enquanto o ganho é escolhido segundo diferentes objetivos.

Essa é precisamente a estrutura geométrica que vocês estão explorando em um espaço induzido pela covariância das ativações.

A transformação

\[
u=\Sigma^{1/2}w,
\qquad
v=\Sigma^{1/2}q
\]

converte o problema de vocês em um problema euclidiano de ganho e direção:

\[
\gamma_{\mathrm{C-SUR}}
=
\frac{\|u\|^2}{u^\top v}.
\]

Portanto, a família matemática também possui anterioridade muito forte.

A diferença científica relevante é que Tepper et al. trabalham com reconstrução de embeddings para recuperação de informação. Vocês investigam a propagação funcional de erros em Transformers quantizados integralmente.

---

## 1.2. Um precedente adicional que merece atenção

### 🟠 PTQD — NeurIPS 2023

[PTQD: Accurate Post-Training Quantization for Diffusion Models](https://papers.nips.cc/paper_files/paper/2023/file/2aab8a76c7e761b66eccaca0927787de-Paper-Conference.pdf)

Embora anterior ao intervalo solicitado, é relevante demais para ser ignorado.

Na seção 4.2.1, o artigo modela o erro de quantização como

\[
\Delta y=ky+\epsilon,
\]

com ruído residual descorrelacionado.

A correção proposta divide a saída quantizada por \(1+k\).

Quando \(k\) é estimado pela regressão centralizada do erro sobre o sinal original:

\[
k=
\frac{\operatorname{Cov}(y,\hat y-y)}
{\operatorname{Var}(y)},
\]

então

\[
\frac1{1+k}
=
\frac{\operatorname{Var}(y)}
{\operatorname{Cov}(y,\hat y)}.
\]

Outra equivalência algébrica.

Existe uma diferença importante: PTQD restringe \(k\geq0\) na implementação, descartando precisamente o regime de atenuação negativa que motiva a amplificação no C-SUR.

Ainda assim, é um precedente direto de correção do erro correlacionado em PTQ.

---

## 1.3. Auditoria dos trabalhos específicos de LLM PTQ

| Trabalho | Sobreposição com C-SUR | Avaliação |
|---|---|---|
| [Norm Tweaking](https://arxiv.org/pdf/2309.02784) | Alinhamento de média e variância por canal mediante ajuste de normalizações | Parcial, relevante para ER centralizado |
| [LRQuant — ACL 2024](https://aclanthology.org/2024.acl-long.122/) | Otimização baseada em similaridade cosseno entre saídas | Parcial, preservação direcional |
| [Qronos](https://arxiv.org/abs/2505.11695) | Compensação dos erros acumulados e otimização de quantização | Complementar |
| [GPTQv2 / GPTAQ](https://arxiv.org/abs/2504.02692) | Calibração assimétrica utilizando saídas FP de referência | Complementar e baseline importante |
| [Q-VLM](https://arxiv.org/abs/2410.08119) | Dependências entre camadas e reconstrução multimodal | Baixa |
| [MagR](https://arxiv.org/abs/2406.00800) | Redução de magnitude mediante regularização dos pesos | Baixa |
| [SpinQuant](https://arxiv.org/abs/2405.16406) | Rotações aprendidas | Complementar |
| [QuaRot](https://arxiv.org/abs/2404.00456) | Invariância computacional e rotações Hadamard | Complementar |
| [QuIP#](https://arxiv.org/abs/2402.04396) | Incoerência, Hadamard e quantização vetorial | Complementar |
| [BASE-Q](https://arxiv.org/html/2506.15689v1) | Correção de médias e restauração da energia perdida pelo clipping | Alta proximidade motivacional |
| [D²Quant](https://arxiv.org/abs/2602.02546) | Correção de desvios de ativações e deslocamento de média | Relevante para o controle DC |
| [PiSO](https://arxiv.org/abs/2606.10890) | Otimização fechada de escalas segundo reconstrução de saída | Baseline matemático importante |
| [DRQ](https://arxiv.org/abs/2610.11226) | Menor erro de reconstrução pode piorar a qualidade, inclusive na calibração | Alta sobreposição com P0.1 |
| [ReCast](https://arxiv.org/abs/2612.19368) | Reotimização de escalas com códigos inteiros congelados | Alta proximidade operacional |
| [KronQ](https://arxiv.org/abs/2607.07964) | Sensibilidade da saída e covariância dos gradientes | Alternativa teórica relevante |

### Veredito de novidade

**Não encontrei, entre os trabalhos consultados, uma publicação de LLM weight-only PTQ que estabeleça exatamente a combinação completa de vocês:**

- Covariância centralizada das ativações.
- Correção individual por canal de saída.
- Ganho unitário calculado entre pesos FP e pesos dequantizados.
- Aplicação posterior à quantização INT2.
- Códigos congelados.
- Absorção da correção nos parâmetros de dequantização existentes.
- Validação sistemática contra restauração de energia, diferentes bases e escalas globais.

Isso constitui uma reivindicação de novidade plausível, sujeita à possibilidade de trabalhos não indexados ou não identificados pela pesquisa.

**Já a fórmula, a decomposição ortogonal e a interpretação de ganho unitário possuem anterioridade inequívoca.**

---

# 2. Auditoria matemática do C-SUR

## 2.1. Formulação rigorosa

Para uma linha de uma projeção linear, sejam

\[
y=w^\top x,
\qquad
z=q^\top x,
\]

onde \(q\) representa a linha de pesos já dequantizada, antes da correção.

Defina

\[
\mu=\mathbb E[x],
\qquad
\Sigma=\operatorname{Cov}(x),
\]

e

\[
A=w^\top\Sigma w,\qquad
B=q^\top\Sigma q,\qquad
C=w^\top\Sigma q.
\]

Assuma inicialmente

\[
A>0,\qquad B>0,\qquad C>0.
\]

Defina ainda

\[
\rho=\frac{C}{\sqrt{AB}}=\cos\theta,
\qquad
r=\sqrt{\frac BA}.
\]

Assim, para as variáveis centralizadas

\[
Y=y-\mathbb E[y],
\qquad
Z=z-\mathbb E[z],
\]

a decomposição ortogonal é

\[
Z=\frac CA Y+\eta,
\]

onde

\[
\mathbb E[Y\eta]=0
\]

e

\[
\operatorname{Var}(\eta)
=B-\frac{C^2}{A}
=B(1-\rho^2).
\]

Após multiplicar a saída por \(s\):

\[
sZ=\beta(s)Y+s\eta,
\]

com

\[
\boxed{\beta(s)=s\frac CA=sr\rho.}
\]

A derivação está correta e não depende de gaussianidade, independência do erro ou invertibilidade de \(\Sigma\).

---

## 2.2. As três soluções exatas

O erro quadrático centralizado normalizado é

\[
\mathcal D(s)
=
\frac{\mathbb E[(sZ-Y)^2]}{A}.
\]

Expandindo:

\[
\mathcal D(s)
=1-2sr\rho+s^2r^2.
\]

Completando quadrados:

\[
\boxed{
\mathcal D(s)
=
1-\rho^2+(sr-\rho)^2.
}
\]

Essa identidade fornece toda a comparação.

| Critério | Escala ótima ou definida | Ganho \(\beta\) | Variância relativa | MSE centralizado relativo |
|---|---:|---:|---:|---:|
| MSE centralizado | \(\frac{\rho}{r}=\frac CB\) | \(\rho^2\) | \(\rho^2\) | \(1-\rho^2\) |
| ER centralizado | \(\frac1r=\sqrt{A/B}\) | \(\rho\) | \(1\) | \(2(1-\rho)\) |
| C-SUR | \(\frac1{r\rho}=\frac AC\) | \(1\) | \(1/\rho^2\) | \(\frac{1-\rho^2}{\rho^2}\) |

Em termos do ângulo \(\theta\):

\[
\boxed{\mathcal D_{\mathrm{MSE}}=\sin^2\theta}
\]

\[
\boxed{\mathcal D_{\mathrm{ER}}=4\sin^2(\theta/2)}
\]

\[
\boxed{\mathcal D_{\mathrm{C-SUR}}=\tan^2\theta}
\]

A comparação é exata.

### Penalidade relativa de ER sobre MSE

\[
\frac{\mathcal D_{\mathrm{ER}}}
{\mathcal D_{\mathrm{MSE}}}-1
=
\boxed{\frac{1-\rho}{1+\rho}}
=
\tan^2(\theta/2).
\]

Isso corresponde ao resultado de P0.2, desde que as escalas e a avaliação utilizem a mesma geometria.

### Penalidade relativa de C-SUR sobre MSE

\[
\frac{\mathcal D_{\mathrm{C-SUR}}}
{\mathcal D_{\mathrm{MSE}}}-1
=
\boxed{\frac{1-\rho^2}{\rho^2}}
=
\tan^2\theta.
\]

### Penalidade relativa de C-SUR sobre ER

\[
\frac{\mathcal D_{\mathrm{C-SUR}}}
{\mathcal D_{\mathrm{ER}}}-1
=
\boxed{\frac{1+\rho}{2\rho^2}-1}.
\]

Para ângulos pequenos:

\[
\frac{\mathcal D_{\mathrm{ER}}}
{\mathcal D_{\mathrm{MSE}}}-1
\approx \frac{\theta^2}{4},
\]

\[
\frac{\mathcal D_{\mathrm{C-SUR}}}
{\mathcal D_{\mathrm{MSE}}}-1
\approx \theta^2.
\]

Portanto, a penalidade relativa de C-SUR é assintoticamente quatro vezes a de ER.

Isso produz uma previsão quantitativa imediatamente verificável.

---

## 2.3. O caso numérico que explica o aparente ótimo global de 1,04

Considere \(\rho=0{,}98\), próximo dos valores observados nos experimentos.

Assuma que o ponto de partida seja a solução MSE centralizada ao longo da direção fixa.

Nesse caso, \(r=\rho\).

| Quantidade | MSE | ER centralizado | C-SUR |
|---|---:|---:|---:|
| Fator aplicado | 1,00000 | 1,02041 | 1,04123 |
| Ganho do sinal | 0,9604 | 0,9800 | 1,0000 |
| Variância relativa | 0,9604 | 1,0000 | 1,04123 |
| MSE normalizado | 0,03960 | 0,04000 | 0,04123 |
| Penalidade sobre MSE | 0% | 1,01% | 4,12% |

**Esse é um resultado mecanisticamente interessante.**

O ótimo empírico global de aproximadamente 1,04 pode emergir naturalmente da diferença entre restauração de energia e restauração de ganho.

Para \(\rho=0{,}9807\), sob as mesmas hipóteses:

\[
c_{\mathrm{ER}}\approx1{,}01968,
\]

\[
c_{\mathrm{C-SUR}}\approx1{,}03975.
\]

Isso é extremamente consistente com a observação experimental fornecida.

Entretanto, há dois cuidados:

1. É necessário medir \(\rho_\Sigma\) centralizado. Os valores de P0.2 podem corresponder à geometria não centralizada de \(H\).
2. Aplicar essa transformação à média de \(\rho\) não fornece exatamente a média das escalas individuais.

Eu colocaria essa previsão no artigo e testaria sua precisão quantitativa em dados independentes.

---

## 2.4. Uma correção fundamental à narrativa teórica

Vocês escreveram que

> \(s_{\mathrm{MSE}}\) implica \(\beta=\rho_\Sigma^2\).

Isso é verdadeiro para o problema

\[
\min_s\mathbb E[(sZ-Y)^2].
\]

Para o problema convencional de reconstrução sem centralização,

\[
\min_s\mathbb E[(sz-y)^2],
\]

a solução é

\[
s_{\mathrm{MSE},H}
=
\frac{C+\mu_y\mu_z}{B+\mu_z^2},
\]

onde

\[
\mu_y=\mathbb E[y],\qquad
\mu_z=\mathbb E[z].
\]

Consequentemente,

\[
\beta_\Sigma(s_{\mathrm{MSE},H})
=
\frac{C(C+\mu_y\mu_z)}
{A(B+\mu_z^2)}.
\]

Em geral,

\[
\boxed{
\beta_\Sigma(s_{\mathrm{MSE},H})
\neq\rho_\Sigma^2.
}
\]

A mesma ressalva vale para ER não centralizado.

Além disso, GPTQ com damping, restrições discretas e atualizações OBS não garante estacionariedade exata na direção de escala final.

A propriedade \(r=\rho\) é exata para uma solução estacionária de escala contínua na geometria correspondente.

Para uma QP envolvendo múltiplas escalas, ela também pode surgir da estacionariedade conjunta, desde que o reescalonamento radial seja uma direção admissível e não haja regularizações ou restrições que alterem essa condição.

**Recomendação:** apresentar a identidade como uma proposição condicional e medir explicitamente seu resíduo nos quantizadores utilizados.

---

## 2.5. A palavra *unbiased* precisa de uma definição formal

O que o C-SUR garante é

\[
\operatorname{Cov}(Y,\gamma Z-Y)=0.
\]

Equivalentemente,

\[
\frac{\operatorname{Cov}(Y,\gamma Z)}
{\operatorname{Var}(Y)}=1.
\]

Ele não garante, em geral:

\[
\mathbb E[\gamma z]=\mathbb E[y],
\]

\[
\mathbb E[\gamma z\mid y]=y,
\]

ou independência entre o erro e o sinal.

Mesmo após corrigir a média, a ausência de viés condicional requer hipóteses adicionais.

Também não garante

\[
\operatorname{Cov}(\boldsymbol Y,
\gamma\boldsymbol Z-\boldsymbol Y)=0
\]

para a matriz multivariada completa. A correção por canal zera apenas os termos diagonais correspondentes.

Essa distinção é especialmente importante porque os canais interagem em atenção e MLPs.

**Eu utilizaria a expressão “unit centered linear gain” como definição principal do método.**

---

## 2.6. Fraqueza A — por que Qwen unrot perde em WT2?

Primeiro, é necessário corrigir a dimensão dessa derrota.

| Métrica | Global \(c^*\) | C-SUR | Diferença |
|---|---:|---:|---:|
| WT2 | 22,791 | 25,317 | **+11,08%** |
| C4 | 25,302 | 24,906 | −1,57% |
| KL | 0,6069 | 0,6007 | −1,02% |
| valNLL | 3,1461 | 3,1387 | −0,0074 |

A perda em WT2 é substancial.

Em NLL equivalente:

\[
\log(25{,}317/22{,}791)
\approx 0{,}1051
\]

nats por token.

Também chama a atenção o fato de ambas as configurações sem rotação perderem em WT2 para a escala global.

Minha prioridade investigativa seria:

| Hipótese | Plausibilidade |
|---|---|
| Mudança de distribuição de \(\Sigma\) | Alta |
| Amplificação inadequada da componente média | Alta |
| Canais extremos e instabilidade da razão | Alta |
| Domínio de calibração favorecer C4 | Alta |
| Interação específica com atenção e MLP | Média-alta |
| Flutuação amostral isolada | Precisa ser quantificada |

Os dados atuais não identificam qual delas domina.

### Hipótese 1 — mudança de distribuição da covariância

Seja \(S\) o domínio de calibração e \(T\) o domínio de avaliação.

Defina

\[
A_D=w^\top\Sigma_Dw,\qquad
C_D=w^\top\Sigma_Dq.
\]

A escala calibrada em \(S\) é

\[
\gamma_S=\frac{A_S}{C_S}.
\]

O ganho realizado em \(T\) será

\[
\boxed{
\beta_T(\gamma_S)
=
\frac{A_SC_T}{C_SA_T}
=
\frac{\gamma_S}{\gamma_T}.
}
\]

Essa é uma identidade de transferência particularmente útil para o artigo.

Ela permite prever quantitativamente o erro de ganho decorrente da troca de domínio.

### Hipótese 2 — overshoot da componente média

A decomposição do MSE completo é

\[
\boxed{
\mathbb E[(\gamma z-y)^2]
=
A\mathcal D(\gamma)
+
(\gamma\mu_z-\mu_y)^2.
}
\]

O C-SUR resolve a restrição de ganho centralizado, mas deixa livre o segundo termo.

A correção afim correspondente é

\[
\boxed{
\hat y_{\mathrm{affine}}
=
\mu_y+\gamma(z-\mu_z).
}
\]

Ou

\[
\hat y_{\mathrm{affine}}
=
\gamma z+b,
\qquad
b=\mu_y-\gamma\mu_z.
\]

Na distribuição de calibração, ela garante simultaneamente:

- Média correta.
- Ganho linear centralizado unitário.
- Erro centralizado ortogonal ao sinal.

E a redução de MSE completo relativamente ao C-SUR puramente multiplicativo é exatamente

\[
(\gamma\mu_z-\mu_y)^2.
\]

A versão afim pode exigir armazenamento e operações adicionais em projeções originalmente sem bias. Eu a utilizaria primeiro como controle diagnóstico.

### Uma ressalva sobre os 21% de DC

Observar

\[
\frac{\mathbb E[y]^2}{\mathbb E[y^2]}
\approx0{,}21
\]

não demonstra que a média foi preservada pela quantização.

Para isso, é preciso medir também

\[
\mu_z-\mu_y
\]

e a relação entre os ganhos da componente média e da componente variável.

Defina

\[
f=\frac{\mu_y^2}{A+\mu_y^2},
\qquad
g_{\mathrm{DC}}=\frac{\mu_z}{\mu_y}
\]

quando \(\mu_y\neq0\). O ganho não centralizado satisfaz

\[
\boxed{
\beta_H=(1-f)\beta_\Sigma+fg_{\mathrm{DC}}.
}
\]

Se \(g_{\mathrm{DC}}\approx1\) e \(\beta_\Sigma<1\), a componente média efetivamente mascara parte da atenuação variável.

Esse é o teste exato da hipótese de diluição por DC.

Também reportaria a razão agregada de energias, além da média das razões por canal. Elas podem divergir bastante na presença de outliers.

---

## 2.7. O experimento decisivo para separar domínio e média

Congelaria integralmente os códigos e os pesos dequantizados originais.

Executaria a seguinte matriz experimental no Qwen-3B unrot e no Llama-3B unrot.

| Método | Calibração C4 | Calibração WT2-train | Calibração mista |
|---|:---:|:---:|:---:|
| Baseline | ✓ | ✓ | ✓ |
| Global \(c\) | ✓ | ✓ | ✓ |
| ER centralizado | ✓ | ✓ | ✓ |
| C-SUR | ✓ | ✓ | ✓ |
| C-SUR + bias | ✓ | ✓ | ✓ |
| Apenas correção de média | ✓ | ✓ | ✓ |

Avaliar todos em WT2-test, C4 independente e um terceiro domínio.

Manter constantes orçamento de tokens, comprimentos de sequência, política de amostragem e conjunto de projeções corrigidas.

O teste ainda mais informativo consiste em cruzar independentemente a fonte de \(\Sigma\) e a fonte das médias:

\[
\hat y_{S,M}
=
\gamma_S z+\mu_{y,M}-\gamma_S\mu_{z,M}.
\]

Assim, pode-se estimar separadamente o efeito de recalibrar a covariância e o efeito de recalibrar a média.

| Resultado observado | Interpretação principal |
|---|---|
| Trocar apenas \(\Sigma\) recupera WT2 | Evidência de mudança de domínio |
| Adicionar apenas bias recupera WT2 | Evidência de erro DC |
| Ambas as intervenções ajudam | Mecanismos combinados |
| Limitar poucos ganhos extremos recupera WT2 | Instabilidade de canais específicos |
| Nenhuma intervenção funciona | Investigar interações estruturais e não linearidades |

Não usaria WT2-test para estimar os parâmetros do método principal.

---

## 2.8. Fraqueza B — `ER_centered_var` versus C-SUR

Esse é provavelmente o baseline mais importante que falta no artigo atual.

\[
\gamma_{\mathrm{ER},\Sigma}
=
\sqrt{\frac AB}.
\]

\[
\gamma_{\mathrm{C-SUR}}
=
\frac AC.
\]

Logo,

\[
\boxed{
\frac{\gamma_{\mathrm{C-SUR}}}
{\gamma_{\mathrm{ER},\Sigma}}
=
\frac1\rho.
}
\]

As consequências são:

| Propriedade | ER centralizado | C-SUR |
|---|---:|---:|
| Ganho do sinal | \(\rho\) | \(1\) |
| Variância relativa | \(1\) | \(1/\rho^2\) |
| Energia relativa do ruído ortogonal | \(1-\rho^2\) | \((1-\rho^2)/\rho^2\) |
| Média garantida | Não | Não |
| Códigos preservados | Sim | Sim |
| Necessita covariância cruzada | Não | Sim |

O C-SUR restaura a projeção do sinal às custas de amplificar também o ruído.

Existe ainda uma relação geométrica elegante:

\[
\boxed{
\gamma_{\mathrm{ER},\Sigma}^2
=
\gamma_{\mathrm{MSE},\Sigma}
\gamma_{\mathrm{C-SUR}}.
}
\]

ER é exatamente a média geométrica das outras duas escalas.

### Como interpretar os resultados futuros do Qwen-7B

- Se C-SUR superar ER centralizado consistentemente, a hipótese de ganho unitário ganha força.
- Se empatarem, a centralização pode explicar a maior parte do benefício.
- Se ER centralizado vencer, será necessário revisar a alegação de superioridade do ganho unitário.
- Se ambos perderem para uma escala global bem validada, a motivação para correção individual fica enfraquecida.

Eu replicaria `ER_centered_var` também nas seis células de 3B. Testá-lo somente nos modelos maiores deixaria aberta uma objeção evitável.

---

# 3. Veredito sobre a história experimental completa

## 3.1. Reavaliação das seis células

Recalculei todas as diferenças entre C-SUR e o melhor fator global informado.

Valores negativos favorecem C-SUR.

| Modelo | Configuração | ΔWT2 | ΔC4 | ΔKL | ΔvalNLL |
|---|---|---:|---:|---:|---:|
| Qwen-3B | Had GPTQ | −0,006 | −0,363 | −0,0165 | −0,0169 |
| Qwen-3B | Had QP | −0,260 | −0,671 | −0,0298 | −0,0304 |
| Qwen-3B | Unrot QP | +2,526 | −0,396 | −0,0062 | −0,0074 |
| Llama-3B | Had GPTQ | −1,162 | −1,627 | −0,0690 | −0,0699 |
| Llama-3B | Had QP | −1,098 | −1,226 | −0,0485 | −0,0495 |
| Llama-3B | Unrot QP | +0,516 | −2,241 | −0,0625 | −0,0619 |

Resumo:

- **24/24 melhorias sobre o baseline sem correção.**
- **22/24 melhorias sobre o fator global informado.**
- **16/16 melhorias sobre o fator global nas configurações Had128.**
- **16/16 melhorias sobre SUR não centralizado nas quatro células em que ele foi apresentado.**
- **6/6 melhorias sobre o fator global em KL, C4 e valNLL.**
- **4/6 melhorias em WT2 sobre o fator global.**

O resultado mais convincente é o comportamento do Llama-3.2-3B sob Had128, com melhoria expressiva mesmo relativamente ao fator global otimizado.

A diferença de 0,006 de WT2 no Qwen GPTQ deve ser tratada como empate prático até a obtenção de intervalos de confiança.

Também não contaria essas 24 comparações como 24 observações independentes. As métricas são correlacionadas e as configurações compartilham modelos, dados e procedimentos.

---

## 3.2. Quais objeções de Weak Reject foram resolvidas?

| Controle | O que demonstra | Status |
|---|---|---|
| P0.0 | Forte sensibilidade numérica histórica no GPTQ unrot | 🟢 Quase resolvido |
| P0.1 | MSE local em ativações compartilhadas pode ordenar métodos incorretamente | 🟢 Resolvido |
| P0.2 | Consistência aproximada com a geometria de projeção | 🟢 Forte, sob hipóteses |
| P0.4 | Dependência de base do estimador diagonal | 🟢 Resolvido |
| P0.7 | Menor distorção de energia não garante melhor qualidade funcional | 🟢 Resolvido |
| P1.3 | A validação fora da amostra do objetivo energético pode selecionar a solução funcionalmente inferior | 🟢 Resolvido para os casos mostrados |
| P1.2 | Ramos residuais respondem a mudanças relativas de escala | 🟡 Evidência mecanística parcial |
| Global \(c\) | C-SUR supera a amplificação global em várias configurações | 🟢 Forte |
| SUR permutado | A atribuição das escalas não centralizadas importa | 🟡 Falta repetir com C-SUR |
| Centralização | C-SUR supera SUR nas células Had128 apresentadas | 🟢 Forte |
| ER centralizado | Separa preservação de variância de ganho unitário | 🔴 Pendente |
| Generalização | Modelos maiores, seeds e tarefas | 🔴 Pendente |
| Novidade matemática | Existe anterioridade direta | 🔴 Exige reposicionamento |

### P0.0 — precisão numérica

A passagem de 39,970 para 34,319 explica numericamente:

\[
\frac{39{,}970-34{,}319}
{39{,}970-33{,}956}
\approx93{,}96\%.
\]

É uma reconciliação muito boa.

Ainda existe uma diferença de 0,363 PPL relativamente ao resultado histórico.

Também evitaria afirmar que o condicionamento dos outliers foi definitivamente identificado como causa sem apresentar números de condição, erros de solução ou uma intervenção específica sobre essas direções.

### P0.1 — o controle mais convincente da primeira metade

A utilização de ativações FP16 compartilhadas remove uma objeção importante: a de que a comparação de erros locais estaria contaminada por distribuições de entrada diferentes.

O caso Llama Had128 é particularmente forte:

- CD reduz \(E_{\mathrm{fix}}\) em aproximadamente 5%.
- WT2 piora de 21,896 para 23,580.
- ER eleva \(E_{\mathrm{fix}}\) em 0,39%.
- WT2 melhora para 21,084.

Isso constitui evidência clara de desalinhamento entre reconstrução local e desempenho funcional.

A descoberta geral, entretanto, já aparece parcialmente em [DRQ, outubro de 2026](https://arxiv.org/abs/2610.11226).

O diferencial é demonstrar uma intervenção específica sobre esse desalinhamento.

### P0.4 — rotação

O contrafactual de quatro vias é cientificamente valioso.

Ele separa dois efeitos:

1. Alterar a representação do mesmo erro.
2. Alterar o erro efetivamente produzido pelo quantizador.

A invariância da forma quadrática completa sob rotações ortogonais é uma propriedade matemática esperada. A contribuição empírica está em medir a magnitude da falha da aproximação diagonal e suas consequências práticas.

### P0.7 — o experimento que melhora a história

A descoberta de que Diag-H possui pior fidelidade energética e simultaneamente melhor NLL invalida uma interpretação ingênua de ER.

Isso é positivo para a qualidade da pesquisa.

O resultado sugere que a amplificação adicional introduzida pelo estimador diagonal pode ser funcionalmente útil sob Had128.

C-SUR oferece uma explicação candidata para esse comportamento.

Ainda falta demonstrar que Diag-H vence porque aproxima um ganho centralizado mais próximo de 1. Essa hipótese é testável diretamente.

### P1.2 — cuidado com a interpretação

Para um bloco residual

\[
u(c)=h+cF,
\]

defina a direção normalizada

\[
n(c)=\frac{u(c)}{\|u(c)\|}.
\]

Então

\[
n'(c)
=
\frac{(I-nn^\top)F}{\|h+cF\|}.
\]

Em \(c=1\):

\[
\boxed{
\|n'(1)\|
=
\frac{\|F\|\sin\phi}{\|h+F\|},
}
\]

onde \(\phi\) é o ângulo entre \(F\) e \(h+F\).

A expressão é correta para normalização ideal.

Mas KL de 0,0007–0,0010 não significa invariância numérica de 100%. RMSNorm com \(\epsilon>0\), aritmética FP16 e arredondamentos podem produzir diferenças.

É necessário medir um controle de repetição com \(c=1\) e, idealmente, repetir a intervenção em FP32.

O experimento demonstra sensibilidade diferencial dos ramos. Ainda não estabelece que essa sensibilidade seja o mecanismo dominante das melhorias do C-SUR.

---

## 3.3. Meu score simulado de ICML 2027

| Cenário de submissão | Score | Recomendação |
|---|---:|---|
| Resultados atuais apresentados como descoberta de uma nova identidade matemática | 4/10 | Weak Reject |
| Resultados atuais com anterioridade reconhecida e escopo corretamente delimitado | **6/10** | Weak Accept |
| + ER centralizado, permutações C-SUR, controle DC e transferência entre domínios | 7/10 | Accept |
| + 7B, 8B, 14B, cinco seeds e lm-eval confirmando os efeitos | **8/10** | Strong Accept |
| + kernel real, comparação competitiva, reprodução aberta e previsão mecanística prospectiva | 8–9/10 | Candidato a contribuição de alto impacto |

A execução de mais experimentos, isoladamente, não assegura esse aumento de nota. A condição é que os resultados sustentem a hipótese central e permaneçam competitivos contra alternativas fortes.

**Ainda não considero todas as objeções críticas resolvidas.** Considero que a história já ultrapassou a fase em que uma rejeição por ausência de evidência seria a conclusão natural.

---

# 4. Vulnerabilidades restantes e ataques de um reviewer hostil

## 4.1. Ataque principal — “This is just a better global scaling heuristic”

Este é o controle adicional que considero mais importante depois de ER centralizado.

Vocês precisam comparar:

| Variante | O que isola |
|---|---|
| Global \(c\) otimizado | Amplificação uniforme |
| Global com a média dos \(\gamma_i\) | Benefício da amplitude média |
| Escala média por camada | Heterogeneidade entre camadas |
| Escala média por projeção | Heterogeneidade entre módulos |
| C-SUR permutado dentro de cada projeção | Importância da atribuição individual |
| C-SUR completo | Correção específica por canal |

O experimento de permutação deve preservar exatamente a distribuição de ganhos de cada projeção.

Recomendaria também o controle

\[
\tilde\gamma_i
=
\frac{\gamma_i}
{\exp\left(\frac1d\sum_j\log\gamma_j\right)}
\]

para remover a amplificação geométrica média da projeção.

Assim, pode-se testar se a heterogeneidade dos ganhos ainda é útil.

Os resultados de `SUR_hcal permuted` são encorajadores, mas não substituem a mesma ablação para C-SUR.

---

## 4.2. Ataque teórico — por que o ganho ótimo deveria ser exatamente 1?

Este é o ponto mais vulnerável da justificativa funcional.

Considere um objetivo anisotrópico:

\[
\mathcal L_\kappa(s)=
\kappa(1-sr\rho)^2
+s^2r^2(1-\rho^2).
\]

Aqui, \(\kappa\) representa o custo relativo de perder sinal comparado ao custo de adicionar ruído ortogonal.

A solução é

\[
\boxed{
s_\kappa^*
=
\frac{\kappa\rho}
{r[\kappa\rho^2+1-\rho^2]}.
}
\]

Temos:

\[
\kappa=1
\Longrightarrow
s_\kappa^*=s_{\mathrm{MSE}},
\]

\[
\kappa=\frac{1+\rho}{\rho}
\Longrightarrow
s_\kappa^*=s_{\mathrm{ER}},
\]

\[
\kappa\rightarrow\infty
\Longrightarrow
s_\kappa^*=s_{\mathrm{C-SUR}}.
\]

Isso é consistente com a família de objetivos anisotrópicos discutida por [Song et al.](https://arxiv.org/pdf/2612.43177) e [Tepper et al.](https://arxiv.org/abs/2612.17676).

A pergunta hostil será:

> Why should the downstream loss assign effectively infinite relative cost to signal attenuation?

Vocês ainda não possuem uma resposta teórica universal.

O ganho unitário é um critério estrutural bem definido, livre de ajuste de um peso anisotrópico. Sua superioridade funcional precisa ser demonstrada empiricamente.

### Controle recomendado

Avaliar a família

\[
\gamma(p)=\frac1r\rho^{-p}.
\]

| \(p\) | Interpretação |
|---:|---|
| −1 | MSE centralizado |
| 0 | ER centralizado |
| 0,5 | Intermediário |
| 1 | C-SUR |
| 1,5 | Amplificação além de C-SUR |
| 2 | Amplificação adicional |

Se \(p=1\) estiver consistentemente próximo do ótimo funcional em modelos e domínios independentes, a defesa científica ficará muito mais forte.

Importante: o \(p\) desta parametrização precisa ser distinguido do expoente já utilizado nos experimentos de ER.

---

## 4.3. Ataque estatístico — instabilidade de \(\operatorname{Cov}(y,\hat y)\)

C-SUR possui uma singularidade real.

\[
\gamma=\frac AC.
\]

Quando \(C\rightarrow0^+\):

\[
\gamma\rightarrow+\infty.
\]

Quando \(C<0\), o ganho unitário exige inverter o sinal da saída, o que pode ser incompatível com escalas de dequantização estritamente positivas.

Quando \(A=0\), o próprio ganho centralizado deixa de estar definido.

É obrigatório reportar, por modelo, camada e tipo de projeção:

- Quantidade de canais com \(C\leq0\).
- Quantidade com variância praticamente nula.
- Percentis de \(\rho\).
- Percentis P1, P50, P95, P99 e P99,9 de \(\gamma\).
- Valor máximo de \(\gamma\).
- Concentração do erro nos canais extremos.
- Estabilidade das escalas entre diferentes amostras de calibração.

A sensibilidade relativa de primeira ordem é

\[
\frac{\delta\gamma}{\gamma}
\approx
\frac{\delta A}{A}-\frac{\delta C}{C}.
\]

Se a implementação utilizar clipping, damping adicional ou thresholds ajustados, será necessário qualificar a alegação *parameter-free*.

Uma alternativa transparente é definir uma política determinística de fallback para casos matematicamente degenerados e informar sua frequência.

---

## 4.4. Ataque mecanístico — “Is this just logit temperature?”

Para os logits finais,

\[
p_T=\operatorname{softmax}(\ell/T).
\]

Uma multiplicação uniforme dos logits por \(c>0\) equivale exatamente a \(T=1/c\).

C-SUR aplicado às projeções internas geralmente não possui essa equivalência.

### Atenção

Com atenção convencional,

\[
L=\frac{QK^\top}{\sqrt d}.
\]

Se

\[
Q'=aQ,\qquad K'=bK,
\]

então

\[
L'=abL.
\]

Isso equivale a uma temperatura de atenção

\[
T_{\mathrm{attn}}=\frac1{ab}
\]

para os termos de produto interno, mantidos os demais componentes.

Para ganhos por canal, desconsiderando inicialmente RoPE:

\[
Q'=QD_Q,\qquad K'=KD_K,
\]

\[
L'=\frac{QD_QD_KK^\top}{\sqrt d}.
\]

A equivalência com uma temperatura escalar exige, em geral,

\[
D_QD_K=cI.
\]

Com RoPE, escalas diferentes dentro dos pares rotacionados podem inclusive deixar de comutar com a rotação posicional.

Em MLPs com SwiGLU, a não linearidade introduz outra diferença estrutural:

\[
\operatorname{SiLU}(ax)\neq
a\operatorname{SiLU}(x).
\]

### Controles necessários

1. Temperatura global ótima dos logits finais.
2. Temperatura ótima por cabeça ou camada de atenção, quando viável.
3. C-SUR apenas em Q/K.
4. C-SUR apenas em V/O.
5. C-SUR apenas em gate/up/down.
6. C-SUR em todas as projeções, excluindo `lm_head`.

Adicionaria:

- Taxa de concordância top-1 com FP16.
- Correlação dos logits após remover média e norma.
- Entropia das distribuições de atenção.
- KL após otimização independente da temperatura de cada baseline.

Se C-SUR melhorar o ranking dos tokens e a acurácia greedy, uma explicação baseada exclusivamente em temperatura global positiva dos logits torna-se insuficiente.

---

## 4.5. Ataque de distribuição — C4, KL e valNLL podem compartilhar a mesma evidência

O padrão de vitórias sugere que esse ponto deve ser investigado.

É essencial documentar:

- Origem exata das amostras de calibração.
- Origem exata das amostras de seleção de \(c^*\).
- Origem exata da avaliação KL.
- Origem exata da valNLL.
- Sobreposição de documentos, sequências e tokens.
- Comprimento de contexto e tratamento das fronteiras.

Se KL e valNLL forem calculados nas mesmas entradas, existe dependência estatística importante entre os resultados.

Também verifiquem se o chamado *oracle global* corresponde a:

- Um único \(c\) selecionado por validação e aplicado a todas as métricas.
- Ou diferentes valores de \(c\) escolhidos para minimizar cada métrica.

Esses dois protocolos possuem interpretações científicas diferentes.

A literatura recente de [DRQ](https://arxiv.org/abs/2610.11226) e [MaCa](https://arxiv.org/abs/2602.07465) reforça a relevância da mudança de distribuição das ativações e dos comprimentos de calibração.

---

## 4.6. Ataque de implementação — zero bits e zero FLOPs

A alegação é válida sob condições específicas.

Se uma linha de pesos dequantizados é representada por

\[
\hat w_{ij}=S_{ig}(k_{ij}-Z_{ig}),
\]

então

\[
\gamma_i\hat w_{ij}
=
(\gamma_iS_{ig})(k_{ij}-Z_{ig}).
\]

Logo,

\[
\boxed{S'_{ig}=\gamma_iS_{ig}}
\]

e

\[
\boxed{Z'_{ig}=Z_{ig}.}
\]

O zero-point inteiro permanece inalterado.

Se a implementação usa

\[
\hat w_{ij}=S_{ig}k_{ij}+B_{ig},
\]

então ambos os parâmetros reais devem ser multiplicados por \(\gamma_i\).

Portanto, “folded into Sc, Zp” precisa especificar a convenção exata.

Também é necessário verificar:

- Arredondamento das escalas em FP16/BF16.
- Saturação e underflow.
- Escalas compartilhadas entre linhas.
- Compatibilidade com double quantization.
- Igualdade bit a bit dos códigos.
- Tamanho serializado do modelo.
- Latência de prefill e decode.

**Zero overhead de inferência é uma reivindicação defensável. Zero custo de calibração seria incorreto.**

Aliás, vocês podem evitar materializar \(\Sigma\) integralmente. Basta acumular, por canal,

\[
\sum_t y_t,\qquad
\sum_t z_t,\qquad
\sum_t y_t^2,\qquad
\sum_t y_tz_t.
\]

Então,

\[
\hat\gamma_i=
\frac{\sum_t y_{ti}^2-\frac1N(\sum_t y_{ti})^2}
{\sum_t y_{ti}z_{ti}
-\frac1N(\sum_t y_{ti})(\sum_t z_{ti})}.
\]

Isso permite calibração incremental com memória adicional de estatísticas \(O(d_{\mathrm{out}})\). Recomendo acumulação numericamente estável, especialmente diante do histórico de sensibilidade a FP32.

---

## 4.7. Ataque de generalização — INT3 e INT4

A teoria sugere uma previsão testável.

Quando \(\rho\rightarrow1\):

\[
\frac{\gamma_{\mathrm{C-SUR}}}
{\gamma_{\mathrm{ER}}}-1
=
\frac1\rho-1
\rightarrow0.
\]

| \(\rho\) ilustrativo | Amplificação adicional de C-SUR sobre ER |
|---:|---:|
| 0,950 | 5,26% |
| 0,980 | 2,04% |
| 0,990 | 1,01% |
| 0,995 | 0,50% |
| 0,999 | 0,10% |

Minha expectativa é que o ganho absoluto seja mais evidente em INT2 e diminua nas precisões superiores.

Isso é uma hipótese prospectiva baseada na geometria, ainda sem evidência dos experimentos de vocês para INT3/INT4.

Um resultado aproximadamente neutro em INT4 seria compatível com uma contribuição voltada para quantização extrema.

Uma degradação sistemática em INT3/INT4 exigiria delimitar explicitamente o regime de aplicação do método.

---

## 4.8. Ataque de validade experimental — protocolo e seeds

Existe uma inconsistência que precisa ser reconciliada antes da submissão.

O baseline Llama Had128 GPTQ aparece como:

| Experimento | WT2 | C4 | KL |
|---|---:|---:|---:|
| P0.1 | 21,896 | 26,100 | 0,7294 |
| C-SUR | 22,364 | 26,216 | 0,7419 |

Diferença de 0,468 em WT2.

O Qwen GPTQ também apresenta pequenas diferenças entre as fases.

Isso não invalida comparações pareadas dentro da mesma execução, mas requer explicar alterações de seed, pipeline, amostras, precisão numérica ou checkpoint.

Para a validação final:

- Cinco seeds independentes de calibração.
- Mesmo conjunto de códigos para todas as correções dentro de cada seed.
- Separação entre variabilidade da quantização e da estimação de \(\gamma\).
- Intervalos de confiança para diferenças pareadas.
- Bootstrap por documento ou sequência, respeitando dependência entre tokens.
- Relatório de NLL antes da transformação exponencial para PPL.
- Avaliação de tarefas com versões e prompts congelados.

Cinco seeds são uma melhoria substancial, mas fornecem poder estatístico limitado para diferenças pequenas.

---

## 4.9. Ordem de prioridade para os próximos experimentos

Eu priorizaria os experimentos da seguinte forma.

| Prioridade | Experimento | Importância |
|---|---|---|
| P0 | ER centralizado nas seis células existentes | Crítica |
| P0 | C-SUR permutado e médias por projeção | Crítica |
| P0 | C-SUR + bias e transferência C4 ↔ WT2 | Crítica |
| P0 | Distribuição de \(\gamma,\rho,C\) e casos degenerados | Crítica |
| P0 | Sweep entre MSE, ER, C-SUR e amplificação adicional | Crítica |
| P0 | Auditoria dos splits e reconciliação dos baselines | Crítica |
| P1 | Qwen-7B, Llama-8B e Qwen-14B | Muito alta |
| P1 | Cinco seeds pareadas | Muito alta |
| P1 | GPTQv2/GPTAQ ou Qronos + C-SUR | Muito alta |
| P1 | lm-eval e avaliações de concordância | Muito alta |
| P1 | Temperatura e ablações por projeção | Alta |
| P1 | INT3/INT4 | Alta |
| P2 | Kernel Triton INT2 e benchmark end-to-end | Alta para impacto prático |

Eu daria prioridade aos controles P0 antes de investir todo o orçamento computacional nos modelos de 14B.

O kernel fortalece o impacto prático. Os controles P0 determinam se a explicação científica sobreviverá à revisão.

---

# 5. Estrutura recomendada do artigo e título

## 5.1. Título principal recomendado

> **Restoring Signal Gain in 2-Bit LLMs with Frozen Quantization Codes**

É direto, tecnicamente defensável e enfatiza a contribuição específica que permanece após a auditoria de anterioridade.

### Alternativas

**Mais mecanístico**

> **When Lower Reconstruction Error Hurts: Restoring Signal Gain in Low-Bit Language Models**

**Mais orientado ao método**

> **C-SUR: Centered Signal Gain Restoration for Weight-Only LLM Quantization**

**Mais orientado à contribuição empírica**

> **Beyond Energy Preservation: Channel-Wise Signal Restoration for 2-Bit LLMs**

**Mais provocativo**

> **How Much Signal Should a Quantized Layer Restore?**

Minha escolha seria o primeiro título.

---

## 5.2. Estrutura narrativa

### 1. Introduction

Começar com a contradição empírica mais forte.

No Llama-3.2-3B Had128:

- A otimização CD melhora reconstrução local e piora WT2.
- ER piora reconstrução local e melhora WT2.
- C-SUR melhora substancialmente a qualidade com os mesmos códigos.

Apresentar a pergunta central:

> Which reconstruction gain should be assigned to a fixed quantized weight direction?

Reconhecer a literatura existente de ganho unitário desde a introdução ou no início da fundamentação.

### 2. Background and Related Work

Organizar em quatro grupos.

1. GPTQ, GPTAQ, Qronos e otimização de reconstrução.
2. QuaRot, SpinQuant e QuIP#.
3. Correção de bias, momentos e energia, incluindo PTQD, Norm Tweaking, BASE-Q e D²Quant.
4. Ganho de reconstrução, CDEF, EDEN, Erez, Tepper e Song.

Essa quarta categoria é essencial para evitar uma objeção de anterioridade durante a revisão.

### 3. Reconstruction Error and Functional Quality

Apresentar P0.1, P0.2, P0.4 e P0.7.

A progressão lógica seria:

1. MSE local pode selecionar uma solução funcionalmente inferior.
2. A otimização radial induz atenuação sob condições identificáveis.
3. A restauração de energia corrige parcialmente essa atenuação.
4. Preservar energia com maior precisão ainda pode piorar qualidade.
5. A componente centralizada e a componente média precisam ser distinguidas.

### 4. Centered Signal Gain Restoration

Apresentar:

- Definição do ganho centralizado.
- Aplicação da identidade clássica de ganho unitário.
- Comparação exata MSE/ER/C-SUR.
- Penalidade de MSE.
- Transferência entre domínios.
- Estimador incremental.
- Absorção nas escalas de dequantização.
- Condições de validade e casos degenerados.

Manter essa seção curta e rigorosa.

### 5. Experimental Results

Tabela principal com:

- Qwen-3B, 7B e 14B.
- Llama-3B e 8B.
- GPTQ e pelo menos mais um quantizador competitivo.
- INT2, INT3 e INT4.
- WT2, C4, KL e tarefas downstream.
- Médias e incertezas pareadas.

Separar claramente a comparação entre quantizadores da comparação entre correções aplicadas ao mesmo quantizador.

### 6. Mechanistic Analysis and Falsification

Aqui eu concentraria a principal contribuição científica experimental:

- ER centralizado versus C-SUR.
- Amplificação global versus atribuição individual.
- Permutações.
- Correção da média.
- Transferência de domínio.
- Intervenções em ramos residuais.
- Temperatura.
- Sweep de ganho.

### 7. Systems and Deployment

Documentar:

- Preservação dos códigos.
- Formato de armazenamento.
- Custo de calibração.
- Equivalência com o kernel real.
- Throughput e latência.
- Memória.

### 8. Limitations

Incluir explicitamente:

- Instabilidade quando a covariância é pequena.
- Possibilidade de amplificar ruído.
- Dependência dos dados de calibração.
- Limitações da correção diagonal por canal.
- Resultados em WT2 sem rotação.
- Ausência de garantia universal de redução de NLL.

---

## 5.3. As quatro figuras que eu exigiria

| Figura | Conteúdo | Mensagem científica |
|---|---|---|
| **1** | MSE local versus KL/NLL para GPTQ, QP, CD, ER e C-SUR | Desalinhamento entre reconstrução e qualidade |
| **2** | Geometria MSE, ER e C-SUR no espaço de ativações centralizadas | Explicação das três escalas e seus custos |
| **3** | Curvas de NLL e KL em função do ganho, com os pontos analíticos destacados | Teste da hipótese de ganho unitário |
| **4** | Resultados pareados entre modelos, seeds, domínios e quantizadores | Robustez e limites de generalização |

P0.4 pode entrar como uma quinta figura, caso haja espaço, ou como uma análise detalhada no apêndice.

---

## 5.4. Formulação recomendada das contribuições em inglês

Eu escreveria algo próximo disto:

> **Our contributions are threefold.**
>
> First, we systematically characterize the mismatch between layerwise reconstruction objectives and end-to-end language modeling quality under extreme weight-only quantization, using shared full-precision activations and controlled interventions that separate quantization effects from reconstruction gain.
>
> Second, building on classical unit-gain reconstruction, we introduce C-SUR, a calibration-based channel-wise correction for frozen quantized weight codes. C-SUR restores centered linear signal gain through a closed-form adjustment of existing dequantization scales.
>
> Third, we investigate when signal-gain restoration improves functional quality relative to reconstruction-error minimization, energy preservation, and global rescaling, and characterize its sensitivity to activation distributions, rotation, and quantizer choice.

Essa formulação acomoda a anterioridade encontrada e preserva o valor da contribuição.

---

# Veredito final do Area Chair

**Eu continuaria investindo nesta pesquisa.**

A evidência mais interessante é a combinação de três resultados:

1. Reconstrução local mais precisa pode piorar sistematicamente o modelo.
2. Preservação de energia mais precisa também pode piorá-lo.
3. Uma regra fechada de ganho centralizado, aplicada a códigos congelados, supera várias alternativas relevantes nas seis configurações apresentadas.

Há uma contribuição científica plausível nessa sequência.

A descoberta bibliográfica de maior consequência é que **Erez, Tepper e Song já estabelecem grande parte da fundamentação matemática e conceitual**. O artigo precisa incorporar essa realidade desde sua primeira versão.

Se vocês demonstrarem que a adaptação por canal para pesos INT2 produz melhorias reproduzíveis, que a atribuição individual dos ganhos importa, que o benefício sobrevive a ER centralizado e a calibração independente, e que o método opera em kernels reais sem alterar o orçamento de armazenamento, haverá uma defesa sólida para uma aceitação na ICML.

**Score atual: 6/10. Potencial realista: 8/10.**

O experimento mais importante agora é a comparação pareada entre **C-SUR, ER centralizado, C-SUR permutado, escala média por projeção e C-SUR com correção de média**. Esse conjunto determinará quanto da contribuição permanece após eliminar as explicações concorrentes mais fortes.