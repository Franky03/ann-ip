# Analise da Formulacao MIP para Treinamento de Redes Neurais

## Diagnostico Principal: Por que o gap fica em 100%?

O **best bound permanece em 0.0000** ao longo de toda a execucao. Isso significa que a **relaxacao LP/convex do modelo consegue atingir objetivo 0** (erro perfeito), e portanto nao fornece nenhuma informacao util para o branch-and-bound. O solver fica "cego" — so consegue melhorar a solucao incumbente (upper bound), mas nunca consegue provar que esta perto do otimo.

A causa raiz e a **fraqueza da relaxacao convex dos termos bilineares** `theta = w * h`.

---

## Problemas Identificados

### 1. McCormick Envelopes com Bounds Largos (PROBLEMA CRITICO)

```cpp
// theta[{from, to}][k] ~= w[{from, to}] * h[from][k]
model.addConstr(theta >= wl * h + w * hL - wl * hL);  // McCormick LB1
model.addConstr(theta >= wu * h + w * hU - wu * hU);  // McCormick LB2
model.addConstr(theta <= wu * h + w * hL - wu * hL);  // McCormick UB1
model.addConstr(theta <= wl * h + w * hU - wl * hU);  // McCormick UB2
```

A qualidade do McCormick envelope depende **diretamente** da amplitude dos bounds `[wl, wu]` e `[hL, hU]`. Se os bounds sao largos (ex: w in [-10, 10], h in [-5, 5]), o envelope e extremamente frouxo — a regiao viavel da relaxacao e muito maior que o conjunto real de pontos `{(w, h, w*h)}`.

**Como verificar:** Imprima os valores de `wl, wu, hL, hU` para cada aresta. Se a amplitude (wu - wl) ou (hU - hL) for grande, este e o problema principal.

**Solucoes:**
- **Bound tightening iterativo (OBBT)**: Resolver LPs auxiliares para apertar os bounds de `w` e `h` antes de construir o modelo. Para cada variavel, resolver `min w_{ij}` e `max w_{ij}` sujeito as restricoes do modelo (sem as inteiras). Isso pode reduzir drasticamente os bounds.
- **Restringir o espaco de pesos**: Em vez de deixar `w` livre, usar bounds derivados do modelo treinado: `w_trained +/- delta`, com `delta` pequeno (ex: 10-30% do valor absoluto do peso). Isso muda o problema de "treinar do zero" para "refinar localmente".

### 2. Redundancia entre GenConstrNL e McCormick

```cpp
// Voce adiciona AMBOS:
model.addConstr(theta >= wl * h + ...);  // McCormick (relaxacao linear)
model.addGenConstrNL(theta, ...);         // Restricao nao-linear exata
```

A `GenConstrNL` ja define `theta = w * h` exatamente. O McCormick e uma relaxacao convexa da mesma relacao. Ter ambos e redundante e pode causar problemas:
- O solver pode nao usar McCormick para o bound, pois ja tem a restricao exata.
- A GenConstrNL torna o problema um **NLP/MINLP**, nao um MIP puro. O Gurobi trata isso de forma diferente internamente.

**Solucao:** Escolha **uma** abordagem:
- **Opcao A (MIP puro)**: Remover `GenConstrNL`, usar apenas McCormick + bound tightening. Isso mantem o problema como MIP e permite usar todo o arsenal de cortes do Gurobi.
- **Opcao B (MINLP)**: Remover McCormick, confiar na `GenConstrNL`. O Gurobi usara spatial branching internamente.
- **Opcao C (Recomendada)**: Usar McCormick com bounds apertados (via OBBT) e adicionar **cortes de RLT (Reformulation-Linearization Technique)** manualmente. Sem GenConstrNL.

### 3. Linearizacao Piecewise da ReLU e Ineficiente

```cpp
auto [x_vals, y_vals] = get_activation_values(activation.name, 20);
// 20 segmentos -> 19 variaveis binarias POR NO POR AMOSTRA
```

Para ReLU, voce usa 20 segmentos de aproximacao piecewise linear. Mas **ReLU e uma funcao piecewise linear com apenas 2 segmentos** (x < 0: y = 0; x >= 0: y = x). Nao precisa de 20 segmentos.

**Solucao para ReLU:**
```
h_j = max(0, I_j)
```
Modelar com a formulacao classica de big-M:
```
h_j >= I_j
h_j >= 0
h_j <= I_j - I_min * (1 - s_j)
h_j <= I_max * s_j
s_j in {0, 1}
```
Onde `I_j = sum(theta_{ij})` e a pre-ativacao, e `s_j` indica se o neuronio esta ativo. Isso usa **1 binaria por neuronio por amostra** em vez de 19.

Se `I_min >= 0` (neuronio sempre ativo) ou `I_max <= 0` (neuronio sempre inativo), nao precisa nem de binaria — basta fixar.

### 4. Escala do Problema: Muitas Variaveis por Amostra

Cada amostra `k` gera:
- 4 restricoes McCormick por aresta
- 1 GenConstrNL por aresta
- Variaveis de ativacao piecewise (19 binarias por neuronio hidden)

Para arquitetura 11→4→4→1 com bias:
- Camada 1: 12 * 4 = 48 arestas
- Camada 2: 5 * 4 = 20 arestas
- Camada 3: 5 * 1 = 5 arestas
- Total: 73 arestas

Por amostra: 73 * 4 = 292 restricoes McCormick + 73 GenConstrNL + 8 * 19 = 152 binarias (piecewise).

Com n amostras, isso escala linearmente. Se n = 100: ~29.200 McCormick constraints + 15.200 binarias.

**Solucoes:**
- **Reduzir amostras**: Usar um subconjunto representativo (clustering/coresets) para a formulacao.
- **Usar formulacao ReLU eficiente** (ponto 3): Reduz de 152 binarias para 8 binarias por amostra.
- **Decomposicao**: Considere fixar os pesos e resolver apenas para as ativacoes, ou vice-versa (decomposicao de Benders ou ADMM).

### 5. Warm Start dos Pesos Nao Esta Ajudando o Bound

```cpp
w[{from, to}].set(GRB_DoubleAttr_Start, edge.properties.weight);
```

O warm start ajuda a encontrar uma solucao viavel rapidamente (upper bound), mas **nao ajuda com o lower bound**. O problema e que a relaxacao e fraca, nao que falta solucao viavel.

### 6. Restricoes de Intervalo I_min/I_max Sao Fracas

```cpp
model.addConstr(I_jk >= I_min);
model.addConstr(I_jk <= I_max);
```

Estas restricoes sao **implied** pelas restricoes de McCormick — se theta ja esta entre seus bounds McCormick, a soma tambem estara. Nao adicionam forca ao modelo.

**Solucao:** Substituir por bounds **tightened via OBBT** ou por cortes derivados da estrutura do problema.

### 7. Quadratic Constraints no arch_mode

```cpp
model.addQConstr(h[j][k] == expr * pi[j]);  // pi binaria
```

Multiplicar uma expressao linear por uma binaria pode ser linearizado sem restricao quadratica:
```
// Se pi[j] = 0: h[j][k] = 0
// Se pi[j] = 1: h[j][k] = expr
h[j][k] <= expr + M*(1 - pi[j])
h[j][k] >= expr - M*(1 - pi[j])
h[j][k] <= M * pi[j]
h[j][k] >= -M * pi[j]
```
Isso mantem o problema linear (exceto pelos bilineares w*h).

---

## Plano de Melhorias (por prioridade)

### Prioridade 1: Apertar bounds e corrigir ReLU
1. **Implementar formulacao ReLU com 1 binaria** em vez de piecewise com 20 segmentos
2. **Apertar bounds de w**: Usar `w_trained +/- delta` com delta controlado
3. **Remover GenConstrNL**: Manter apenas McCormick (transforma em MIP puro)

### Prioridade 2: Bound tightening
4. **Implementar OBBT (Optimality-Based Bound Tightening)**: Resolver `min/max` de cada variavel na relaxacao LP para apertar bounds antes do branch-and-bound
5. **Propagacao de bounds camada a camada**: Antes de montar o modelo, propagar bounds pela rede usando interval arithmetic apertada

### Prioridade 3: Reducao de escala
6. **Reduzir numero de amostras** no modelo (usar coresets ou sampling estratificado)
7. **Linearizar as QConstraints do arch_mode** usando big-M

### Prioridade 4: Parametros do Gurobi
8. Testar `MIPFocus = 2` (foca em provar otimalidade / melhorar lower bound)
9. Aumentar `Cuts` e `Presolve` agressividade
10. Desabilitar PDHG para o MIP (usar apenas para LP root): `GRB_IntParam_Method` so afeta a relaxacao raiz

---

## Exemplo: Formulacao ReLU Eficiente

Para um neuronio `j` com ReLU e pre-ativacao `I_j = sum_i(theta_{ij})`:

```
// Bounds pre-calculados: I_j in [lb, ub]

if lb >= 0:
    // Neuronio sempre ativo
    h_j = I_j  (sem binaria)

else if ub <= 0:
    // Neuronio sempre inativo
    h_j = 0  (sem binaria)

else:
    // Caso geral: 1 binaria s_j
    h_j >= 0
    h_j >= I_j
    h_j <= I_j - lb * (1 - s_j)
    h_j <= ub * s_j
    s_j in {0, 1}
```

Isso e **exato** (nao e aproximacao) e usa muito menos variaveis.

---

## Resumo

| Problema | Impacto no Gap | Dificuldade de Correcao |
|----------|---------------|------------------------|
| McCormick com bounds largos | CRITICO | Media (OBBT) |
| GenConstrNL + McCormick redundante | ALTO | Facil (remover um) |
| Piecewise ReLU com 20 segmentos | ALTO | Facil (reformular) |
| Escala (amostras * arestas) | MEDIO | Media |
| QConstraints no arch_mode | MEDIO | Facil (big-M) |
| I_min/I_max redundantes | BAIXO | Facil (remover) |

O gap de 100% e esperado com a formulacao atual. A relaxacao convexa e tao fraca que o lower bound fica em 0. Com as melhorias acima — especialmente apertar bounds e corrigir a modelagem da ReLU — o gap deve cair significativamente.
