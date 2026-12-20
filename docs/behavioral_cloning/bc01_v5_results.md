# BC-01 V5 — Consolidação Científica dos Resultados (`E05-I6.2`)

**Status:** Experimentos executados manualmente pelo pesquisador, auditados independentemente e consolidados com diagnósticos de overfitting corrigidos (**Revisão `v2.1`**).  
**Escopo:** Investigação de representação do eixo `throttle` em `[-1, 1]` na arquitetura `BC-01 CompactCNN` (`879.844` parâmetros, `T=1`, `224×126` RGB @ `20 Hz`, `seed=42`) sobre o snapshot congelado `V3` (`36.629` amostras de treino, `602` de validação histórica, digest `831423ba800279435d8a3ef1dec2aa1ad0662e6175199473308ab9bb8191767d`).

> **Advertência metodológica central:** Todas as métricas registradas abaixo são **métricas offline de imitação em malha aberta**. Elas **não comprovam capacidade de voo autônomo** no simulador FPV. As hipóteses `H8a` e `H8b` **não são declaradas confirmadas** com base nesta rodada de semente única; em particular, **`H8b` permanece não confirmada** diante das regressões direcionais, de correlação linear e do sobreajuste acentuado observado na `V5-B`.

---

## 1. Desenho Experimental e Controles

O protocolo completo encontra-se em [`bc01_v5_action_normalization_protocol.md`](bc01_v5_action_normalization_protocol.md). Os seis checkpoints comparados compartilham exatamente o mesmo snapshot `V3`, arquitetura `CompactCNN`, semente (`42`), hiperparâmetros base (`AdamW`, `lr=3e-4`, `weight_decay=1e-4`, `batch_size=64`, `AMP FP16`, `early_stopping_patience=15`), e o mesmo critério oficial de seleção de `best.pt` (**menor `val_loss` física não ponderada**, `SmoothL1 beta=0.10`):

| Variante | Run ID | Representação de `throttle` na loss | Ativação interna (`throttle`) | Pesos na loss | `best_epoch` | Atualizações até `best` | `best.pt` SHA-256 (16 hex) |
|---|---|---|---|---|---:|---:|---|
| **V3** (controle) | `bc01_v3_full_seed42` | Física `[0, 1]` | `sigmoid` | Unitários | 1 | 573 | `e8b6c0bc5e54cf2c` |
| **V4-A** (ref.) | `bc01_v4a_activity_seed42` | Física `[0, 1]` | `sigmoid` | Atividade `3×` | 2 | 1.146 | `7b00a0065a69aec3` |
| **V4-B** (ref.) | `bc01_v4b_axis_seed42` | Física `[0, 1]` | `sigmoid` | Pitch/Roll `2×` | 1 | 573 | `fbf4550093f295b4` |
| **V4-C** (ref.) | `bc01_v4c_combined_seed42` | Física `[0, 1]` | `sigmoid` | `2× P/R` + `3× Act` | 2 | 1.146 | `01955a80f0a72026` |
| **V5-A** | `bc01_v5a_scale_seed42` | Normalizada `[-1, 1]` (`2t - 1`) | `2*sigmoid(z) - 1` | Unitários | 1 | 573 | `ce5556316afdd8d0` |
| **V5-B** | `bc01_v5b_tanh_seed42` | Normalizada `[-1, 1]` (`2t - 1`) | `tanh(z)` | Unitários | 11 | 6.303 | `d4658a90b3069d02` |

### Populações de Avaliação (Holdouts `test` e `ood` Permanecem Bloqueados)
1. **Validação histórica completa (`i5_c_controlled_602`, `N = 602`):** sessão de validação congelada do snapshot `V3`.
2. **Validação histórica alinhada (`i5_c_controlled_595`, `N = 595`):** subconjunto exato compatível com janelas `T=8` (se sobrepõe à histórica completa; reportado separadamente).
3. **Sessões complementares independentes (exclusivas de avaliação, `N = 7.207` frames a `20 Hz`):**
   - `val_takeoff_landing_01` (`N = 3.604`, `10.810` frames elegíveis @ `60 Hz`, MP4 SHA-256 `aa8d4dcb56697a53...`);
   - `val_obstacles_01` (`N = 3.603`, `10.808` frames elegíveis @ `60 Hz`, MP4 SHA-256 `260b2f4ee97d6edc...`);
   - `complementares_global` (`N = 7.207`, agrupamento preservando fronteiras de sessão e segmento para transições e episódios).

---

## 2. Resultados na Validação Histórica (`i5_c_controlled`)

### 2.1 Visão Macro (`N = 602` e `N = 595`)

| População | Variante | Macro MAE | Macro RMSE | Active-MAE | Neutral-MAE | Active F1 | Event F1 | FAR | Dir. Acc (True Active) | Colapso (`Std < 0.25`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `i5_c_controlled_602` | **V3** | **0.1239** | 0.2309 | 0.2880 | 0.0916 | 0.2328 | 0.0508 | 0.2658 | 0.6302 | 3/4 |
| `i5_c_controlled_602` | V4-A | 0.1308 | 0.2389 | 0.2685 | 0.1359 | 0.4136 | 0.1437 | 0.4539 | 0.6766 | 2/4 |
| `i5_c_controlled_602` | V4-B | 0.1270 | 0.2320 | 0.2917 | 0.0916 | 0.2151 | 0.0626 | 0.2619 | 0.6193 | 3/4 |
| `i5_c_controlled_602` | V4-C | 0.1337 | 0.2365 | **0.2616** | 0.1422 | 0.4382 | 0.1752 | 0.5282 | **0.7390** | 2/4 |
| `i5_c_controlled_602` | **V5-A** | 0.1241 | **0.2307** | 0.2929 | **0.0788** | 0.2144 | 0.0739 | **0.2255** | 0.6612 | 3/4 |
| `i5_c_controlled_602` | **V5-B** | 0.1250 | 0.2335 | 0.2804 | 0.0888 | **0.4497** | **0.1767** | 0.3562 | 0.6577 | 2/4 |
| `i5_c_controlled_595` | **V3** | **0.1244** | 0.2316 | 0.2876 | 0.0929 | 0.2336 | 0.0673 | 0.2703 | 0.6333 | 3/4 |
| `i5_c_controlled_595` | **V5-A** | 0.1246 | **0.2314** | 0.2926 | **0.0801** | 0.2151 | 0.0819 | **0.2294** | 0.6637 | 3/4 |
| `i5_c_controlled_595` | **V5-B** | 0.1257 | 0.2344 | 0.2801 | 0.0902 | **0.4511** | **0.1818** | 0.3607 | 0.6597 | 2/4 |

### 2.2 Detalhamento por Eixo na Validação Histórica (`N = 602`)

| Variante | Pearson `r` `(T, Y, P, R)` | `R²` `(T, Y, P, R)` | `Std Ratio` `(T, Y, P, R)` | Dir. Acc `(T, Y, P, R)` | FAR `(T, Y, P, R)` | Throttle Sat. `(low / high)` | Throttle Interm. MAE (`[0.25, 0.75]`) |
|---|---|---|---|---|---|---:|---:|
| **V3** | `(+0.250, +0.038, +0.016, +0.035)` | `(-0.054, -0.070, -0.080, -0.050)` | `(0.573, 0.235, 0.025, 0.044)` | `(0.954, 0.488, 0.909, 0.170)` | `(0.898, 0.165, 0.000, 0.000)` | `0.0% / 19.3%` | 0.2948 |
| **V4-C** | `(+0.074, +0.161, +0.085, +0.053)` | `(-0.344, -0.080, -0.016, -0.051)` | `(0.460, 0.483, 0.099, 0.162)` | `(0.972, 0.639, 0.873, 0.472)` | `(0.976, 0.461, 0.597, 0.079)` | `0.0% / 71.1%` | 0.4114 |
| **V5-A** | `(+0.287, +0.073, +0.031, -0.000)` | `(-0.079, -0.028, -0.076, -0.046)` | `(0.685, 0.195, 0.027, 0.051)` | `(0.922, 0.484, 0.909, 0.330)` | `(0.832, 0.070, 0.000, 0.000)` | `0.0% / 20.8%` | 0.2513 |
| **V5-B** | `(+0.345, +0.122, +0.032, -0.059)` | `(-0.077, -0.188, -0.070, -0.075)` | `(0.785, 0.532, 0.160, 0.155)` | `(0.947, 0.619, 0.697, 0.368)` | `(0.719, 0.394, 0.254, 0.058)` | `0.0% / 46.2%` | **0.2406** |

---

## 3. Resultados nas Sessões Complementares Independentes (`N = 7.207`)

### 3.1 `val_takeoff_landing_01` (`N = 3.604`)

| Variante | Macro MAE | Macro RMSE | Active-MAE | Neutral-MAE | Active F1 | Event F1 | FAR | Dir. Acc (TA) | Throttle Sat. `(lo/hi)` | Interm. Throttle MAE | Subida / Descida Dir. | Colapso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V3** | 0.1044 | **0.1957** | 0.2955 | 0.0605 | 0.2456 | 0.0692 | 0.2336 | 0.6843 | `0.0% / 9.7%` | 0.1792 | `0.465 / 0.497` | 2/4 |
| V4-A | 0.1278 | 0.2120 | 0.2826 | 0.1110 | 0.3651 | 0.1200 | 0.4798 | 0.6841 | `0.0% / 27.7%` | 0.2886 | `0.467 / 0.550` | 2/4 |
| V4-B | 0.1049 | 0.1966 | 0.2973 | 0.0594 | 0.2281 | 0.0609 | 0.2166 | 0.6991 | `0.0% / 10.1%` | 0.1771 | `0.442 / 0.491` | 3/4 |
| V4-C | 0.1273 | 0.2100 | **0.2824** | 0.1086 | **0.3691** | 0.1209 | 0.4810 | **0.7064** | `0.0% / 26.5%` | 0.2866 | `0.473 / 0.456` | 1/4 |
| **V5-A** | **0.1033** | 0.1965 | 0.2985 | **0.0555** | 0.2388 | 0.0568 | **0.2040** | 0.6760 | `0.0% / 9.6%` | **0.1653** | `0.496 / 0.516` | 3/4 |
| **V5-B** | 0.1186 | 0.2107 | 0.3017 | 0.0757 | 0.3384 | **0.1517** | 0.3439 | 0.6215 | `0.0% / 19.6%` | 0.1695 | `0.507 / 0.497` | 2/4 |

### 3.2 `val_obstacles_01` (`N = 3.603`)

| Variante | Macro MAE | Macro RMSE | Active-MAE | Neutral-MAE | Active F1 | Event F1 | FAR | Dir. Acc (TA) | Throttle Sat. `(lo/hi)` | Interm. Throttle MAE | Subida / Descida Dir. | Colapso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V3** | **0.1392** | **0.2562** | 0.3475 | 0.0707 | 0.2754 | 0.1119 | 0.2520 | 0.6983 | `0.0% / 15.3%` | 0.2119 | `0.466 / 0.537` | 3/4 |
| V4-A | 0.1585 | 0.2666 | **0.3224** | 0.1343 | 0.4296 | 0.1517 | 0.5477 | 0.6983 | `0.0% / 45.3%` | 0.3621 | `0.488 / 0.502` | 2/4 |
| V4-B | 0.1402 | 0.2572 | 0.3491 | 0.0714 | 0.2608 | 0.0893 | 0.2632 | 0.6835 | `0.0% / 15.1%` | 0.2144 | `0.510 / 0.482` | 3/4 |
| V4-C | 0.1597 | 0.2665 | 0.3239 | 0.1333 | **0.4414** | 0.1676 | 0.5525 | **0.7054** | `0.0% / 40.1%` | 0.3486 | `0.493 / 0.544` | 2/4 |
| **V5-A** | 0.1402 | 0.2591 | 0.3536 | **0.0646** | 0.2525 | 0.0971 | **0.2393** | 0.6593 | `0.0% / 16.0%` | 0.1913 | `0.482 / 0.463` | 3/4 |
| **V5-B** | 0.1532 | 0.2677 | 0.3554 | 0.0811 | 0.3793 | **0.2043** | 0.3687 | 0.6547 | `0.0% / 22.7%` | **0.1861** | `0.452 / 0.489` | 2/4 |

### 3.3 `complementares_global` (`N = 7.207`, agrupamento respeitando fronteiras de sessão/segmento)

| Variante | Macro MAE | Macro RMSE | Active-MAE | Neutral-MAE | Active F1 | Event F1 | FAR | Dir. Acc (TA) | Pearson `r` `(T, Y, P, R)` | `R²` `(T, Y, P, R)` | `Std Ratio` `(T, Y, P, R)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **V3** | **0.1218** | **0.2289** | 0.3272 | 0.0653 | 0.2619 | 0.0934 | 0.2424 | 0.6902 | `(+0.229, +0.095, +0.050, +0.058)` | `(-0.145, -0.005, -0.029, +0.003)` | `(0.673, 0.214, 0.035, 0.066)` |
| V4-A | 0.1431 | 0.2420 | **0.3078** | 0.1220 | 0.4015 | 0.1379 | 0.5117 | 0.6909 | `(+0.184, +0.033, +0.035, +0.038)` | `(-0.416, -0.237, -0.009, -0.020)` | `(0.576, 0.518, 0.126, 0.183)` |
| V4-B | 0.1225 | 0.2300 | 0.3290 | 0.0651 | 0.2463 | 0.0769 | 0.2385 | 0.6873 | `(+0.212, +0.051, +0.050, +0.057)` | `(-0.164, -0.020, -0.031, +0.003)` | `(0.670, 0.203, 0.035, 0.066)` |
| V4-C | 0.1435 | 0.2412 | 0.3087 | 0.1202 | **0.4104** | 0.1500 | 0.5144 | **0.7045** | `(+0.188, +0.043, +0.055, +0.043)` | `(-0.368, -0.243, -0.011, -0.033)` | `(0.566, 0.533, 0.157, 0.225)` |
| **V5-A** | **0.1218** | 0.2308 | 0.3319 | **0.0598** | 0.2463 | 0.0799 | **0.2206** | 0.6642 | `(+0.226, +0.061, +0.052, +0.012)` | `(-0.191, -0.016, -0.033, -0.003)` | `(0.713, 0.202, 0.036, 0.065)` |
| **V5-B** | 0.1359 | 0.2416 | 0.3339 | 0.0782 | 0.3611 | **0.1825** | 0.3555 | 0.6418 | `(+0.199, +0.005, +0.025, +0.013)` | `(-0.280, -0.333, -0.035, -0.033)` | `(0.764, 0.577, 0.164, 0.196)` |

---

## 4. Achados Positivos e Negativos (Análise Equilibrada)

### 4.1 Evidências Positivas Observadas
1. **Melhor reprodução de eventos temporais (`Event F1`) na `V5-B`:** maior `Event F1` macro em todas as populações avaliadas (`0.1767` na validação histórica; `0.1517` em decolagem/pouso; `0.2043` em obstáculos; `0.1825` no global complementar — quase o dobro da `V3` em `0.0934` e acima da `V4-C` em `0.1500`).
2. **Controle de saturação e faixa intermediária de `throttle` na `V5-B` vs `V4-C`:** em comparação com `V4-C`, a `V5-B` reduziu fortemente a saturação alta de `throttle` (`19.6%` vs `26.5%` em decolagem/pouso; `22.7%` vs `40.1%` em obstáculos), reduziu o MAE na faixa intermediária `[0.25, 0.75]` (`0.1695` vs `0.2866` em decolagem/pouso; `0.1861` vs `0.3486` em obstáculos) e reduziu o FAR macro (`0.3555` vs `0.5144`) e o `Neutral-MAE` (`0.0782` vs `0.1202`).
3. **Alívio parcial do colapso de amplitude em `yaw` na `V5-B`:** `Std Ratio` de `yaw` subiu de `0.214` (`V3`) e `0.202` (`V5-A`) para `0.577` (`V5-B`) no global complementar; `pitch` e `roll` também elevaram `Std Ratio` (`0.164` e `0.196` vs `0.035` e `0.066` na `V3`), embora ambos permaneçam abaixo do limiar de colapso (`< 0.25`).
4. **Comportamento conservador limpo na `V5-A`:** `V5-A` atingiu o menor `Neutral-MAE` (`0.0598`) e o menor `FAR` (`0.2206`) do conjunto complementar, empatando com `V3` em `Macro MAE` (`0.1218`) e reduzindo o MAE intermediário de `throttle` (`0.1653` em decolagem/pouso; `0.1913` em obstáculos), porém preservando colapso severo em `3/4` eixos e baixo `Event F1` (`0.0799`).
5. **Confirmação do ganho de gradiente previsto na camada de saída:** na época 1 (primeiro passo com gradientes finitos após `unscale`), a norma L2 do gradiente dos pesos da cabeça de `throttle` foi `0.5042` na `V5-B` contra `0.2494` na `V5-A` (razão `2.02×`, coerente com o fator teórico `2×` entre `d(tanh(z))/dz` e `d(2σ(z)-1)/dz` em `z ≈ 0`), mantendo normas idênticas nos outros três eixos (`yaw=0.2541`, `pitch=0.1858`, `roll=0.5096`).

### 4.2 Evidências Negativas e Regressões Reais
1. **Regressão de acurácia direcional e correlação linear na `V5-B`:** no conjunto complementar global (`N=7.207`), a `V5-B` teve a **menor `Direction Accuracy`** entre todas as seis variantes (`0.6418` vs `0.6902` da `V3` e `0.7045` da `V4-C`), com **`yaw` em `0.498`** (nível aleatório) e `pitch` em `0.686` (vs `0.809` na `V3`). As correlações de Pearson nas sessões complementares caíram para próximo de zero nos três eixos angulares: `yaw r = +0.005` (`-0.048` em decolagem/pouso), `pitch r = +0.025`, `roll r = +0.013` (`-0.034` em decolagem/pouso).
2. **`R²` negativo em todos os quatro eixos na `V5-B`:** `(-0.280, -0.333, -0.035, -0.033)` no global complementar — com destaque negativo para **`yaw R² = -0.333`** (`-0.581` em `val_takeoff_landing_01`), indicando que o aumento de variância em `yaw` (`Std Ratio = 0.577` / `0.711`) não correspondeu a previsões direcionalmente alinhadas ao piloto humano, elevando o erro quadrático e o FAR de `yaw` para `0.442`.
3. **Regressão de erro físico e `Active-MAE` nas sessões complementares:** a `V5-B` piorou `Macro MAE` (`0.1359` vs `0.1218` na `V3`), `Macro RMSE` (`0.2416` vs `0.2289`) e registrou o **pior `Active-MAE` macro** (`0.3339` vs `0.3272` na `V3` e `0.3087` na `V4-C`) no global complementar.
4. **Persistência do colapso em `pitch` e `roll`:** mesmo na `V5-B`, `pitch` (`0.164`) e `roll` (`0.196`) permanecem em colapso (`< 0.25`), e a acurácia de direção nas transições de subida/descida de `throttle` permanece próxima de `0.50` (`0.479 / 0.493` no global complementar) em todas as variantes.
5. **Ausência de evidência de generalização para `H8a`:** `V5-A` vs `V3` não superou `V3` em `val_loss` física mínima (`0.094698` vs `0.094295`), `Active-MAE`, `Active F1` ou `Event F1` no global complementar.

---

## 5. Diagnóstico Corrigido de Overfitting (Revisão `v2.1` — Resolução de `HIGH-1`)

A auditoria independente identificou que o cálculo legado de overfitting (`val_loss` física dividida por `train_loss` ponderada/normalizada) misturava escalas incompatíveis. O reprocessamento não destrutivo completo está registrado em [`experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/overfitting_diagnostics_v2_1.md`](../../experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/overfitting_diagnostics_v2_1.md):

| Variante | Espaço Comparável `v2.1` | `best_epoch` | Train Comp. (`best`) | Val Comp. (`best`) | **Ratio `v2.1` (`best`)** | Ratio Legado (`best`) | Época Final | **Ratio `v2.1` (`final`)** | Δ `val_loss` Física pós-best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V3** | `physical_unweighted` | 1 | 0.112936 | 0.094295 | **0.8349** | 0.8349 | 16 | **2.9182** | +0.016502 |
| **V4-A** | `physical_unweighted` | 2 | 0.105387 | 0.099398 | **0.9432** | 0.6666 | 17 | **3.4989** | +0.030299 |
| **V4-B** | `physical_unweighted` | 1 | 0.114047 | 0.096560 | **0.8467** | 0.9478 | 16 | **3.5590** | +0.023579 |
| **V4-C** | `physical_unweighted` | 2 | 0.107070 | 0.100421 | **0.9379** | 0.6452 | 17 | **3.9320** | +0.037459 |
| **V5-A** | `normalized_optimization_space` | 1 | 0.161215 | 0.141050 | **0.8749** | 0.5874 | 16 | **2.9547** | +0.011477 |
| **V5-B** | `normalized_optimization_space` | 11 | 0.066285 | 0.135785 | **2.0485** | 1.4382 | 26 | **5.3612** | +0.027316 |

**Conclusão diagnóstica corrigida:** já na época selecionada (`epoch 11`), a **`V5-B` apresenta forte sobreajuste no espaço normalizado (`val_normalized_loss / train_loss = 2.0485`, subindo para `5.3612` na época 26)** — mais severo do que o valor legado (`1.4382` / `3.9415`) sugeria. Isso ajuda a explicar por que a `V5-B` produziu amplitude mais expressiva e maior `Event F1`, mas perdeu correlação e acurácia direcional (`yaw R² = -0.333`, `Dir. Acc = 0.6418`) ao sair da distribuição de treino para as sessões complementares.

---

## 6. Confundidores Metodológicos e Limitações

1. **Semente única (`seed = 42`):** `V4-A/B/C` e `V5-A/B` foram treinadas apenas na `seed = 42`. Não há estimativa de variância inter-sementes, e a própria `V3` exibiu dispersão relevante entre seeds (`best_epoch` `1`, `5` e `6` nas seeds `42`, `2026` e `123`).
2. **Confundidor de época selecionada e número de atualizações do otimizador:** `V5-B` foi selecionada na **`epoch 11` (`6.303` atualizações)**, enquanto `V3` e `V5-A` foram selecionadas na **`epoch 1` (`573` atualizações)** — uma diferença de **`11×` em passos de gradiente**. Parte expressiva do aumento de variância (`Std Ratio`) e da detecção de eventos da `V5-B` está confundida com maior tempo efetivo de treinamento e memorização, não podendo ser atribuída causalmente apenas à ativação `tanh`.
3. **Alteração do `beta` efetivo da SmoothL1 no eixo `throttle`:** manter `beta = 0.10` no espaço normalizado `[-1, 1]` equivale a reduzir o ponto de transição quadrático→linear para **`beta_eff = 0.05` na escala física `[0, 1]`** (metade da `V3`), além de dobrar a sensibilidade da loss física ao erro de `throttle`. Portanto, `V5-A`/`V5-B` não isolam exclusivamente a mudança de intervalo numérico.
4. **Informação acústica ausente:** observações exclusivamente visuais (`224×126` @ `20 Hz`) não capturam o som dos motores, pista que o pesquisador levantou como hipótese relevante para a modulação humana de `throttle`.
5. **Autocorrelação temporal e ausência de teste em malha fechada:** frames consecutivos a `20 Hz` não são independentes, e nenhuma métrica offline aqui registrada mede estabilidade, recuperação de erros compostos (*covariate shift*) ou segurança em voo real.

---

## 7. Decisão Científica e Registro de Candidatos para Etapas Posteriores

Por decisão do pesquisador, a investigação experimental de Behavioral Cloning fica **encerrada nesta fase** (sem novas sementes nem V6), preservando a evidência integral (positiva e negativa) para a avaliação final protegida (`E05-I7`) e futura validação em malha fechada no simulador (`Etapa 06`):

- **Candidatos operacionais prioritários (perfis complementares):**
  1. **`BC-01 V3` (`bc01_v3_full_seed42`, `CompactCNN` física):** menor erro físico global nas sessões complementares (`MAE 0.1218`, `RMSE 0.2289`), menor sobreajuste na época selecionada (`ratio 0.8349`), maior correlação de Pearson nos quatro eixos e menor risco de ativações espúrias (`FAR 0.2424`), ao custo de colapso de amplitude em `3/4` eixos e baixo `Event F1` (`0.0934`).
  2. **`BC-01 V5-B` (`bc01_v5b_tanh_seed42`, `CompactCNN` `tanh` normalizada):** maior detecção temporal de episódios (`Event F1 0.1825` no global complementar; `0.2043` em obstáculos), melhor modulação na faixa intermediária de `throttle` (`MAE 0.1695 / 0.1861`) e menor saturação de `throttle` que `V4-C`, ao custo de sobreajuste acentuado (`ratio v2.1 = 2.0485`), pior `Direction Accuracy` (`0.6418`) e `R²` negativo acentuado em `yaw` (`-0.333`).
- **Candidatos alternativos preservados:**
  - **`BC-01 V5-A` (`bc01_v5a_scale_seed42`):** perfil conservador com menor `FAR` (`0.2206`) e menor `Neutral-MAE` (`0.0598`).
  - **`BC-01 V4-C` (`bc01_v4c_combined_seed42`):** melhor `Active-MAE` (`0.3087`), maior `Active F1` (`0.4104`) e maior `Direction Accuracy` (`0.7045`) no global complementar, porém com forte saturação alta de `throttle` (`40.1%` em obstáculos) e `FAR` elevado (`0.5144`).
  - **`BC-03 MobileNetV3-Small` (`bc03_mobilenetv3_seed42`):** melhor regressão global na validação histórica (`MAE 0.1212`, `RMSE 0.2285`) e menor degradação pós-best (`ratio final 1.8089`), pendente de benchmark de inferência dedicado caso seja selecionada para malha fechada.

- **Status da hipótese `H8b`:** **NÃO confirmada.**
- **Status de autonomia:** **Não demonstrada** (requer avaliação protegida `E05-I7` e validação real em malha fechada na `Etapa 06`).
