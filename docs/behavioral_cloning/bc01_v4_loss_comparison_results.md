# NeuroPilot — E05-I6.1 | Comparação BC-01 V3 vs V4-A / V4-B / V4-C (Seed 42, Métricas v2.0)

- **Gerado em (UTC):** `2026-12-17T02:46:58Z`
- **Snapshot V3:** `bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2` (`digest=831423ba80027943…`)
- **Arquitetura fixa:** `CompactCNN` (`879.844` parâmetros, `T=1`, `20 Hz`, `224×126`, `seed=42`, inicialização do zero)
- **Variantes disponíveis:** `['V3', 'V4-A', 'V4-B', 'V4-C']` | **Pendentes:** `[]`
- **Populações:** Validação histórica completa (`N=602`) e alinhada `T=8` (`N=595`). Holdouts `test`/`ood` bloqueados.

> **Nota metodológica:** Valores de loss ponderada não devem ser comparados diretamente entre configurações com pesos diferentes. Todas as comparações abaixo utilizam métricas **não ponderadas** e a política auditada v2.0.

## 1. Participação Efetiva dos Pesos no Treinamento V3 Real (`N = 36.629`)

| Variante | Pesos Eixo `(T,Y,P,R)` | Mult. Act/Neut | Peso Médio | Ativo / Neutro (%) | Share Throttle | Share Yaw | Share Pitch | Share Roll |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `V3` | `[1.0, 1.0, 1.0, 1.0]` | `1.0/1.0` | 1.000 | 36.1% / 63.9% | 25.00% | 25.00% | 25.00% | 25.00% |
| `V4-A` | `[1.0, 1.0, 1.0, 1.0]` | `3.0/1.0` | 1.722 | 62.9% / 37.1% | 32.83% | 28.38% | 20.00% | 18.78% |
| `V4-B` | `[1.0, 1.0, 2.0, 2.0]` | `1.0/1.0` | 1.500 | 29.7% / 70.3% | 16.67% | 16.67% | 33.33% | 33.33% |
| `V4-C` | `[1.0, 1.0, 2.0, 2.0]` | `3.0/1.0` | 2.390 | 55.9% / 44.1% | 23.66% | 20.45% | 28.83% | 27.07% |

## 2. Validação Histórica Completa (`N = 602`)

| Variante | Best Ep (Unw) | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Neutral-MAE | Macro Act F1 | Pitch+Roll Act F1 | Macro Evt F1 (±150ms) | Pitch+Roll Evt F1 | Colapso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V3`** | 1 | 0.1239 | 0.2309 | 0.2880 | 0.0916 | 0.233 | 0.000 | 0.051 | 0.000 | 3/4 |
| **`V4-A`** | 2 | 0.1308 | 0.2389 | 0.2685 | 0.1359 | 0.414 | 0.238 | 0.144 | 0.165 | 2/4 |
| **`V4-B`** | 1 | 0.1270 | 0.2320 | 0.2917 | 0.0916 | 0.215 | 0.000 | 0.063 | 0.000 | 3/4 |
| **`V4-C`** | 2 | 0.1337 | 0.2365 | 0.2616 | 0.1422 | 0.438 | 0.276 | 0.175 | 0.135 | 2/4 |

## 3. Validação Alinhada `T=8` (`N = 595`)

| Variante | Best Ep (Unw) | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Neutral-MAE | Macro Act F1 | Pitch+Roll Act F1 | Macro Evt F1 (±150ms) | Pitch+Roll Evt F1 | Colapso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V3`** | 1 | 0.1244 | 0.2316 | 0.2876 | 0.0929 | 0.234 | 0.000 | 0.067 | 0.000 | 3/4 |
| **`V4-A`** | 2 | 0.1315 | 0.2401 | 0.2683 | 0.1375 | 0.414 | 0.238 | 0.163 | 0.165 | 2/4 |
| **`V4-B`** | 1 | 0.1275 | 0.2327 | 0.2912 | 0.0928 | 0.216 | 0.000 | 0.080 | 0.000 | 3/4 |
| **`V4-C`** | 2 | 0.1344 | 0.2374 | 0.2612 | 0.1441 | 0.438 | 0.276 | 0.177 | 0.135 | 2/4 |

## 4. Detalhamento por Eixo — Foco em Pitch e Roll (Validação Completa `N = 602`)

| Variante | Eixo | MAE | Active-MAE | Neutral-MAE | Pearson r | Std Ratio | Act Prec | Act Rec | Active F1 | FAR | Dir Acc (Act) | Evt F1 (±150ms) | Onset Delay (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V3` | `throttle` | 0.1859 | 0.1400 | 0.3053 | 0.250 | 0.573 | 0.737 | 0.968 | 0.837 | 0.898 | 0.954 | 0.129 | 25.0 |
| `V3` | `yaw` | 0.0818 | 0.1550 | 0.0319 | 0.038 | 0.235 | 0.203 | 0.061 | 0.094 | 0.165 | 0.488 | 0.074 | 50.0 |
| `V3` | `pitch` | 0.1628 | 0.5551 | 0.0147 | 0.016 | 0.025 | N/A | 0.000 | 0.000 | 0.000 | 0.909 | 0.000 | N/A |
| `V3` | `roll` | 0.0651 | 0.3020 | 0.0145 | 0.035 | 0.044 | N/A | 0.000 | 0.000 | 0.000 | 0.170 | 0.000 | N/A |
| `V4-A` | `throttle` | 0.1816 | 0.0889 | 0.4231 | 0.122 | 0.519 | 0.720 | 0.989 | 0.833 | 1.000 | 0.947 | 0.071 | -150.0 |
| `V4-A` | `yaw` | 0.0957 | 0.1483 | 0.0598 | 0.102 | 0.481 | 0.331 | 0.361 | 0.345 | 0.497 | 0.631 | 0.174 | -6.3 |
| `V4-A` | `pitch` | 0.1734 | 0.5312 | 0.0384 | 0.108 | 0.092 | 0.364 | 0.436 | 0.397 | 0.288 | 0.770 | 0.281 | -37.5 |
| `V4-A` | `roll` | 0.0723 | 0.3055 | 0.0225 | -0.020 | 0.127 | 0.250 | 0.047 | 0.079 | 0.030 | 0.358 | 0.049 | 0.0 |
| `V4-B` | `throttle` | 0.1956 | 0.1550 | 0.3012 | 0.204 | 0.582 | 0.729 | 0.970 | 0.832 | 0.940 | 0.956 | 0.207 | -16.7 |
| `V4-B` | `yaw` | 0.0823 | 0.1562 | 0.0319 | -0.030 | 0.199 | 0.100 | 0.016 | 0.028 | 0.101 | 0.439 | 0.043 | 50.0 |
| `V4-B` | `pitch` | 0.1639 | 0.5511 | 0.0178 | 0.060 | 0.030 | 0.000 | 0.000 | 0.000 | 0.007 | 0.903 | 0.000 | N/A |
| `V4-B` | `roll` | 0.0662 | 0.3045 | 0.0153 | 0.000 | 0.047 | N/A | 0.000 | 0.000 | 0.000 | 0.179 | 0.000 | N/A |
| `V4-C` | `throttle` | 0.1873 | 0.0956 | 0.4262 | 0.074 | 0.460 | 0.726 | 0.991 | 0.838 | 0.976 | 0.972 | 0.214 | 16.7 |
| `V4-C` | `yaw` | 0.0925 | 0.1389 | 0.0609 | 0.161 | 0.483 | 0.355 | 0.373 | 0.364 | 0.461 | 0.639 | 0.217 | -10.0 |
| `V4-C` | `pitch` | 0.1841 | 0.5156 | 0.0590 | 0.085 | 0.099 | 0.304 | 0.691 | 0.422 | 0.597 | 0.873 | 0.226 | -21.4 |
| `V4-C` | `roll` | 0.0709 | 0.2961 | 0.0228 | 0.053 | 0.162 | 0.204 | 0.094 | 0.129 | 0.079 | 0.472 | 0.043 | -100.0 |

## 5. Gráficos SVG Gerados

- `plots/v3_vs_v4_mae.svg`
- `plots/v3_vs_v4_rmse.svg`
- `plots/v3_vs_v4_active_mae.svg`
- `plots/v3_vs_v4_std_ratio.svg`
- `plots/v3_vs_v4_active_f1.svg`
- `plots/v3_vs_v4_event_f1.svg`
- `plots/v3_vs_v4_val_unweighted_curves.svg`

## 6. Ressalvas Científicas
- Maior atividade prevista ou maior Std Ratio isoladamente **não** constituem evidência de melhoria sem ganhos combinados em Active-MAE, direção, timing e controle de ativações espúrias (FAR).
- Frames sequenciais a 20 Hz são autocorrelacionados; não aplicar testes de significância assumindo independência.
- Métricas offline não comprovam capacidade de pilotagem autônoma em loop fechado.
