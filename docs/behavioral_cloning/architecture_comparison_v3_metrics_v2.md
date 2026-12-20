# NeuroPilot — E05-I5/I6 | Comparação Consolidada de Arquiteturas (Métricas v2.0 Auditadas)

- **Gerado em (UTC):** `2026-12-17T02:09:02Z`
- **Versão das Métricas:** `activity_metrics=2.0`, `event_metrics=2.0`
- **Snapshot V3:** `bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2` (`digest=831423ba80027943…`)
- **Split de Avaliação:** `val` (Holdouts `test` e `ood` permanecem bloqueados)
- **Regime B (Validação Alinhada T=8):** `N = 595` targets idênticos para todos os modelos (`BC-00`..`BC-05`)
- **Arquiteturas disponíveis:** `['BC-01', 'BC-02', 'BC-03', 'BC-04', 'BC-05']` | **Pendentes de treinamento manual:** `[]`

> **Política de Métricas v2.0 (E05-I6.1):**
> 1. **Active F1:** `F1 = 2*TP / (2*TP + FP + FN)`. Quando `TP=0` e `FN>0` (ou `FP>0`), `F1 = 0.0` (nunca `N/A`); `F1` só é indefinido quando `TP=FP=FN=0`. `Precision` permanece indefinida quando `TP+FP=0` sem contaminar `F1` nem remover eixos colapsados do macro.
> 2. **Event F1:** `Event F1 = 2*matched / (2*matched + spurious + missed)`, com a mesma regra de indefinição e associação estritamente 1-para-1 intrassegmento.
> 3. **Action Onset Delay (±150 ms):** associação primária exige `|pred_start - true_start| <= 150 ms` na mesma direção e segmento, garantindo sem clipping artificial que todo par associado respeite `[-150, +150] ms`. A métrica diagnóstica por sobreposição de intervalo (`interval_overlap_diagnostic`) é reportada separadamente.
> 4. **Ressalva metodológica:** Frames a 20 Hz são temporalmente autocorrelacionados e não constituem observações independentes para inferência estatística. Métricas offline não comprovam capacidade de pilotagem autônoma em loop fechado.

## 1. Comparação Direta — Seed 42 em Todas as Arquiteturas (Validação Alinhada `T=8`, `N = 595`)

| Modelo (Seed 42) | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Neutral-MAE | Macro Active F1 (n_eixos) | Pitch+Roll Act F1 (n) | Macro Event F1 ±150ms (n) | Pitch+Roll Evt F1 (n) | Colapso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC-00A` | 0.1581 | 0.2709 | 0.3720 | 0.0075 | 0.000 (4/4) | 0.000 (2/2) | 0.000 (4/4) | 0.000 (2/2) | — |
| `BC-00B` | 0.1464 | 0.2346 | 0.3148 | 0.0763 | 0.319 (4/4) | 0.217 (2/2) | 0.021 (4/4) | 0.000 (2/2) | — |
| `BC-00C` | 0.1409 | 0.2393 | 0.3303 | 0.0552 | 0.210 (4/4) | 0.000 (2/2) | 0.021 (4/4) | 0.000 (2/2) | — |
| `BC-00D` | 0.0450 | 0.1356 | 0.1035 | 0.0280 | 0.837 (4/4) | 0.766 (2/2) | 0.992 (4/4) | 0.992 (2/2) | — |
| **`BC-01` (s42)** | 0.1244 | 0.2316 | 0.2876 | 0.0929 | 0.234 (4/4) | 0.000 (2/2) | 0.067 (4/4) | 0.000 (2/2) | 3/4 |
| **`BC-02` (s42)** | 0.1284 | 0.2352 | 0.3099 | 0.0490 | 0.259 (4/4) | 0.000 (2/2) | 0.086 (4/4) | 0.000 (2/2) | 2/4 |
| **`BC-03` (s42)** | 0.1218 | 0.2291 | 0.2992 | 0.0505 | 0.241 (4/4) | 0.000 (2/2) | 0.093 (4/4) | 0.000 (2/2) | 2/4 |
| **`BC-04` (s42)** | 0.1325 | 0.2378 | 0.2923 | 0.0918 | 0.334 (4/4) | 0.016 (2/2) | 0.132 (4/4) | 0.079 (2/2) | 2/4 |
| **`BC-05` (s42)** | 0.1339 | 0.2406 | 0.2997 | 0.0793 | 0.323 (4/4) | 0.099 (2/2) | 0.060 (4/4) | 0.024 (2/2) | 2/4 |

## 2. Resumo Histórico Consolidado — Todas as Sementes Disponíveis (`BC-01`: 3 seeds; demais: seeds disponíveis, `N = 595`)

| Modelo | Seeds | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Neutral-MAE | Macro Active F1 (n) | Pitch+Roll Act F1 | Macro Event F1 ±150ms (n) | Pitch+Roll Evt F1 | Colapso (seed×eixo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BC-01`** | 3 | 0.1303±0.0053 | 0.2351±0.0033 | 0.2892±0.0024 | 0.0930±0.0024 | 0.320±0.075 (4/4) | 0.069±0.063 | 0.145±0.084 (4/4) | 0.086±0.075 | 7/12 |
| **`BC-02`** | 1 | 0.1284 | 0.2352 | 0.3099 | 0.0490 | 0.259 (4/4) | 0.000 | 0.086 (4/4) | 0.000 | 2/4 |
| **`BC-03`** | 1 | 0.1218 | 0.2291 | 0.2992 | 0.0505 | 0.241 (4/4) | 0.000 | 0.093 (4/4) | 0.000 | 2/4 |
| **`BC-04`** | 1 | 0.1325 | 0.2378 | 0.2923 | 0.0918 | 0.334 (4/4) | 0.016 | 0.132 (4/4) | 0.079 | 2/4 |
| **`BC-05`** | 1 | 0.1339 | 0.2406 | 0.2997 | 0.0793 | 0.323 (4/4) | 0.099 | 0.060 (4/4) | 0.024 | 2/4 |

## 3. Comparação por Eixo — Validação Alinhada (`N = 595`, Onset ±150 ms)

| Arquitetura | Eixo | MAE | RMSE | Active-MAE | Neutral-MAE | Pearson r | Std Ratio | Active F1 | FAR (FPR) | Event F1 (±150ms) | Onset Delay Mean (ms) | Onset Max |Δ| (ms) | Overlap Evt F1 (diag.) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC-01` | `throttle` | 0.1925±0.0063 | 0.2614±0.0102 | 0.1598±0.0208 | 0.2786±0.0324 | 0.245±0.002 | 0.685±0.114 | 0.837±0.011 | 0.852±0.055 | 0.227±0.119 | -21.4±40.7 | 133.3±28.9 | 0.382±0.109 |
| `BC-01` | `yaw` | 0.0915±0.0088 | 0.1441±0.0081 | 0.1491±0.0063 | 0.0523±0.0179 | 0.118±0.081 | 0.434±0.175 | 0.304±0.181 | 0.371±0.182 | 0.182±0.119 | 31.0±33.0 | 100.0±0.0 | 0.290±0.122 |
| `BC-01` | `pitch` | 0.1690±0.0045 | 0.3607±0.0020 | 0.5490±0.0063 | 0.0231±0.0086 | 0.055±0.038 | 0.066±0.042 | 0.123±0.123 | 0.082±0.081 | 0.094±0.101 | 51.8±103.5 | 150.0±0.0 | 0.275±0.242 |
| `BC-01` | `roll` | 0.0680±0.0020 | 0.1741±0.0004 | 0.2989±0.0028 | 0.0179±0.0030 | 0.031±0.020 | 0.097±0.046 | 0.016±0.027 | 0.020±0.020 | 0.078±0.096 | -50.0±141.4 | 125.0±35.4 | 0.110±0.117 |
| `BC-02` | `throttle` | 0.1886 | 0.2538 | 0.2141 | 0.1216 | 0.457 | 0.786 | 0.832 | 0.677 | 0.233 | -20.0 | 50.0 | 0.465 |
| `BC-02` | `yaw` | 0.0898 | 0.1471 | 0.1611 | 0.0412 | -0.004 | 0.365 | 0.206 | 0.155 | 0.111 | -16.7 | 50.0 | 0.185 |
| `BC-02` | `pitch` | 0.1636 | 0.3635 | 0.5568 | 0.0128 | 0.025 | 0.024 | 0.000 | 0.000 | 0.000 | N/A | N/A | 0.000 |
| `BC-02` | `roll` | 0.0714 | 0.1763 | 0.3076 | 0.0202 | -0.004 | 0.060 | 0.000 | 0.000 | 0.000 | N/A | N/A | 0.000 |
| `BC-03` | `throttle` | 0.1722 | 0.2349 | 0.1861 | 0.1357 | 0.506 | 0.768 | 0.814 | 0.683 | 0.227 | 70.0 | 100.0 | 0.455 |
| `BC-03` | `yaw` | 0.0886 | 0.1452 | 0.1575 | 0.0417 | -0.084 | 0.304 | 0.151 | 0.184 | 0.145 | -25.0 | 50.0 | 0.218 |
| `BC-03` | `pitch` | 0.1625 | 0.3633 | 0.5562 | 0.0114 | 0.067 | 0.025 | 0.000 | 0.000 | 0.000 | N/A | N/A | 0.000 |
| `BC-03` | `roll` | 0.0637 | 0.1730 | 0.2969 | 0.0132 | 0.074 | 0.048 | 0.000 | 0.000 | 0.000 | N/A | N/A | 0.000 |
| `BC-04` | `throttle` | 0.1976 | 0.2722 | 0.1722 | 0.2644 | 0.175 | 0.702 | 0.827 | 0.890 | 0.211 | 12.5 | 150.0 | 0.421 |
| `BC-04` | `yaw` | 0.0938 | 0.1431 | 0.1407 | 0.0619 | 0.204 | 0.599 | 0.476 | 0.503 | 0.159 | 0.0 | 150.0 | 0.381 |
| `BC-04` | `pitch` | 0.1668 | 0.3592 | 0.5469 | 0.0209 | 0.167 | 0.045 | 0.033 | 0.037 | 0.158 | 16.7 | 50.0 | 0.158 |
| `BC-04` | `roll` | 0.0718 | 0.1766 | 0.3095 | 0.0202 | 0.014 | 0.063 | 0.000 | 0.000 | 0.000 | N/A | N/A | 0.000 |
| `BC-05` | `throttle` | 0.2121 | 0.2860 | 0.2055 | 0.2295 | 0.167 | 0.779 | 0.829 | 0.689 | 0.121 | 25.0 | 50.0 | 0.424 |
| `BC-05` | `yaw` | 0.0842 | 0.1441 | 0.1446 | 0.0431 | 0.109 | 0.370 | 0.267 | 0.364 | 0.070 | 25.0 | 50.0 | 0.246 |
| `BC-05` | `pitch` | 0.1677 | 0.3564 | 0.5408 | 0.0246 | 0.254 | 0.045 | 0.197 | 0.063 | 0.049 | -150.0 | 150.0 | 0.341 |
| `BC-05` | `roll` | 0.0714 | 0.1760 | 0.3078 | 0.0201 | 0.029 | 0.063 | 0.000 | 0.000 | 0.000 | N/A | N/A | 0.000 |

## 4. Regime A — Validação Completa Nativa (Sem Misturar Populações)

| Arquitetura | Seeds | Macro MAE | Macro RMSE | Macro Active-MAE | Colapso |
|---|---:|---:|---:|---:|---:|
| `BC-01` | 3 | 0.1295±0.0052 | 0.2342±0.0032 | 0.2895±0.0023 | 7/12 |
| `BC-02` | 1 | 0.1277 | 0.2344 | 0.3101 | 2/4 |
| `BC-03` | 1 | 0.1212 | 0.2285 | 0.2995 | 2/4 |
| `BC-04` | 1 | 0.1325 | 0.2378 | 0.2923 | 2/4 |
| `BC-05` | 1 | 0.1339 | 0.2406 | 0.2997 | 2/4 |

## 5. Benchmark Computacional (`batch_size = 1`, Referência 50 ms @ 20 Hz)

| Arquitetura | T | Params Total (Trein.) | MMACs | CPU FP32 P95 (ms) | GPU FP32 P95 (ms) | GPU AMP P95 (ms) | E2E AMP P95 (ms) | VRAM Aloc./Res. (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `BC-01` | 1 | 879,844 (879,844) | 83.28 | 2.46 | 1.63 | 1.85 | 1.98 | 13.8 / 26.0 |
| `BC-04` | 8 | 1,027,556 (1,027,556) | 667.43 | 6.01 | 0.65 | 1.05 | 2.22 | 27.7 / 46.0 |

## 6. Gráficos Gerados (SVG)

- `plots/arch_comparison_mae.svg`
- `plots/arch_comparison_rmse.svg`
- `plots/arch_comparison_active_mae.svg`
- `plots/arch_comparison_std_ratio.svg`
- `plots/arch_comparison_active_f1.svg`
- `plots/arch_comparison_event_f1.svg`
- `plots/arch_comparison_learning_curves.svg`
- `plots/interval_neutral_period.svg`
- `plots/interval_active_movement.svg`
- `plots/interval_transition.svg`
- `plots/interval_worst_error.svg`
- `plots/interval_pitch_episode.svg`
- `plots/interval_roll_episode.svg`
- `plots/arch_comparison_latency_vram.svg`

## 7. Diretrizes de Interpretação Multicritério
- Não selecionar arquitetura exclusivamente por menor MAE global, menor val_loss, maior Std Ratio, maior frequência de movimentos ou quantidade de parâmetros.
- Um modelo que produz movimentos espúrios em períodos naturalmente neutros (FAR elevado) não deve ser considerado superior apenas por elevar Std Ratio.
- A validação final de pilotagem autônoma só poderá ser estabelecida posteriormente em loop fechado no simulador FPV.

## 8. Limitações Experimentais Registradas na Auditoria (`MEDIUM-3` e `MEDIUM-4`)
- **Divergência espacial (GAP em `BC-02` e `BC-03`):** `ResNet18BC` e `MobileNetV3SmallBC` utilizam `AdaptiveAvgPool2d((1, 1))` (Global Average Pooling) antes da cabeça regressora, divergindo da diretriz de preservação espacial adotada em `BC-01`/`BC-04`/`BC-05`. Isso pode atenuar pistas espaciais de posicionamento de obstáculos, mas **não há evidência causal** de que o GAP explique os resultados observados.
- **Assimetria de sementes:** `BC-01` agrega `3` sementes (`42`, `123`, `2026`), enquanto `BC-02`, `BC-03`, `BC-04` e `BC-05` possuem apenas `1` semente (`42`), impedindo estimativa de variância inter-sementes nessas quatro arquiteturas.
- **Benchmarks de inferência incompletos:** a Seção 5 cobre `BC-01` e `BC-04`; `BC-02`, `BC-03` e `BC-05` não tiveram benchmark de latência/VRAM executado nesta fase.
