# Revisão Metodológica `v2.1` — Diagnóstico de Overfitting (Resolução de `HIGH-1`)

> **Nota de preservação histórica:** este relatório foi gerado de forma não destrutiva exclusivamente a partir dos arquivos `training_history.csv` e `evaluation.json` existentes. Todos os artefatos históricos originais (`evaluation.json`, `report.md`, `predictions.parquet`, gráficos originais e checkpoints `.pt`) foram mantidos intactos e nenhum treinamento foi repetido.

## 1. Natureza da Correção (`HIGH-1`)

Na implementação original (`v1`/`v2.0`), `diagnostics.py` calculava razões e diferenças entre `val_loss` (sempre SmoothL1 físico não ponderado) e `train_loss` (SmoothL1 ponderado nas variantes V4; SmoothL1 normalizado com `throttle` em `[-1, 1]` nas variantes V5). Isso produzia razões em escalas incompatíveis — em especial subestimando o overfitting da `V5-B` (`1.4382` reportado vs `2.0485` real no espaço normalizado na melhor época, e `3.9415` vs `5.3612` na época final) e mascarando o regime real das variantes V4.

Na **Revisão `v2.1`**:
- **V1 / V2.1 / V3 / BC-02..BC-05 (convencionais):** comparam `train_loss` e `val_loss` no espaço físico não ponderado (`physical_unweighted`).
- **V4-A / V4-B / V4-C (ponderadas):** comparam `train_unweighted_loss` vs `val_unweighted_loss` no espaço físico não ponderado (`physical_unweighted`) e reportam separadamente o espaço ponderado de otimização (`train_weighted_loss` vs `val_weighted_loss`).
- **V5-A / V5-B (normalizadas):** comparam `train_loss` vs `val_normalized_loss` no espaço normalizado equivalente (`normalized_optimization_space`) e reportam separadamente `val_loss` físico (critério oficial de seleção `best.pt`), sem misturar escalas.

## 2. Execuções Afetadas (`V4-A/B/C`, `V5-A/B`) vs Controle (`V3 seed 42`)

| Run ID | Espaço `v2.1` | Melhor Época | Ratio Legado (Best) | **Ratio Corrigido `v2.1` (Best)** | Época Final | Ratio Legado (Final) | **Ratio Corrigido `v2.1` (Final)** | Δ Val Física pós-best |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bc01_v3_full_seed42` | `physical_unweighted` | 1 | 0.8349 | **0.8349** | 16 | 2.9182 | **2.9182** | 0.016502 |
| `bc01_v4a_activity_seed42` | `physical_unweighted` | 2 | 0.6666 | **0.9432** | 17 | 3.0649 | **3.4989** | 0.030299 |
| `bc01_v4b_axis_seed42` | `physical_unweighted` | 1 | 0.9478 | **0.8467** | 16 | 3.4338 | **3.5590** | 0.023579 |
| `bc01_v4c_combined_seed42` | `physical_unweighted` | 2 | 0.6452 | **0.9379** | 17 | 3.3515 | **3.9320** | 0.037459 |
| `bc01_v5a_scale_seed42` | `normalized_optimization_space` | 1 | 0.5874 | **0.8749** | 16 | 2.0734 | **2.9547** | 0.011477 |
| `bc01_v5b_tanh_seed42` | `normalized_optimization_space` | 11 | 1.4382 | **2.0485** | 26 | 3.9415 | **5.3612** | 0.027316 |

### Espaço Separado de Otimização (V4 Ponderado e V5 Normalizado)

| Run ID | Espaço de Otimização | Train @ Best | Val @ Best | Ratio @ Best | Train @ Final | Val @ Final | Ratio @ Final | Δ Val Otim. pós-best |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bc01_v3_full_seed42` | `physical_unweighted` | 0.112936 | 0.094295 | 0.8349 | 0.037968 | 0.110797 | 2.9182 | 0.016502 |
| `bc01_v4a_activity_seed42` | `weighted_optimization_space` | 0.149119 | 0.130402 | 0.8745 | 0.042317 | 0.158954 | 3.7563 | 0.028552 |
| `bc01_v4b_axis_seed42` | `weighted_optimization_space` | 0.101879 | 0.095371 | 0.9361 | 0.034987 | 0.123573 | 3.5320 | 0.028202 |
| `bc01_v4c_combined_seed42` | `weighted_optimization_space` | 0.155654 | 0.145805 | 0.9367 | 0.041140 | 0.185682 | 4.5134 | 0.039877 |
| `bc01_v5a_scale_seed42` | `normalized_action_space` | 0.161215 | 0.141050 | 0.8749 | 0.051209 | 0.151306 | 2.9547 | 0.010256 |
| `bc01_v5b_tanh_seed42` | `normalized_action_space` | 0.066285 | 0.135785 | 2.0485 | 0.031117 | 0.166826 | 5.3612 | 0.031041 |

## 3. Panorama Completo de Todas as Execuções Reprocessadas (`N = 19`)

| Exp | Run ID | Afetada `HIGH-1` | Espaço `v2.1` | Best Ep | Train Comp. (Best) | Val Comp. (Best) | Ratio `v2.1` (Best) | Final Ep | Ratio `v2.1` (Final) | Val Física (Best) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC-01` | `bc01_v1_full_seed123` | `nao` | `physical_unweighted` | 1 | 0.100352 | 0.099765 | 0.9942 | 16 | 6.4683 | 0.099765 |
| `BC-01` | `bc01_v1_full_seed2026` | `nao` | `physical_unweighted` | 1 | 0.100806 | 0.103331 | 1.0250 | 16 | 6.7067 | 0.103331 |
| `BC-01` | `bc01_v1_full_seed42` | `nao` | `physical_unweighted` | 1 | 0.100503 | 0.103575 | 1.0306 | 16 | 6.5137 | 0.103575 |
| `BC-01` | `bc01_v1a_ablation_seed42` | `nao` | `physical_unweighted` | 2 | 0.073317 | 0.102712 | 1.4009 | 17 | 8.5458 | 0.102712 |
| `BC-01` | `bc01_v2_1_full_seed123` | `nao` | `physical_unweighted` | 1 | 0.092529 | 0.110430 | 1.1935 | 16 | 6.3048 | 0.110430 |
| `BC-01` | `bc01_v2_1_full_seed2026` | `nao` | `physical_unweighted` | 3 | 0.065176 | 0.105887 | 1.6246 | 18 | 7.7975 | 0.105887 |
| `BC-01` | `bc01_v2_1_full_seed42` | `nao` | `physical_unweighted` | 1 | 0.092565 | 0.107346 | 1.1597 | 16 | 6.0795 | 0.107346 |
| `BC-01` | `bc01_v3_full_seed123` | `nao` | `physical_unweighted` | 6 | 0.066724 | 0.101423 | 1.5200 | 21 | 4.1034 | 0.101423 |
| `BC-01` | `bc01_v3_full_seed2026` | `nao` | `physical_unweighted` | 5 | 0.070343 | 0.099278 | 1.4113 | 20 | 4.1184 | 0.099278 |
| `BC-01` | `bc01_v3_full_seed42` | `nao` | `physical_unweighted` | 1 | 0.112936 | 0.094295 | 0.8349 | 16 | 2.9182 | 0.094295 |
| `BC-01` | `bc01_v4a_activity_seed42` | `sim` | `physical_unweighted` | 2 | 0.105387 | 0.099398 | 0.9432 | 17 | 3.4989 | 0.099398 |
| `BC-01` | `bc01_v4b_axis_seed42` | `sim` | `physical_unweighted` | 1 | 0.114047 | 0.096560 | 0.8467 | 16 | 3.5590 | 0.096560 |
| `BC-01` | `bc01_v4c_combined_seed42` | `sim` | `physical_unweighted` | 2 | 0.107070 | 0.100421 | 0.9379 | 17 | 3.9320 | 0.100421 |
| `BC-01` | `bc01_v5a_scale_seed42` | `sim` | `normalized_optimization_space` | 1 | 0.161215 | 0.141050 | 0.8749 | 16 | 2.9547 | 0.094698 |
| `BC-01` | `bc01_v5b_tanh_seed42` | `sim` | `normalized_optimization_space` | 11 | 0.066285 | 0.135785 | 2.0485 | 26 | 5.3612 | 0.095333 |
| `BC-02` | `bc02_resnet18_seed42` | `nao` | `physical_unweighted` | 1 | 0.103108 | 0.097753 | 0.9481 | 16 | 8.4367 | 0.097753 |
| `BC-03` | `bc03_mobilenetv3_seed42` | `nao` | `physical_unweighted` | 1 | 0.109290 | 0.093017 | 0.8511 | 16 | 1.8089 | 0.093017 |
| `BC-04` | `bc04_gru_t8_seed42` | `nao` | `physical_unweighted` | 2 | 0.085744 | 0.100680 | 1.1742 | 17 | 5.4774 | 0.100680 |
| `BC-05` | `bc05_lstm_t8_seed42` | `nao` | `physical_unweighted` | 1 | 0.107583 | 0.102268 | 0.9506 | 16 | 6.8559 | 0.102268 |

## 4. Gráficos Reprocessados (Escalas Separadas, Rev. `v2.1`)

Os gráficos abaixo foram regenerados em `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/` preservando os SVGs históricos originais:

- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v3_full_seed42_learning_curves_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v3_full_seed42_loss_by_axis_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v4a_activity_seed42_learning_curves_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v4a_activity_seed42_loss_by_axis_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v4b_axis_seed42_learning_curves_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v4b_axis_seed42_loss_by_axis_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v4c_combined_seed42_learning_curves_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v4c_combined_seed42_loss_by_axis_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v5a_scale_seed42_learning_curves_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v5a_scale_seed42_loss_by_axis_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v5b_tanh_seed42_learning_curves_v2_1.svg`
- `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/bc01_v5b_tanh_seed42_loss_by_axis_v2_1.svg`
