# NeuroPilot — E05-I4.1: Inventário de Sessões e Comparação Quantitativa de Datasets (`V1` vs `V2.1`)

- **Snapshot V1 (preservado integralmente):** `bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249` (`manifest_digest = 3404fa0eac47d2c8…`)
- **Snapshot V2.1 (novo, versionado):** `bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f` (`manifest_digest = 15f1866ae3db43b9…`)
- **Normalização RGB V1 (train-only):** `mean = [0.565069, 0.652071, 0.675048]`, `std = [0.268657, 0.176919, 0.242664]`
- **Normalização RGB V2.1 (train-only):** `mean = [0.555162, 0.653373, 0.684334]`, `std = [0.259143, 0.172951, 0.243476]`
- **Holdouts (`test` e `ood`):** estritamente bloqueados e **não** acessados nesta análise.
- **Ressalva semântica obrigatória:** faixas de `throttle` baixo ou alto refletem apenas distribuição do sinal de comando. Sem telemetria de altitude, velocidade ou contato com o solo, nenhum trecho é classificado automaticamente como decolagem ou pouso.

---

## 1. Inventário Completo das Sessões em `data/sessions/`

| Sessão | Nova pós-V1? | Mapa (meta / visual) | Duração (s) | Frames (60 Hz) | Est. 20 Hz | Técnico | Semântico | Elegível | Papel V2.1 | Motivo de Exclusão |
|---|---|---|---:|---:|---:|---|---|---|---|---|
| `20261213-162128` | Não | null / **warehouse** | 41.90 | 2,515 | 838 | `approved` | `approved` | `Sim` | `ood` | — |
| `20261214-161027` | Não | null / **freestyle** | 43.13 | 2,589 | 863 | `approved` | `approved` | `Sim` | `test` | — |
| `demo_002_freestyle` | Não | null / **freestyle** | 300.16 | 18,010 | 6,004 | `approved` | `approved` | `Sim` | `train` | — |
| `i5_a_idle_r2` | Não | null / **warehouse** | 10.05 | 604 | 201 | `approved` | `approved` | `Sim` | `excluded` | Teste diagnóstico de hardware/eixos da Etapa E03 (não-voo). |
| `i5_b_axes` | Não | null / **warehouse** | 15.15 | 910 | 303 | `approved` | `approved` | `Sim` | `excluded` | Teste diagnóstico de hardware/eixos da Etapa E03 (não-voo). |
| `i5_b_axes_r2` | Não | null / **warehouse** | 20.13 | 1,209 | 403 | `approved` | `approved` | `Sim` | `excluded` | Teste diagnóstico de hardware/eixos da Etapa E03 (não-voo). |
| `i5_b_roll` | Não | null / **freestyle** | 10.10 | 607 | 203 | `approved` | `approved` | `Sim` | `excluded` | Teste diagnóstico de hardware/eixos da Etapa E03 (não-voo). |
| `i5_c_controlled` | Não | null / **freestyle** | 30.05 | 1,804 | 602 | `approved` | `approved` | `Sim` | `val` | — |
| `i5_d_freeflight` | Não | null / **freestyle** | 60.12 | 3,608 | 1,203 | `approved` | `approved` | `Sim` | `train` | — |
| `v2_takeoff_landing_01` | **Sim** | null / **freestyle** | 300.06 | 18,004 | 6,002 | `approved` | `approved` | `Sim` | `train` | — |
| `v2_takeoff_landing_02` | **Sim** | null / **forest** | 60.08 | 3,606 | 1,202 | `approved` | `pending` | `Não` | `excluded` | Revisão semântica pendente (eligible_for_training=false: semantic_review_pending) e mapa visual Forest/Nature distinto do domínio Freestyle-first. |
| `v2_takeoff_landing_03_warehouse` | **Sim** | null / **warehouse** | 120.11 | 7,207 | 2,400 | `rejected` | `pending` | `Não` | `excluded` | Reprovada tecnicamente (local_fps_below_minimum: janela mínima 33.0 FPS < 54 FPS), revisão semântica pendente e mapa Warehouse fora do treino Freestyle-first. |

### Decisão sobre Validação Complementar

- Entre as 3 novas sessões gravadas após a V1, **apenas `v2_takeoff_landing_01`** está oficialmente elegível e pertence ao mapa Freestyle (`v2_takeoff_landing_02` está com `semantic_review_pending` e foi gravada no mapa visual `Forest`; `v2_takeoff_landing_03_warehouse` foi reprovada por `local_fps_below_minimum = 33,0 FPS < 54 FPS`, além de estar pendente e no mapa `Warehouse`).
- Portanto, **não há sessões Freestyle elegíveis excedentes** para montar uma validação complementar independente sem retirar `v2_takeoff_landing_01` do treino. Mantemos a validação histórica `i5_c_controlled` (`N = 602` a 20 Hz) idêntica entre V1 e V2.1, e registramos a necessidade de 1–2 novas sessões curtas Freestyle oficialmente aprovadas para futura validação complementar.

---

## 2. Comparação Global do Conjunto de Treinamento (`V1` vs `V2.1`, 20 Hz, `T = 1`)

- **Volume de treino:** `7,207` amostras (`360.36 s` = `6.01 min`, 2 sessões, `113` batches/época com `B=64`) → **`13,209` amostras** (`660.46 s` = `11.01 min`, 3 sessões, **`207` batches/época** com `B=64`) — ganho de **`+6,002` amostras (`+83.28%`)**.

### 2.1 Estatísticas descritivas e percentis por eixo (`V1` vs `V2.1`)

| Conjunto | Eixo | Média | Mediana | DP | P01 | P05 | P25 | P50 | P75 | P95 | P99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V1 Train` | `throttle` | 0.7270 | 0.7096 | 0.2513 | 0.000 | 0.494 | 0.500 | 0.710 | 1.000 | 1.000 | 1.000 |
| `V1 Train` | `yaw` | 0.0006 | 0.0015 | 0.2271 | -0.869 | -0.288 | -0.028 | 0.002 | 0.029 | 0.370 | 0.861 |
| `V1 Train` | `pitch` | 0.0632 | 0.0000 | 0.3022 | -1.000 | 0.000 | -0.000 | 0.000 | 0.000 | 0.923 | 1.000 |
| `V1 Train` | `roll` | -0.0095 | -0.0075 | 0.1964 | -1.000 | -0.098 | -0.025 | -0.008 | 0.000 | 0.142 | 0.916 |
| `V2.1 Train` | `throttle` | 0.7065 | 0.6601 | 0.2572 | 0.000 | 0.489 | 0.500 | 0.660 | 1.000 | 1.000 | 1.000 |
| `V2.1 Train` | `yaw` | 0.0069 | 0.0034 | 0.2301 | -0.912 | -0.271 | -0.012 | 0.003 | 0.028 | 0.367 | 0.907 |
| `V2.1 Train` | `pitch` | 0.0569 | 0.0000 | 0.2752 | -1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.797 | 1.000 |
| `V2.1 Train` | `roll` | -0.0088 | -0.0084 | 0.1720 | -0.905 | -0.076 | -0.025 | -0.008 | -0.000 | 0.113 | 0.758 |

### 2.2 Neutros, ativos, extremos, saturação e primeira diferença (`V1` vs `V2.1`)

| Conjunto | Eixo | Neutro% | Ativo% | Ativo+% | Ativo-% | Extremo% | Sat. Baixa% | Sat. Alta% | Mean `|Δu|` | P95 `|Δu|` | `Δu==0`% | AC1 (50ms) | AC5 (250ms) | AC20 (1s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V1 Train` | `throttle` | 38.42 | 61.58 | 58.83 | 2.75 | 42.82 | 2.25 | 38.44 | 0.0398 | 0.2841 | 52.80 | 0.915 | 0.474 | 0.330 |
| `V1 Train` | `yaw` | 56.06 | 43.94 | 22.19 | 21.76 | 2.50 | 0.79 | 0.56 | 0.0335 | 0.1797 | 16.14 | 0.898 | 0.499 | 0.188 |
| `V1 Train` | `pitch` | 78.88 | 21.12 | 17.27 | 3.84 | 8.30 | 2.11 | 4.70 | 0.0678 | 0.5457 | 69.09 | 0.782 | 0.108 | -0.002 |
| `V1 Train` | `roll` | 85.93 | 14.07 | 7.27 | 6.80 | 2.90 | 1.32 | 0.75 | 0.0402 | 0.2695 | 13.16 | 0.714 | 0.072 | -0.009 |
| `V2.1 Train` | `throttle` | 38.91 | 61.09 | 57.08 | 4.01 | 39.97 | 3.24 | 34.11 | 0.0436 | 0.2736 | 46.40 | 0.917 | 0.467 | 0.316 |
| `V2.1 Train` | `yaw` | 59.76 | 40.24 | 21.02 | 19.23 | 2.90 | 0.91 | 0.88 | 0.0340 | 0.1851 | 15.14 | 0.898 | 0.473 | 0.212 |
| `V2.1 Train` | `pitch` | 81.88 | 18.12 | 15.01 | 3.11 | 6.72 | 1.47 | 3.97 | 0.0586 | 0.4633 | 72.16 | 0.779 | 0.083 | 0.021 |
| `V2.1 Train` | `roll` | 87.89 | 12.11 | 6.15 | 5.96 | 2.12 | 0.90 | 0.55 | 0.0328 | 0.1928 | 12.96 | 0.714 | 0.064 | 0.012 |

### 2.3 Estatísticas por sessão individual de treinamento (20 Hz)

| Sessão | Amostras | Duração (s) | `thr` Méd/DP/Ativo%/≤0.05%/≥0.95% | `yaw` DP/Ativo% | `pitch` Méd/DP/Ativo% | `roll` DP/Ativo% | `r(thr, pit)` |
|---|---:|---:|---|---|---|---|---:|
| `demo_002_freestyle` | 6,004 | 300.21 | 0.718 / 0.254 / 61.5% / 2.70% / 36.7% | 0.186 / 42.3% | +0.061 / 0.296 / 20.4% | 0.161 / 12.4% | -0.096 |
| `i5_d_freeflight` | 1,203 | 60.15 | 0.771 / 0.235 / 61.8% / 0.00% / 47.0% | 0.370 / 52.2% | +0.074 / 0.332 / 24.8% | 0.318 / 22.4% | -0.008 |
| `v2_takeoff_landing_01` | 6,002 | 300.11 | 0.682 / 0.262 / 60.5% / 4.43% / 28.9% | 0.234 / 35.8% | +0.049 / 0.238 / 14.5% | 0.137 / 9.7% | 0.015 |

---

## 3. Cobertura de Throttle em Faixas Mutuamente Exclusivas (Sem Dupla Contagem)

| Faixa (mutuamente exclusiva) | V1 Contagem | V1 % | `v2_takeoff_landing_01` Contagem | `v2_takeoff_landing_01` % | V2.1 Contagem | V2.1 % | Δ V2.1 − V1 (p.p.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[0.00, 0.05]` | 162 | 2.25% | 266 | 4.43% | 428 | 3.24% | +0.99 |
| `(0.05, 0.25)` | 9 | 0.12% | 20 | 0.33% | 29 | 0.22% | +0.10 |
| `[0.25, 0.45)` | 27 | 0.38% | 46 | 0.77% | 73 | 0.55% | +0.18 |
| `[0.45, 0.55]` | 2,769 | 38.42% | 2,371 | 39.50% | 5,140 | 38.91% | +0.49 |
| `(0.55, 0.75)` | 926 | 12.85% | 835 | 13.91% | 1,761 | 13.33% | +0.48 |
| `[0.75, 0.95)` | 544 | 7.55% | 728 | 12.13% | 1,272 | 9.63% | +2.08 |
| `[0.95, 1.00]` | 2,770 | 38.44% | 1,736 | 28.92% | 4,506 | 34.11% | -4.32 |
| **Total verificado (100,00%)** | **7,207** | **100,00%** | **6,002** | **100,00%** | **13,209** | **100,00%** | **0,00** |

### 3.1 Transições entre faixas de throttle (intrassegmento, passo de 50 ms)

- **V1 Train:** `1,244` mudanças de faixa em `7,205` passos (`17.27%`; subida: `666`, descida: `578`, saltos ≥ 2 faixas: `387`).
- **V2.1 Train:** `2,592` mudanças de faixa em `13,206` passos (`19.63%`; subida: `1386`, descida: `1206`, saltos ≥ 2 faixas: `671`).

### 3.2 Duração e frequência de pulsos de throttle (intrassegmento, sem rótulo semântico)

| Regime de Sinal | V1 Pulsos (pulsos/min) | V1 Duração Méd / Med / P95 (s) | V2.1 Pulsos (pulsos/min) | V2.1 Duração Méd / Med / P95 (s) |
|---|---:|---|---:|---|
| `Throttle ≤ 0,05` | 12 (2.00/min) | 0.68 / 0.40 / 2.05 | 31 (2.82/min) | 0.69 / 0.20 / 2.80 |
| `Throttle < 0,45` | 23 (3.83/min) | 0.43 / 0.20 / 1.08 | 48 (4.36/min) | 0.55 / 0.20 / 2.59 |
| `Throttle > 0,55` | 269 (44.79/min) | 0.79 / 0.35 / 3.13 | 540 (49.06/min) | 0.70 / 0.40 / 2.25 |
| `Throttle ≥ 0,95` | 261 (43.46/min) | 0.53 / 0.25 / 1.65 | 484 (43.97/min) | 0.47 / 0.20 / 1.55 |

---

## 4. Distribuição Conjunta e Correlações (`throttle × pitch` e Defasagens)

- **Correlação instantânea `r(throttle, pitch)`:** V1 = `-0.0795` → V2.1 = `-0.0383`.
- **Eixos bipolares simultaneamente ativos (0 / 1 / 2 / 3 eixos):**
  - V1: `{'0': 39.947, '1': 43.874, '2': 13.279, '3': 2.9}`
  - V2.1: `{'0': 46.044, '1': 40.056, '2': 11.28, '3': 2.619}`

### Correlação cruzada `corr(throttle[t], pitch[t + lag])`

| Lag (passos @ 20 Hz / ms) | V1 `r` | V2.1 `r` |
|---|---:|---:|
| `-10` (`-500 ms`) | 0.0553 | 0.1146 |
| `-5` (`-250 ms`) | 0.0420 | 0.0801 |
| `-3` (`-150 ms`) | -0.0485 | -0.0044 |
| `-2` (`-100 ms`) | -0.0830 | -0.0383 |
| `-1` (`-50 ms`) | -0.0949 | -0.0520 |
| `+0` (`+0 ms`) | -0.0795 | -0.0383 |
| `+1` (`+50 ms`) | -0.0433 | -0.0041 |
| `+2` (`+100 ms`) | 0.0033 | 0.0396 |
| `+3` (`+150 ms`) | 0.0517 | 0.0845 |
| `+5` (`+250 ms`) | 0.1127 | 0.1444 |
| `+10` (`+500 ms`) | 0.1273 | 0.1302 |

### Top 10 combinações conjuntas (`throttle × bipolares ativos`) em V2.1

| Combinação | Contagem V2.1 | % V2.1 |
|---|---:|---:|
| `thr[0.45,0.55] | neutral_bipolars` | 3,492 | 26.44% |
| `thr>=0.95 | yaw` | 2,643 | 20.01% |
| `thr(0.55,0.95) | yaw` | 1,521 | 11.52% |
| `thr>=0.95 | neutral_bipolars` | 1,219 | 9.23% |
| `thr(0.55,0.95) | neutral_bipolars` | 1,159 | 8.77% |
| `thr[0.45,0.55] | pitch+roll` | 964 | 7.30% |
| `thr[0.45,0.55] | pitch` | 420 | 3.18% |
| `thr<=0.05 | yaw` | 238 | 1.80% |
| `thr>=0.95 | yaw+pitch+roll` | 208 | 1.57% |
| `thr>=0.95 | yaw+pitch` | 197 | 1.49% |

### Gráficos comparativos gerados (SVG individuais)

- `experiments/behavioral_cloning/BC-01/v2_1_dataset_analysis/plots/v1_vs_v2_1_throttle_bands.svg`
- `experiments/behavioral_cloning/BC-01/v2_1_dataset_analysis/plots/v1_vs_v2_1_axis_distributions.svg`
- `experiments/behavioral_cloning/BC-01/v2_1_dataset_analysis/plots/v1_vs_v2_1_activity_rates.svg`
- `experiments/behavioral_cloning/BC-01/v2_1_dataset_analysis/plots/v1_vs_v2_1_autocorrelation.svg`
- `experiments/behavioral_cloning/BC-01/v2_1_dataset_analysis/plots/v1_vs_v2_1_throttle_pitch_crosscorr.svg`
