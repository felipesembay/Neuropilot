# NeuroPilot — E05-I4.2: Inventário e Comparação Quantitativa dos Datasets (`V1` vs `V2.1` vs `V3`)

- **Snapshot V1 (preservado):** `bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249` (`3404fa0eac47d2c8…`)
- **Snapshot V2.1 (preservado):** `bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f` (`15f1866ae3db43b9…`)
- **Snapshot V3 (novo):** `bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2` (`831423ba80027943…`)
- **Holdouts (`test` e `ood`):** bloqueados e não acessados.
- **Ressalva semântica:** faixas de `throttle` descrevem exclusivamente o sinal de controle; não se infere automaticamente decolagem ou pouso sem telemetria de altitude/contato.

---

## 1. Inventário das Sessões em `data/sessions/`

| Sessão | Nova pós-V2.1? | Cenário (visual) | Duração (s) | Frames 60 Hz | Est. 20 Hz | Técnico | Semântico | Elegível | Papel V3 | Motivo de Exclusão |
|---|---|---|---:|---:|---:|---|---|---|---|---|
| `20261213-162128` | Não | **warehouse** | 41.90 | 2,515 | 838 | `approved` | `approved` | `Sim` | `ood` | — |
| `20261214-161027` | Não | **freestyle** | 43.13 | 2,589 | 863 | `approved` | `approved` | `Sim` | `test` | — |
| `demo_002_freestyle` | Não | **freestyle** | 300.16 | 18,010 | 6,004 | `approved` | `approved` | `Sim` | `train` | — |
| `i5_a_idle_r2` | Não | **warehouse** | 10.05 | 604 | 201 | `approved` | `approved` | `Sim` | `excluded` | Teste diagnóstico estático de eixos/hardware da Etapa E03 (não-voo). |
| `i5_b_axes` | Não | **warehouse** | 15.15 | 910 | 303 | `approved` | `approved` | `Sim` | `excluded` | Teste diagnóstico estático de eixos/hardware da Etapa E03 (não-voo). |
| `i5_b_axes_r2` | Não | **warehouse** | 20.13 | 1,209 | 403 | `approved` | `approved` | `Sim` | `excluded` | Teste diagnóstico estático de eixos/hardware da Etapa E03 (não-voo). |
| `i5_b_roll` | Não | **freestyle** | 10.10 | 607 | 203 | `approved` | `approved` | `Sim` | `excluded` | Teste diagnóstico estático de eixos/hardware da Etapa E03 (não-voo). |
| `i5_c_controlled` | Não | **freestyle** | 30.05 | 1,804 | 602 | `approved` | `approved` | `Sim` | `val` | — |
| `i5_d_freeflight` | Não | **freestyle** | 60.12 | 3,608 | 1,203 | `approved` | `approved` | `Sim` | `train` | — |
| `v2_takeoff_landing_01` | Não | **freestyle** | 300.06 | 18,004 | 6,002 | `approved` | `approved` | `Sim` | `train` | — |
| `v2_takeoff_landing_02` | Não | **forest** | 60.08 | 3,606 | 1,202 | `approved` | `approved` | `Sim` | `excluded` | Mapa visual Forest/Nature fora do domínio Freestyle-first (mantida fora do treino V3 por decisão experimental). |
| `v3_descent_01` | **Sim** | **freestyle** | 180.14 | 10,809 | 3,603 | `approved` | `approved` | `Sim` | `train` | — |
| `v3_freeflight_01` | **Sim** | **freestyle** | 180.10 | 10,807 | 3,603 | `approved` | `approved` | `Sim` | `train` | — |
| `v3_obstacles_01` | **Sim** | **freestyle** | 300.16 | 18,010 | 6,004 | `approved` | `approved` | `Sim` | `train` | — |
| `v3_pitch_01` | **Sim** | **freestyle** | 60.08 | 3,606 | 1,202 | `approved` | `approved` | `Sim` | `train` | — |
| `v3_pitch_01_1` | **Sim** | **freestyle** | 90.14 | 5,409 | 1,803 | `approved` | `approved` | `Sim` | `train` | — |
| `v3_roll_01` | **Sim** | **freestyle** | 180.12 | 10,808 | 3,603 | `approved` | `approved` | `Sim` | `train` | — |
| `v3_yaw_01` | **Sim** | **freestyle** | 180.09 | 10,806 | 3,602 | `approved` | `approved` | `Sim` | `train` | — |

> **Validações complementares (`val_takeoff_landing_01` e `val_obstacles_01`):** não foram encontradas em `data/sessions/` no momento da construção do snapshot V3. Mantemos a validação histórica `i5_c_controlled` (`N = 602`) e deixamos pronto o avaliador dedicado (`scripts/evaluate_bc_complementary.py`) para avaliá-las separadamente com a normalização original de cada checkpoint assim que forem gravadas e aprovadas.

---

## 2. Evolução de Escala e Normalização (`V1` → `V2.1` → `V3`)

| Versão | Sessões Treino | Duração Total (min) | Frames 60 Hz | Amostras 20 Hz (`T=1`) | Batches/Época (`B=64`) | Normalização RGB `mean` (train-only) | Normalização RGB `std` (train-only) |
|---|---:|---:|---:|---:|---:|---|---|
| **`V1`** | 2 | 6.01 | 21,618 | **7,207** | `113` | `[0.565069, 0.652071, 0.675048]` | `[0.268657, 0.176919, 0.242664]` |
| **`V2.1`** | 3 | 11.01 | 39,622 | **13,209** | `207` | `[0.555162, 0.653373, 0.684334]` | `[0.259143, 0.172951, 0.243476]` |
| **`V3`** | 10 | 30.52 | 109,877 | **36,629** | `573` | `[0.562217, 0.652098, 0.680809]` | `[0.269816, 0.173881, 0.233058]` |

## 3. Estatísticas Descritivas e Percentis por Eixo (`V1` vs `V2.1` vs `V3`)

| Versão | Eixo | Média | Mediana | DP | P01 | P05 | P25 | P50 | P75 | P95 | P99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V1` | `throttle` | 0.7270 | 0.7096 | 0.2513 | 0.000 | 0.494 | 0.500 | 0.710 | 1.000 | 1.000 | 1.000 |
| `V1` | `yaw` | 0.0006 | 0.0015 | 0.2271 | -0.869 | -0.288 | -0.028 | 0.002 | 0.029 | 0.370 | 0.861 |
| `V1` | `pitch` | 0.0632 | 0.0000 | 0.3022 | -1.000 | 0.000 | -0.000 | 0.000 | 0.000 | 0.923 | 1.000 |
| `V1` | `roll` | -0.0095 | -0.0075 | 0.1964 | -1.000 | -0.098 | -0.025 | -0.008 | 0.000 | 0.142 | 0.916 |
| `V2.1` | `throttle` | 0.7065 | 0.6601 | 0.2572 | 0.000 | 0.489 | 0.500 | 0.660 | 1.000 | 1.000 | 1.000 |
| `V2.1` | `yaw` | 0.0069 | 0.0034 | 0.2301 | -0.912 | -0.271 | -0.012 | 0.003 | 0.028 | 0.367 | 0.907 |
| `V2.1` | `pitch` | 0.0569 | 0.0000 | 0.2752 | -1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.797 | 1.000 |
| `V2.1` | `roll` | -0.0088 | -0.0084 | 0.1720 | -0.905 | -0.076 | -0.025 | -0.008 | -0.000 | 0.113 | 0.758 |
| `V3` | `throttle` | 0.7147 | 0.6892 | 0.2760 | 0.000 | 0.357 | 0.500 | 0.689 | 1.000 | 1.000 | 1.000 |
| `V3` | `yaw` | -0.0180 | 0.0051 | 0.3193 | -1.000 | -0.656 | -0.054 | 0.005 | 0.032 | 0.496 | 1.000 |
| `V3` | `pitch` | 0.0551 | 0.0000 | 0.2810 | -1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.775 | 1.000 |
| `V3` | `roll` | -0.0159 | -0.0111 | 0.2263 | -1.000 | -0.135 | -0.026 | -0.011 | 0.000 | 0.133 | 0.991 |

## 4. Comandos Ativos (Proporção e Contagem Absoluta), Direção, Saturação e Dinâmica Temporal

| Versão | Eixo | Ativos (N) | Ativo% | Ativo+% | Ativo-% | Neutro% | Sat. Total% | Mean `|Δu|` | P95 `|Δu|` | AC1 (50ms) | AC5 (250ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V1` | `throttle` | 4,438 | 61.58% | 58.83% | 2.75% | 38.42% | 40.68% | 0.0398 | 0.2841 | 0.915 | 0.474 |
| `V1` | `yaw` | 3,167 | 43.94% | 22.19% | 21.76% | 56.06% | 1.35% | 0.0335 | 0.1797 | 0.898 | 0.499 |
| `V1` | `pitch` | 1,522 | 21.12% | 17.27% | 3.84% | 78.88% | 6.81% | 0.0678 | 0.5457 | 0.782 | 0.108 |
| `V1` | `roll` | 1,014 | 14.07% | 7.27% | 6.80% | 85.93% | 2.07% | 0.0402 | 0.2695 | 0.714 | 0.072 |
| `V2.1` | `throttle` | 8,069 | 61.09% | 57.08% | 4.01% | 38.91% | 37.35% | 0.0436 | 0.2736 | 0.917 | 0.467 |
| `V2.1` | `yaw` | 5,316 | 40.24% | 21.02% | 19.23% | 59.76% | 1.79% | 0.0340 | 0.1851 | 0.898 | 0.473 |
| `V2.1` | `pitch` | 2,394 | 18.12% | 15.01% | 3.11% | 81.88% | 5.44% | 0.0586 | 0.4633 | 0.779 | 0.083 |
| `V2.1` | `roll` | 1,599 | 12.11% | 6.15% | 5.96% | 87.89% | 1.45% | 0.0328 | 0.1928 | 0.714 | 0.064 |
| `V3` | `throttle` | 23,112 | 63.10% | 57.48% | 5.62% | 36.90% | 44.35% | 0.0380 | 0.2683 | 0.932 | 0.576 |
| `V3` | `yaw` | 17,494 | 47.76% | 22.26% | 25.50% | 52.24% | 5.68% | 0.0377 | 0.2116 | 0.931 | 0.632 |
| `V3` | `pitch` | 6,923 | 18.90% | 15.61% | 3.29% | 81.10% | 5.75% | 0.0544 | 0.4217 | 0.804 | 0.142 |
| `V3` | `roll` | 5,382 | 14.69% | 6.86% | 7.83% | 85.31% | 3.38% | 0.0387 | 0.2559 | 0.782 | 0.153 |

### Proporção de frames com os 3 eixos bipolares simultaneamente neutros (`0 / 1 / 2 / 3` bipolares ativos)

| Versão | 0 Bip. Ativos (todos neutros) | 1 Bipolar Ativo | 2 Bipolares Ativos | 3 Bipolares Ativos | Transições de Faixa Throttle% |
|---|---:|---:|---:|---:|---:|
| **`V1`** | 39.95% | 43.87% | 13.28% | 2.90% | 17.27% |
| **`V2.1`** | 46.04% | 40.06% | 11.28% | 2.62% | 19.63% |
| **`V3`** | 38.93% | 45.09% | 11.69% | 4.30% | 16.37% |

## 5. Cobertura de Throttle em Faixas Mutuamente Exclusivas (`V1` vs `V2.1` vs `V3`)

| Faixa (mutuamente exclusiva) | V1 (N / %) | V2.1 (N / %) | V3 (N / %) | Δ V3 − V2.1 (p.p.) | Δ V3 − V1 (p.p.) |
|---|---:|---:|---:|---:|---:|
| `[0.00, 0.05]` | 162 (2.25%) | 428 (3.24%) | **1,622 (4.43%)** | +1.19 | +2.18 |
| `(0.05, 0.25)` | 9 (0.12%) | 29 (0.22%) | **131 (0.36%)** | +0.14 | +0.23 |
| `[0.25, 0.45)` | 27 (0.38%) | 73 (0.55%) | **306 (0.83%)** | +0.28 | +0.46 |
| `[0.45, 0.55]` | 2,769 (38.42%) | 5,140 (38.91%) | **13,517 (36.90%)** | -2.01 | -1.52 |
| `(0.55, 0.75)` | 926 (12.85%) | 1,761 (13.33%) | **3,966 (10.83%)** | -2.51 | -2.02 |
| `[0.75, 0.95)` | 544 (7.55%) | 1,272 (9.63%) | **2,464 (6.73%)** | -2.90 | -0.82 |
| `[0.95, 1.00]` | 2,770 (38.44%) | 4,506 (34.11%) | **14,623 (39.92%)** | +5.81 | +1.49 |

## 6. Contribuição Individual de Cada Sessão no Treino V3 (20 Hz)

| Sessão | Amostras | % do Treino V3 | Duração (s) | `thr` Méd/DP/≤0.05%/(0.05,0.45)%/≥0.95% | `yaw` DP/Ativo% | `pitch` DP/Ativo% | `roll` DP/Ativo% | 3 Bip. Neutros% |
|---|---:|---:|---:|---|---|---|---|---:|
| `demo_002_freestyle` | 6,004 | 16.4% | 300.2 | 0.718/0.254/2.7%/0.53%/36.7% | 0.186/42.3% | 0.296/20.4% | 0.161/12.4% | 41.7% |
| `i5_d_freeflight` | 1,203 | 3.3% | 60.2 | 0.771/0.235/0.0%/0.33%/47.0% | 0.370/52.2% | 0.332/24.8% | 0.318/22.4% | 31.0% |
| `v2_takeoff_landing_01` | 6,002 | 16.4% | 300.1 | 0.682/0.262/4.4%/1.10%/28.9% | 0.234/35.8% | 0.238/14.5% | 0.137/9.7% | 53.4% |
| `v3_descent_01` | 3,603 | 9.8% | 180.2 | 0.622/0.300/9.2%/2.89%/29.1% | 0.235/37.9% | 0.257/16.5% | 0.200/11.3% | 49.5% |
| `v3_freeflight_01` | 3,603 | 9.8% | 180.2 | 0.653/0.329/11.8%/1.53%/37.8% | 0.243/44.6% | 0.266/16.8% | 0.163/12.1% | 44.2% |
| `v3_obstacles_01` | 6,004 | 16.4% | 300.2 | 0.734/0.275/3.9%/0.50%/44.5% | 0.260/46.3% | 0.282/18.3% | 0.198/14.2% | 39.5% |
| `v3_pitch_01` | 1,202 | 3.3% | 60.1 | 0.804/0.246/0.5%/0.58%/59.0% | 0.222/52.9% | 0.454/34.3% | 0.300/28.2% | 30.3% |
| `v3_pitch_01_1` | 1,803 | 4.9% | 90.2 | 0.791/0.284/4.7%/1.66%/56.7% | 0.352/66.2% | 0.355/30.3% | 0.364/28.1% | 19.2% |
| `v3_roll_01` | 3,603 | 9.8% | 180.2 | 0.782/0.269/2.5%/0.69%/56.2% | 0.278/49.8% | 0.288/26.1% | 0.386/26.7% | 30.6% |
| `v3_yaw_01` | 3,602 | 9.8% | 180.1 | 0.733/0.224/0.6%/2.33%/35.4% | 0.664/77.9% | 0.198/9.2% | 0.182/7.9% | 17.1% |

## 7. Top 12 Combinações Conjuntas de Movimentos em V3 (`throttle × bipolares ativos`)

| Combinação | Contagem V3 | % V3 |
|---|---:|---:|
| `thr>=0.95 | yaw` | 8,985 | 24.53% |
| `thr[0.45,0.55] | neutral_bipolars` | 8,571 | 23.40% |
| `thr(0.55,0.95) | yaw` | 3,936 | 10.75% |
| `thr>=0.95 | neutral_bipolars` | 3,238 | 8.84% |
| `thr[0.45,0.55] | pitch+roll` | 2,864 | 7.82% |
| `thr(0.55,0.95) | neutral_bipolars` | 1,790 | 4.89% |
| `thr>=0.95 | yaw+pitch+roll` | 1,130 | 3.08% |
| `thr<=0.05 | yaw` | 976 | 2.67% |
| `thr[0.45,0.55] | pitch` | 900 | 2.46% |
| `thr[0.45,0.55] | yaw` | 864 | 2.36% |
| `thr>=0.95 | yaw+pitch` | 542 | 1.48% |
| `thr<=0.05 | neutral_bipolars` | 482 | 1.32% |

## 8. Gráficos Comparativos Gerados (SVG Individuais)

- `experiments/behavioral_cloning/BC-01/v3_dataset_analysis/plots/v1_v2_1_v3_throttle_bands.svg`
- `experiments/behavioral_cloning/BC-01/v3_dataset_analysis/plots/v1_v2_1_v3_activity_rates.svg`
- `experiments/behavioral_cloning/BC-01/v3_dataset_analysis/plots/v1_v2_1_v3_axis_distributions.svg`
- `experiments/behavioral_cloning/BC-01/v3_dataset_analysis/plots/v1_v2_1_v3_autocorrelation.svg`
