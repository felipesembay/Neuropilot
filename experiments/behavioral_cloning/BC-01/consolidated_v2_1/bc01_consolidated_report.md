# NeuroPilot — BC-01 CompactCNN: Relatório Consolidado de Resultados (E05-I4)

- **Gerado em (UTC):** `2026-12-16T00:34:50Z`
- **Execuções válidas consolidadas:** `7` (`full_train`: `3`, `no_i5_d_freeflight`: `0`)
- **Snapshot oficial:** `bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f`
- **Holdouts (`test`, `ood`):** bloqueados (não acessados nesta consolidação)

---

## 1. Arquitetura e Configuração Experimental

- **Arquitetura:** `CompactCNN` (5 blocos Conv2d 3x3 stride 2 + BN + SiLU + projeção 1x1 + Flatten espacial + MLP + `[sigmoid, tanh, tanh, tanh]`)
- **Parâmetros:** `879,844`
- **Custo computacional:** `83.282 MMACs` / `166.565 MFLOPs` por frame | Pesos FP32: `3.356 MiB`
- **Otimizador / Loss / Scheduler:** `AdamW(lr=0.0003, wd=0.0001)`, `SmoothL1Loss(beta=0.1, pesos iguais)`, `ReduceLROnPlateau(factor=0.5, patience=5)`, `EarlyStopping(patience=15)`
- **Batch / Workers / AMP:** `batch_size=64`, `num_workers=4`, `pin_memory=False`, `AMP FP16=True`, `dropout=0.1`, `augmentations=[]`

---

## 2. Resumo das Execuções Individuais (Treino e Recursos)

| Run ID | Regime | Seed | Épocas | Melhor Época | Best Val Loss | Final Train Loss | Final Val Loss | Tempo (s) | VRAM Pico Aloc. (MiB) | Macro RMSE | Macro Active-MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bc01_v2_1_full_seed42` | `v2_1_full_train` | 42 | 16 | 1 | 0.1073 | 0.0201 | 0.1220 | 79.4 | 238.8 | 0.2361 | 0.3107 |
| `bc01_v2_1_full_seed123` | `v2_1_full_train` | 123 | 16 | 1 | 0.1104 | 0.0191 | 0.1204 | 81.3 | 238.8 | 0.2406 | 0.3182 |
| `bc01_v2_1_full_seed2026` | `v2_1_full_train` | 2026 | 18 | 3 | 0.1059 | 0.0152 | 0.1188 | 88.5 | 238.8 | 0.2391 | 0.3076 |

### Execuções NÃO incluídas na consolidação (interrompidas, inválidas ou com falha)

- `bc01_overfit_sanity_s42` — status=`completed`, promotable=`False` (sem evaluation.json ou não concluída)

---

## 3. Tabela Comparativa: Baselines (`BC-00`) vs `BC-01 Full Train` (Média ± DP das Sementes, Validação `N = 602`)

| Modelo | Eixo | MAE | RMSE | Bias | R² | Pearson r | Active-MAE | Active-RMSE | Neutral-MAE | Dir. Agree (Ativo) | NMAE | NRMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC-00A` | `throttle` | 0.3394 | 0.4062 | -0.3248 | -1.7727 | N/A | 0.4686 | 0.4778 | 0.0031 | 0.0000 | 0.3394 | 0.4062 |
| `BC-00A` | `yaw` | 0.0719 | 0.1365 | -0.0209 | -0.0240 | N/A | 0.1553 | 0.2128 | 0.0150 | 0.0000 | 0.0359 | 0.0682 |
| `BC-00A` | `pitch` | 0.1567 | 0.3650 | -0.1130 | -0.1061 | N/A | 0.5672 | 0.6971 | 0.0018 | 0.0000 | 0.0784 | 0.1825 |
| `BC-00A` | `roll` | 0.0600 | 0.1711 | -0.0280 | -0.0276 | N/A | 0.2953 | 0.4069 | 0.0098 | 0.0000 | 0.0300 | 0.0856 |
| `BC-00A` | **Macro** | **0.1570** | **0.2697** | — | — | — | **0.3716** | **0.4487** | **0.0074** | **0.0000** | **0.1209** | **0.1856** |
| `BC-00B` | `throttle` | 0.2597 | 0.2711 | -0.1183 | -0.2350 | N/A | 0.2806 | 0.2924 | 0.2052 | 0.9747 | 0.2597 | 0.2711 |
| `BC-00B` | `yaw` | 0.0735 | 0.1356 | -0.0141 | -0.0109 | N/A | 0.1548 | 0.2109 | 0.0181 | 0.5369 | 0.0367 | 0.0678 |
| `BC-00B` | `pitch` | 0.1830 | 0.3516 | -0.0561 | -0.0262 | N/A | 0.5207 | 0.6653 | 0.0555 | 0.9091 | 0.0915 | 0.1758 |
| `BC-00B` | `roll` | 0.0635 | 0.1728 | -0.0369 | -0.0477 | N/A | 0.3010 | 0.4105 | 0.0127 | 0.1792 | 0.0317 | 0.0864 |
| `BC-00B` | **Macro** | **0.1449** | **0.2328** | — | — | — | **0.3143** | **0.3948** | **0.0729** | **0.6500** | **0.1049** | **0.1503** |
| `BC-00C` | `throttle` | 0.2762 | 0.2943 | -0.1647 | -0.4558 | N/A | 0.3213 | 0.3319 | 0.1587 | 0.9747 | 0.2762 | 0.2943 |
| `BC-00C` | `yaw` | 0.0724 | 0.1360 | -0.0175 | -0.0169 | N/A | 0.1550 | 0.2119 | 0.0161 | 0.5369 | 0.0362 | 0.0680 |
| `BC-00C` | `pitch` | 0.1567 | 0.3650 | -0.1130 | -0.1061 | N/A | 0.5672 | 0.6971 | 0.0018 | 0.0000 | 0.0784 | 0.1825 |
| `BC-00C` | `roll` | 0.0633 | 0.1727 | -0.0364 | -0.0466 | N/A | 0.3007 | 0.4103 | 0.0125 | 0.1792 | 0.0316 | 0.0864 |
| `BC-00C` | **Macro** | **0.1422** | **0.2420** | — | — | — | **0.3361** | **0.4128** | **0.0473** | **0.4227** | **0.1056** | **0.1578** |
| **`BC-01` Full** | `throttle` | 0.2431±0.0135 | 0.2831±0.0065 | -0.0703±0.0103 | -0.3475±0.0623 | 0.0125±0.1122 | 0.2410±0.0191 | 0.2846±0.0094 | 0.2486±0.0021 | 0.9494±0.0226 | 0.2431±0.0135 | 0.2831±0.0065 |
| **`BC-01` Full** | `yaw` | 0.0830±0.0054 | 0.1368±0.0023 | -0.0070±0.0032 | -0.0287±0.0338 | 0.0626±0.0794 | 0.1514±0.0055 | 0.2071±0.0036 | 0.0364±0.0085 | 0.5396±0.0586 | 0.0415±0.0027 | 0.0684±0.0011 |
| **`BC-01` Full** | `pitch` | 0.1637±0.0036 | 0.3625±0.0038 | -0.1077±0.0093 | -0.0912±0.0227 | 0.0947±0.0733 | 0.5601±0.0086 | 0.6918±0.0071 | 0.0141±0.0025 | 0.6768±0.1490 | 0.0819±0.0018 | 0.1813±0.0019 |
| **`BC-01` Full** | `roll` | 0.0655±0.0060 | 0.1720±0.0033 | -0.0320±0.0151 | -0.0383±0.0402 | 0.0524±0.0393 | 0.2962±0.0108 | 0.4075±0.0067 | 0.0162±0.0050 | 0.5126±0.2652 | 0.0327±0.0030 | 0.0860±0.0017 |
| **`BC-01` Full** | **Macro** | **0.1388±0.0026** | **0.2386±0.0023** | — | — | — | **0.3122±0.0054** | **0.3978±0.0036** | **0.0788±0.0024** | **0.6696±0.0661** | **0.0998±0.0029** | **0.1547±0.0019** |

*(Referência diagnóstica no subconjunto alinhado `N = 601`: `BC-00D` Persistence Macro MAE=`0.0448`, RMSE=`0.1354`, Active-MAE=`0.1037` — não é política visual executável.)*

---

## 4. Comparação da Ablação (`Full Train` vs `no_i5_d_freeflight`, Seed 42)

> **Nota metodológica:** a ablação mantém a normalização RGB oficial do treino completo (`official_snapshot_full_train`) para isolar o efeito dos dados de treino sem alterar o snapshot. Diferenças observadas **não** devem ser interpretadas como efeito causal das colisões em `i5_d_freeflight`.

_Aguardando conclusão das execuções `full_train` (seed 42) e `no_i5_d_freeflight` (seed 42)._

---

## 5. Diagnóstico de Overfitting e Distribuição das Previsões

- **Seed 42 (`bc01_v2_1_full_seed42`):** melhor época `1` (train=`0.0926`, val=`0.1073`, ratio=`1.160`); época final `16` (train=`0.0201`, val=`0.1220`, degradação pós-best=`0.0147`).
- **Seed 123 (`bc01_v2_1_full_seed123`):** melhor época `1` (train=`0.0925`, val=`0.1104`, ratio=`1.193`); época final `16` (train=`0.0191`, val=`0.1204`, degradação pós-best=`0.0100`).
- **Seed 2026 (`bc01_v2_1_full_seed2026`):** melhor época `3` (train=`0.0652`, val=`0.1059`, ratio=`1.625`); época final `18` (train=`0.0152`, val=`0.1188`, degradação pós-best=`0.0129`).

### Distribuição real vs prevista e indicadores de colapso (TODAS as sementes)

| Seed | Eixo | Std Ratio (pred/true) | Pred Neutro % vs Real Neutro % | Active Amp Ratio | Pred AC1 vs Real AC1 | Smooth Ratio | Flag Colapso (<0.25) |
|---:|---|---:|---|---:|---|---:|---|
| 42 | `throttle` | 0.425 | 3.2% vs 27.7% | 0.547 | 0.978 vs 0.904 | 0.327 | `False` |
| 42 | `yaw` | 0.181 | 93.7% vs 59.5% | 0.109 | 0.860 vs 0.841 | 0.308 | `True` |
| 42 | `pitch` | 0.040 | 97.7% vs 72.6% | 0.031 | 0.905 vs 0.811 | 0.048 | `True` |
| 42 | `roll` | 0.059 | 100.0% vs 82.4% | 0.033 | 0.896 vs 0.628 | 0.072 | `True` |
| 123 | `throttle` | 0.485 | 10.6% vs 27.7% | 0.521 | 0.972 vs 0.904 | 0.444 | `False` |
| 123 | `yaw` | 0.177 | 91.7% vs 59.5% | 0.131 | 0.836 vs 0.841 | 0.373 | `True` |
| 123 | `pitch` | 0.039 | 99.8% vs 72.6% | 0.025 | 0.869 vs 0.811 | 0.060 | `True` |
| 123 | `roll` | 0.068 | 99.7% vs 82.4% | 0.079 | 0.827 vs 0.628 | 0.105 | `True` |
| 2026 | `throttle` | 0.686 | 8.3% vs 27.7% | 0.628 | 0.912 vs 0.904 | 1.171 | `False` |
| 2026 | `yaw` | 0.325 | 71.1% vs 59.5% | 0.227 | 0.770 vs 0.841 | 0.820 | `False` |
| 2026 | `pitch` | 0.056 | 97.5% vs 72.6% | 0.028 | 0.819 vs 0.811 | 0.105 | `True` |
| 2026 | `roll` | 0.084 | 100.0% vs 82.4% | 0.040 | 0.800 vs 0.628 | 0.153 | `True` |

---

## 6. Benchmark de Inferência (`batch_size = 1`)

# BC-01 CompactCNN — Benchmark de Inferência (`batch_size = 1`)

- **Data (UTC):** `2026-12-16T00:34:39Z`
- **Hardware:** `NVIDIA GeForce RTX 4060` (VRAM total: `7802.25 MiB`, PyTorch `2.14.1+cu126`, CUDA `12.6`)
- **Entrada:** `[1, 3, 126, 224]` (RGB `224x126`)
- **Parâmetros:** `879,844` | **Pesos FP32:** `3.356 MiB` | **Custo:** `83.282 MMACs` (`166.565 MFLOPs`)
- **Orçamento de referência (20 Hz):** `50.0 ms` por decisão

| Estágio / Modo | P50 (ms) | P95 (ms) | P99 (ms) | Média (ms) | FPS (P50) | VRAM Pico Aloc./Res. (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Pré-processamento RGB→Tensor (CPU) | 0.059 | 0.093 | 0.112 | 0.064 | 17007.7 | — |
| Transferência CPU→GPU (H2D) | 0.057 | 0.069 | 0.073 | 0.059 | 17541.2 | — |
| Inferência pura — CPU FP32 | 1.449 | 1.666 | 1.764 | 1.466 | 690.3 | CPU |
| Inferência pura — GPU FP32 | 0.498 | 0.663 | 0.741 | 0.520 | 2007.4 | 14.4 / 26.0 |
| Inferência pura — GPU AMP FP16 | 0.664 | 0.969 | 1.098 | 0.718 | 1506.8 | 13.8 / 26.0 |
| Ponta-a-ponta (Prep + H2D + GPU AMP FP16 + D2H) | 0.861 | 1.138 | 1.312 | 0.908 | 1161.7 | — |

> **Ressalva metodológica:** A referencia de 20 Hz implica orcamento total de 50 ms por decisao. A latencia isolada da CNN nao comprova viabilidade em tempo real em loop fechado, pois captura X11, redimensionamento, injecao uinput e jitter do sistema operacional tambem consomem parte desse orcamento.


---

## 7. Limitações e Governança Científica

- A partição de validação (`val`) contém uma única sessão curta (`i5_c_controlled`, 30,05 s, 602 amostras a 20 Hz, voo suave no Freestyle).
- `test` (`20261214-161027`) e `ood` (`20261213-162128`) permanecem estritamente bloqueados até a E05-I7.
- A CNN BC-01 opera com frame único (`T = 1`), sem observar velocidade angular ou derivada temporal entre frames.
- Métricas offline favoráveis **não** comprovam que a CNN consegue pilotar o drone em loop fechado no simulador FPV.
