# NeuroPilot — BC-01 CompactCNN: Relatório Consolidado de Resultados (E05-I4)

- **Gerado em (UTC):** `2026-12-15T14:09:00Z`
- **Execuções válidas consolidadas:** `4` (`full_train`: `3`, `no_i5_d_freeflight`: `1`)
- **Snapshot oficial:** `bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249`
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
| `bc01_v1_full_seed42` | `full_train` | 42 | 16 | 1 | 0.1036 | 0.0207 | 0.1350 | 45.4 | 238.8 | 0.2321 | 0.3005 |
| `bc01_v1_full_seed123` | `full_train` | 123 | 16 | 1 | 0.0998 | 0.0190 | 0.1230 | 45.7 | 238.8 | 0.2320 | 0.2905 |
| `bc01_v1_full_seed2026` | `full_train` | 2026 | 16 | 1 | 0.1033 | 0.0186 | 0.1244 | 45.9 | 238.8 | 0.2310 | 0.2933 |
| `bc01_v1a_ablation_seed42` | `no_i5_d_freeflight` | 42 | 17 | 2 | 0.1027 | 0.0148 | 0.1268 | 40.7 | 238.1 | 0.2316 | 0.3056 |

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
| `BC-00B` | `throttle` | 0.2527 | 0.2628 | -0.0977 | -0.1605 | N/A | 0.2630 | 0.2756 | 0.2257 | 0.9747 | 0.2527 | 0.2628 |
| `BC-00B` | `yaw` | 0.0719 | 0.1364 | -0.0203 | -0.0226 | N/A | 0.1552 | 0.2126 | 0.0152 | 0.5369 | 0.0360 | 0.0682 |
| `BC-00B` | `pitch` | 0.1864 | 0.3506 | -0.0498 | -0.0206 | N/A | 0.5161 | 0.6620 | 0.0619 | 0.9091 | 0.0932 | 0.1753 |
| `BC-00B` | `roll` | 0.0639 | 0.1729 | -0.0375 | -0.0495 | N/A | 0.3014 | 0.4108 | 0.0131 | 0.1792 | 0.0319 | 0.0865 |
| `BC-00B` | **Macro** | **0.1437** | **0.2307** | — | — | — | **0.3089** | **0.3903** | **0.0790** | **0.6500** | **0.1034** | **0.1482** |
| `BC-00C` | `throttle` | 0.2586 | 0.2698 | -0.1152 | -0.2229 | N/A | 0.2780 | 0.2899 | 0.2083 | 0.9747 | 0.2586 | 0.2698 |
| `BC-00C` | `yaw` | 0.0721 | 0.1363 | -0.0194 | -0.0207 | N/A | 0.1552 | 0.2124 | 0.0154 | 0.5369 | 0.0360 | 0.0681 |
| `BC-00C` | `pitch` | 0.1567 | 0.3650 | -0.1130 | -0.1061 | N/A | 0.5672 | 0.6971 | 0.0018 | 0.0000 | 0.0784 | 0.1825 |
| `BC-00C` | `roll` | 0.0628 | 0.1725 | -0.0355 | -0.0443 | N/A | 0.3002 | 0.4099 | 0.0120 | 0.1792 | 0.0314 | 0.0863 |
| `BC-00C` | **Macro** | **0.1375** | **0.2359** | — | — | — | **0.3251** | **0.4023** | **0.0594** | **0.4227** | **0.1011** | **0.1517** |
| **`BC-01` Full** | `throttle` | 0.2175±0.0103 | 0.2530±0.0044 | 0.0105±0.0278 | -0.0763±0.0373 | 0.0134±0.0332 | 0.1744±0.0240 | 0.2107±0.0191 | 0.3298±0.0258 | 0.9747±0.0000 | 0.2175±0.0103 | 0.2530±0.0044 |
| **`BC-01` Full** | `yaw` | 0.0907±0.0084 | 0.1432±0.0021 | -0.0065±0.0317 | -0.1269±0.0326 | -0.0718±0.0335 | 0.1603±0.0048 | 0.2145±0.0053 | 0.0433±0.0174 | 0.4399±0.0989 | 0.0454±0.0042 | 0.0716±0.0010 |
| **`BC-01` Full** | `pitch` | 0.1659±0.0042 | 0.3593±0.0016 | -0.1006±0.0062 | -0.0716±0.0094 | 0.1315±0.0060 | 0.5509±0.0055 | 0.6850±0.0033 | 0.0205±0.0062 | 0.7333±0.0833 | 0.0829±0.0021 | 0.1796±0.0008 |
| **`BC-01` Full** | `roll` | 0.0648±0.0002 | 0.1713±0.0020 | -0.0259±0.0101 | -0.0301±0.0241 | 0.0247±0.0465 | 0.2935±0.0076 | 0.4060±0.0052 | 0.0160±0.0015 | 0.5157±0.2173 | 0.0324±0.0001 | 0.0857±0.0010 |
| **`BC-01` Full** | **Macro** | **0.1347±0.0021** | **0.2317±0.0006** | — | — | — | **0.2947±0.0052** | **0.3791±0.0043** | **0.1024±0.0081** | **0.6659±0.0774** | **0.0945±0.0021** | **0.1475±0.0008** |

*(Referência diagnóstica no subconjunto alinhado `N = 601`: `BC-00D` Persistence Macro MAE=`0.0448`, RMSE=`0.1354`, Active-MAE=`0.1037` — não é política visual executável.)*

---

## 4. Comparação da Ablação (`Full Train` vs `no_i5_d_freeflight`, Seed 42)

> **Nota metodológica:** a ablação mantém a normalização RGB oficial do treino completo (`official_snapshot_full_train`) para isolar o efeito dos dados de treino sem alterar o snapshot. Diferenças observadas **não** devem ser interpretadas como efeito causal das colisões em `i5_d_freeflight`.

| Eixo | Full RMSE | Ablation RMSE | Δ RMSE (Abl-Full) | Full Active-MAE | Ablation Active-MAE | Full Pearson r | Ablation Pearson r |
|---|---:|---:|---:|---:|---:|---:|---:|
| `throttle` | 0.2578 | 0.2472 | -0.0106 | 0.1970 | 0.2073 | -0.0246 | 0.2530 |
| `yaw` | 0.1409 | 0.1434 | 0.0025 | 0.1625 | 0.1575 | -0.0753 | -0.0351 |
| `pitch` | 0.3577 | 0.3620 | 0.0042 | 0.5456 | 0.5581 | 0.1296 | 0.1521 |
| `roll` | 0.1720 | 0.1739 | 0.0019 | 0.2968 | 0.2994 | 0.0335 | -0.1238 |

---

## 5. Diagnóstico de Overfitting e Distribuição das Previsões

- **Seed 42 (`bc01_v1_full_seed42`):** melhor época `1` (train=`0.1005`, val=`0.1036`, ratio=`1.031`); época final `16` (train=`0.0207`, val=`0.1350`, degradação pós-best=`0.0314`).
- **Seed 123 (`bc01_v1_full_seed123`):** melhor época `1` (train=`0.1004`, val=`0.0998`, ratio=`0.994`); época final `16` (train=`0.0190`, val=`0.1230`, degradação pós-best=`0.0233`).
- **Seed 2026 (`bc01_v1_full_seed2026`):** melhor época `1` (train=`0.1008`, val=`0.1033`, ratio=`1.025`); época final `16` (train=`0.0186`, val=`0.1244`, degradação pós-best=`0.0211`).

### Distribuição real vs prevista e indicadores de colapso (Seed 42 de referência)

| Eixo | Std Ratio (pred/true) | Pred Neutro % vs Real Neutro % | Active Amp Ratio | Pred AC1 vs Real AC1 | Smooth Ratio | Flag Colapso (<0.25) |
|---|---:|---|---:|---|---:|---|
| `throttle` | 0.313 | 0.0% vs 27.7% | 0.663 | 0.978 vs 0.904 | 0.242 | `False` |
| `yaw` | 0.216 | 90.4% vs 59.5% | 0.154 | 0.888 vs 0.841 | 0.348 | `True` |
| `pitch` | 0.050 | 94.0% vs 72.6% | 0.043 | 0.906 vs 0.811 | 0.062 | `True` |
| `roll` | 0.080 | 100.0% vs 82.4% | 0.035 | 0.871 vs 0.628 | 0.109 | `True` |

---

## 6. Benchmark de Inferência (`batch_size = 1`)

# BC-01 CompactCNN — Benchmark de Inferência (`batch_size = 1`)

- **Data (UTC):** `2026-12-15T14:08:38Z`
- **Hardware:** `NVIDIA GeForce RTX 4060` (VRAM total: `7802.25 MiB`, PyTorch `2.14.1+cu126`, CUDA `12.6`)
- **Entrada:** `[1, 3, 126, 224]` (RGB `224x126`)
- **Parâmetros:** `879,844` | **Pesos FP32:** `3.356 MiB` | **Custo:** `83.282 MMACs` (`166.565 MFLOPs`)
- **Orçamento de referência (20 Hz):** `50.0 ms` por decisão

| Estágio / Modo | P50 (ms) | P95 (ms) | P99 (ms) | Média (ms) | FPS (P50) | VRAM Pico Aloc./Res. (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Pré-processamento RGB→Tensor (CPU) | 0.066 | 0.078 | 0.125 | 0.068 | 15107.8 | — |
| Transferência CPU→GPU (H2D) | 0.057 | 0.063 | 0.070 | 0.058 | 17550.6 | — |
| Inferência pura — CPU FP32 | 1.581 | 1.914 | 2.083 | 1.609 | 632.4 | CPU |
| Inferência pura — GPU FP32 | 0.506 | 0.638 | 0.741 | 0.519 | 1977.7 | 14.4 / 26.0 |
| Inferência pura — GPU AMP FP16 | 0.666 | 0.730 | 0.823 | 0.677 | 1501.5 | 13.8 / 26.0 |
| Ponta-a-ponta (Prep + H2D + GPU AMP FP16 + D2H) | 0.815 | 0.885 | 0.941 | 0.824 | 1226.8 | — |

> **Ressalva metodológica:** A referencia de 20 Hz implica orcamento total de 50 ms por decisao. A latencia isolada da CNN nao comprova viabilidade em tempo real em loop fechado, pois captura X11, redimensionamento, injecao uinput e jitter do sistema operacional tambem consomem parte desse orcamento.


---

## 7. Limitações e Governança Científica

- A partição de validação (`val`) contém uma única sessão curta (`i5_c_controlled`, 30,05 s, 602 amostras a 20 Hz, voo suave no Freestyle).
- `test` (`20261214-161027`) e `ood` (`20261213-162128`) permanecem estritamente bloqueados até a E05-I7.
- A CNN BC-01 opera com frame único (`T = 1`), sem observar velocidade angular ou derivada temporal entre frames.
- Métricas offline favoráveis **não** comprovam que a CNN consegue pilotar o drone em loop fechado no simulador FPV.
