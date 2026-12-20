# NeuroPilot — BC-01 CompactCNN: Relatório Consolidado de Resultados (E05-I4)

- **Gerado em (UTC):** `2026-12-16T04:31:57Z`
- **Execuções válidas consolidadas:** `10` (`full_train`: `3`, `no_i5_d_freeflight`: `0`)
- **Snapshot oficial:** `bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2`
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
| `bc01_v3_full_seed42` | `v3_full_train` | 42 | 16 | 1 | 0.0943 | 0.0380 | 0.1108 | 278.6 | 239.2 | 0.2309 | 0.2880 |
| `bc01_v3_full_seed123` | `v3_full_train` | 123 | 21 | 6 | 0.1014 | 0.0275 | 0.1127 | 373.4 | 239.2 | 0.2371 | 0.2921 |
| `bc01_v3_full_seed2026` | `v3_full_train` | 2026 | 20 | 5 | 0.0993 | 0.0279 | 0.1150 | 355.0 | 239.2 | 0.2346 | 0.2882 |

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
| `BC-00B` | `throttle` | 0.2569 | 0.2676 | -0.1101 | -0.2037 | N/A | 0.2736 | 0.2857 | 0.2133 | 0.9747 | 0.2569 | 0.2676 |
| `BC-00B` | `yaw` | 0.0760 | 0.1404 | -0.0389 | -0.0831 | N/A | 0.1566 | 0.2186 | 0.0211 | 0.4631 | 0.0380 | 0.0702 |
| `BC-00B` | `pitch` | 0.1821 | 0.3519 | -0.0580 | -0.0279 | N/A | 0.5221 | 0.6663 | 0.0537 | 0.9091 | 0.0911 | 0.1759 |
| `BC-00B` | `roll` | 0.0679 | 0.1744 | -0.0439 | -0.0676 | N/A | 0.3055 | 0.4134 | 0.0171 | 0.1792 | 0.0340 | 0.0872 |
| `BC-00B` | **Macro** | **0.1457** | **0.2336** | — | — | — | **0.3145** | **0.3960** | **0.0763** | **0.6315** | **0.1050** | **0.1502** |
| `BC-00C` | `throttle` | 0.2658 | 0.2790 | -0.1355 | -0.3087 | N/A | 0.2957 | 0.3069 | 0.1879 | 0.9747 | 0.2658 | 0.2790 |
| `BC-00C` | `yaw` | 0.0729 | 0.1358 | -0.0158 | -0.0137 | N/A | 0.1549 | 0.2114 | 0.0170 | 0.5369 | 0.0365 | 0.0679 |
| `BC-00C` | `pitch` | 0.1567 | 0.3650 | -0.1130 | -0.1061 | N/A | 0.5672 | 0.6971 | 0.0018 | 0.0000 | 0.0784 | 0.1825 |
| `BC-00C` | `roll` | 0.0648 | 0.1733 | -0.0391 | -0.0537 | N/A | 0.3024 | 0.4114 | 0.0140 | 0.1792 | 0.0324 | 0.0866 |
| `BC-00C` | **Macro** | **0.1400** | **0.2383** | — | — | — | **0.3300** | **0.4067** | **0.0552** | **0.4227** | **0.1032** | **0.1540** |
| **`BC-01` Full** | `throttle` | 0.1924±0.0058 | 0.2615±0.0096 | -0.0018±0.0268 | -0.1500±0.0837 | 0.2502±0.0005 | 0.1610±0.0199 | 0.2332±0.0241 | 0.2741±0.0319 | 0.9349±0.0166 | 0.1924±0.0058 | 0.2615±0.0096 |
| **`BC-01` Full** | `yaw` | 0.0914±0.0089 | 0.1437±0.0082 | -0.0188±0.0232 | -0.1371±0.1309 | 0.1136±0.0839 | 0.1490±0.0062 | 0.2089±0.0116 | 0.0522±0.0179 | 0.5505±0.0635 | 0.0457±0.0045 | 0.0718±0.0041 |
| **`BC-01` Full** | `pitch` | 0.1671±0.0044 | 0.3586±0.0020 | -0.0929±0.0057 | -0.0678±0.0119 | 0.0583±0.0372 | 0.5490±0.0063 | 0.6831±0.0053 | 0.0228±0.0085 | 0.8263±0.0748 | 0.0835±0.0022 | 0.1793±0.0010 |
| **`BC-01` Full** | `roll` | 0.0673±0.0019 | 0.1731±0.0004 | -0.0363±0.0017 | -0.0513±0.0053 | 0.0314±0.0192 | 0.2989±0.0028 | 0.4095±0.0013 | 0.0178±0.0029 | 0.3585±0.1658 | 0.0336±0.0010 | 0.0865±0.0002 |
| **`BC-01` Full** | **Macro** | **0.1295±0.0052** | **0.2342±0.0032** | — | — | — | **0.2895±0.0023** | **0.3837±0.0051** | **0.0917±0.0023** | **0.6675±0.0331** | **0.0888±0.0033** | **0.1498±0.0027** |

*(Referência diagnóstica no subconjunto alinhado `N = 601`: `BC-00D` Persistence Macro MAE=`0.0448`, RMSE=`0.1354`, Active-MAE=`0.1037` — não é política visual executável.)*

---

## 4. Comparação da Ablação (`Full Train` vs `no_i5_d_freeflight`, Seed 42)

> **Nota metodológica:** a ablação mantém a normalização RGB oficial do treino completo (`official_snapshot_full_train`) para isolar o efeito dos dados de treino sem alterar o snapshot. Diferenças observadas **não** devem ser interpretadas como efeito causal das colisões em `i5_d_freeflight`.

_Aguardando conclusão das execuções `full_train` (seed 42) e `no_i5_d_freeflight` (seed 42)._

---

## 5. Diagnóstico de Overfitting e Distribuição das Previsões

- **Seed 42 (`bc01_v3_full_seed42`):** melhor época `1` (train=`0.1129`, val=`0.0943`, ratio=`0.835`); época final `16` (train=`0.0380`, val=`0.1108`, degradação pós-best=`0.0165`).
- **Seed 123 (`bc01_v3_full_seed123`):** melhor época `6` (train=`0.0667`, val=`0.1014`, ratio=`1.520`); época final `21` (train=`0.0275`, val=`0.1127`, degradação pós-best=`0.0112`).
- **Seed 2026 (`bc01_v3_full_seed2026`):** melhor época `5` (train=`0.0703`, val=`0.0993`, ratio=`1.411`); época final `20` (train=`0.0279`, val=`0.1150`, degradação pós-best=`0.0157`).

### Distribuição real vs prevista e indicadores de colapso (TODAS as sementes)

| Seed | Eixo | Std Ratio (pred/true) | Pred Neutro % vs Real Neutro % | Active Amp Ratio | Pred AC1 vs Real AC1 | Smooth Ratio | Flag Colapso (<0.25) |
|---:|---|---:|---|---:|---|---:|---|
| 42 | `throttle` | 0.573 | 5.1% vs 27.7% | 0.803 | 0.973 vs 0.904 | 0.460 | `False` |
| 42 | `yaw` | 0.235 | 87.7% vs 59.5% | 0.121 | 0.896 vs 0.841 | 0.365 | `True` |
| 42 | `pitch` | 0.025 | 100.0% vs 72.6% | 0.028 | 0.917 vs 0.811 | 0.030 | `True` |
| 42 | `roll` | 0.044 | 100.0% vs 82.4% | 0.035 | 0.871 vs 0.628 | 0.064 | `True` |
| 123 | `throttle` | 0.741 | 11.5% vs 27.7% | 0.718 | 0.885 vs 0.904 | 1.412 | `False` |
| 123 | `yaw` | 0.563 | 51.3% vs 59.5% | 0.340 | 0.843 vs 0.841 | 1.121 | `False` |
| 123 | `pitch` | 0.109 | 82.9% vs 72.6% | 0.066 | 0.829 vs 0.811 | 0.177 | `True` |
| 123 | `roll` | 0.118 | 98.2% vs 82.4% | 0.045 | 0.779 vs 0.628 | 0.208 | `True` |
| 2026 | `throttle` | 0.769 | 8.5% vs 27.7% | 0.761 | 0.904 vs 0.904 | 1.222 | `False` |
| 2026 | `yaw` | 0.508 | 57.6% vs 59.5% | 0.330 | 0.792 vs 0.841 | 1.088 | `False` |
| 2026 | `pitch` | 0.064 | 91.9% vs 72.6% | 0.042 | 0.773 vs 0.811 | 0.127 | `True` |
| 2026 | `roll` | 0.130 | 96.3% vs 82.4% | 0.061 | 0.825 vs 0.628 | 0.197 | `True` |

---

## 6. Benchmark de Inferência (`batch_size = 1`)

# BC-01 CompactCNN — Benchmark de Inferência (`batch_size = 1`)

- **Data (UTC):** `2026-12-16T04:31:15Z`
- **Hardware:** `NVIDIA GeForce RTX 4060` (VRAM total: `7802.25 MiB`, PyTorch `2.14.1+cu126`, CUDA `12.6`)
- **Entrada:** `[1, 3, 126, 224]` (RGB `224x126`)
- **Parâmetros:** `879,844` | **Pesos FP32:** `3.356 MiB` | **Custo:** `83.282 MMACs` (`166.565 MFLOPs`)
- **Orçamento de referência (20 Hz):** `50.0 ms` por decisão

| Estágio / Modo | P50 (ms) | P95 (ms) | P99 (ms) | Média (ms) | FPS (P50) | VRAM Pico Aloc./Res. (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Pré-processamento RGB→Tensor (CPU) | 0.073 | 0.259 | 0.555 | 0.107 | 13681.0 | — |
| Transferência CPU→GPU (H2D) | 0.064 | 0.077 | 0.103 | 0.065 | 15686.0 | — |
| Inferência pura — CPU FP32 | 2.065 | 2.462 | 2.814 | 2.076 | 484.4 | CPU |
| Inferência pura — GPU FP32 | 0.776 | 1.630 | 1.791 | 0.897 | 1289.3 | 14.4 / 26.0 |
| Inferência pura — GPU AMP FP16 | 0.815 | 1.853 | 2.008 | 0.981 | 1227.6 | 13.8 / 26.0 |
| Ponta-a-ponta (Prep + H2D + GPU AMP FP16 + D2H) | 1.161 | 1.980 | 2.243 | 1.203 | 861.0 | — |

> **Ressalva metodológica:** A referencia de 20 Hz implica orcamento total de 50 ms por decisao. A latencia isolada da CNN nao comprova viabilidade em tempo real em loop fechado, pois captura X11, redimensionamento, injecao uinput e jitter do sistema operacional tambem consomem parte desse orcamento.


---

## 7. Limitações e Governança Científica

- A partição de validação (`val`) contém uma única sessão curta (`i5_c_controlled`, 30,05 s, 602 amostras a 20 Hz, voo suave no Freestyle).
- `test` (`20261214-161027`) e `ood` (`20261213-162128`) permanecem estritamente bloqueados até a E05-I7.
- A CNN BC-01 opera com frame único (`T = 1`), sem observar velocidade angular ou derivada temporal entre frames.
- Métricas offline favoráveis **não** comprovam que a CNN consegue pilotar o drone em loop fechado no simulador FPV.
