# NeuroPilot — `E05-I7`: Avaliação Final Protegida (Holdouts `Test` e `OOD`)

**Data de execução (UTC):** `2026-12-20T19:49:17Z`  
**Commits de referência:** `fd6a793`, `603d27e`  
**Protocolo congelado antes do acesso aos holdouts:** [`protocol_frozen.json`](../../experiments/behavioral_cloning/final_evaluation_e05_i7/protocol_frozen.json) (`SHA-256: b368a37a1fe8821f7da16f52649e71449f5a8632bfb207488d4ca833f9007fe9`)  
**Snapshot congelado utilizado:** `bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2` (`manifest_digest: 831423ba800279435d8a3ef1dec2aa1ad0662e6175199473308ab9bb8191767d`)  
**Hardware de inferência:** NVIDIA GeForce RTX 4060 (`PyTorch 2.14.1+cu126`, FP32 determinístico, `model.eval()`, `torch.no_grad()`, `shuffle=False`)

> **Advertência científica fundamental:** Todas as métricas apresentadas neste relatório correspondem a **avaliação offline em malha aberta**. Elas **não comprovam capacidade de pilotagem autônoma** em malha fechada no simulador FPV. Além disso, os frames consecutivos a `20 Hz` são fortemente autocorrelacionados e **não** constituem observações estatisticamente independentes; portanto, não são feitas afirmações de superioridade estatística por testes clássicos.

---

## 1. Protocolo Congelado, Integridade e Proveniência

Antes de acessar qualquer amostra de `test` ou `ood`, o protocolo foi congelado em [`protocol_frozen.md`](../../experiments/behavioral_cloning/final_evaluation_e05_i7/protocol_frozen.md) e [`protocol_frozen.json`](../../experiments/behavioral_cloning/final_evaluation_e05_i7/protocol_frozen.json). As proteções padrão de holdout (`enforce_split_access(split, allow_holdout_eval=False)`) permaneceram **intactas no código-fonte**; a execução única de `E05-I7` utilizou exclusivamente a autorização explícita `--authorize-protected-holdout-eval` em [`scripts/run_final_evaluation_e05_i7.py`](../../scripts/run_final_evaluation_e05_i7.py) dentro de `verified_snapshot_guard()`.

### 1.1 Candidatos Congelados (`seed 42`, exclusivamente `best.pt` pré-selecionados)

| Candidato | Tier Pré-Registrado | Run ID | Arquitetura (`T`) | Melhor Época | Normalização RGB Verificada | Rep. Interna | `best.pt` SHA-256 (16 hex) | Config SHA-256 (16 hex) |
|---|---|---|---|---:|---|---|---|---|
| **BC-01 V3** | Prioritário (conservador) | `bc01_v3_full_seed42` | `CompactCNN` (`T=1`) | 1 | `snapshot_v3_train` | `physical_sigmoid` | `e8b6c0bc5e54cf2c` | `08c10697b1360f7c` |
| **BC-01 V5-B** | Prioritário (eventos) | `bc01_v5b_tanh_seed42` | `CompactCNN` (`T=1`) | 11 | `snapshot_v3_train` | `normalized_tanh` | `d4658a90b3069d02` | `210db34a29a8eb17` |
| **BC-01 V5-A** | Alternativo | `bc01_v5a_scale_seed42` | `CompactCNN` (`T=1`) | 1 | `snapshot_v3_train` | `normalized_sigmoid` | `ce5556316afdd8d0` | `73ee44168966689a` |
| **BC-01 V4-C** | Alternativo | `bc01_v4c_combined_seed42` | `CompactCNN` (`T=1`) | 2 | `snapshot_v3_train` | `physical_sigmoid` | `01955a80f0a72026` | `77d829c75c30ff74` |
| **BC-03 MobileNetV3** | Alternativo | `bc03_mobilenetv3_seed42` | `MobileNetV3SmallBC` (`T=1`) | 1 | `imagenet_official` | `physical_sigmoid` | `14ae00c8dd023089` | `bc7b51ac97881e77` |

### 1.2 Verificação do Contrato de Inferência (`MEDIUM-1`)
Todos os 5 candidatos foram carregados exclusivamente via `load_model_from_checkpoint()` e validados via `get_checkpoint_inference_contract()`:
- `public_output_space == "physical"`, `forward_returns_physical == True`, `apply_external_throttle_decode == False` em 5/5 checkpoints;
- **Nenhuma decodificação externa adicional de `throttle`** foi aplicada às variantes `V5-A` e `V5-B` (evitando dupla conversão);
- Todas as saídas previstas (`863` amostras no `test` + `838` no `ood` × 5 modelos = `8.505` inferências) foram verificadas como finitas e dentro dos limites físicos (`throttle ∈ [0, 1]`, `yaw/pitch/roll ∈ [-1, 1]`);
- A normalização RGB específica de cada checkpoint foi validada contra o protocolo congelado (`mean=[0.562217, 0.652098, 0.680809]`, `std=[0.269816, 0.173881, 0.233058]` para os quatro modelos `BC-01`; `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` para `BC-03 MobileNetV3`).

### 1.3 Populações Protegidas Avaliadas Separadamente
1. **`test` (in-domain protegido):** sessão `20261214-161027`, mapa `Freestyle`, `N = 863` frames @ `20 Hz` (mesmo mapa do treino V3, sessão inédita).
2. **`ood` (fora do domínio protegido):** sessão `20261213-162128`, mapa `Warehouse`, `N = 838` frames @ `20 Hz` (ambiente interno completamente ausente do treino V3).

> **Reconhecimento metodológico de exposição exploratória prévia:** conforme registrado na Seção 3 do protocolo, características agregadas dessas sessões foram inspecionadas na auditoria inicial do acervo (`E05-I1`, `dataset_assessment.md`), mas **nenhuma delas foi utilizada em treinamento, normalização RGB, ajuste de hiperparâmetros ou seleção de checkpoints**.

---

## 2. Resultados na Partição Protegida `Test` (`20261214-161027`, Mapa `Freestyle`, `N = 863`)

### 2.1 Visão Macro — Modelos Visuais vs Baselines `BC-00`

| Modelo | Categoria | N | Macro MAE | Macro RMSE | Active-MAE | Neutral-MAE | Active F1 | Event F1 (`±150 ms`) | FAR | Dir. Acc (TA) | Colapso (`<0.25`) | Interm. Throttle MAE | Sat. Throttle `(lo/hi)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC-00A Neutral` | Baseline constante | 863 | 0.1686 | 0.3079 | 0.4282 | 0.0090 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/4 | 0.0233 | `0.0% / 0.0%` |
| `BC-00B Mean` | Baseline constante | 863 | 0.1710 | **0.2873** | 0.3797 | 0.0770 | 0.2998 | 0.0000 | 0.5000 | 0.7599 | 4/4 | 0.2003 | `0.0% / 0.0%` |
| `BC-00C Median` | Baseline constante | 863 | 0.1641 | 0.2909 | 0.3963 | 0.0541 | 0.1957 | 0.0000 | 0.2500 | 0.4198 | 4/4 | 0.1763 | `0.0% / 0.0%` |
| **BC-01 V3** | **Candidato prioritário** | 863 | **0.1585** | 0.2877 | 0.3720 | 0.0728 | 0.2700 | 0.0592 | 0.2457 | 0.6669 | 3/4 | 0.2233 | `0.0% / 14.3%` |
| **BC-01 V5-B** | **Candidato prioritário** | 863 | 0.1678 | 0.2990 | 0.3736 | 0.0876 | 0.4035 | **0.1869** | 0.3260 | 0.6414 | **2/4** | 0.2383 | `0.0% / 31.7%` |
| **BC-01 V5-A** | Candidato alternativo | 863 | 0.1605 | 0.2926 | 0.3778 | 0.0711 | 0.2742 | 0.0607 | **0.2400** | 0.6414 | 3/4 | 0.2260 | `0.0% / 18.9%` |
| **BC-01 V4-C** | Candidato alternativo | 863 | 0.1725 | 0.2989 | **0.3509** | 0.1274 | **0.4737** | 0.1140 | 0.5098 | **0.6702** | **2/4** | 0.3615 | `0.0% / 45.8%` |
| **BC-03 MobileNetV3** | Candidato alternativo | 863 | 0.1608 | 0.2911 | 0.3828 | **0.0630** | 0.2673 | 0.0759 | 0.2609 | 0.6454 | 3/4 | **0.1860** | `0.0% / 10.3%` |
| *`BC-00D Persistence`* | *Ref. diagnóstica (ação humana `t-1`, não visual)* | *862* | *0.0477* | *0.1409* | *0.1078* | *0.0269* | *0.8548* | *1.0000* | *0.0812* | *0.9589* | *0/4* | *0.0409* | *`6.6% / 44.5%`* |

### 2.2 Métricas por Eixo no `Test` (`Freestyle`, `N = 863`)

| Modelo | Eixo | MAE | RMSE | Bias | `R²` | Pearson `r` | Act-MAE | Neu-MAE | Act P / R / F1 | FAR | Dir. Acc | Event F1 | Onset Mean (ms) | Std Ratio | Colapso |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| **BC-01 V3** | `throttle` | **0.2318** | **0.2931** | +0.0398 | **+0.047** | **+0.337** | 0.2334 | 0.2291 | `0.65 / 0.90 / 0.754` | 0.870 | 0.831 | 0.092 | -66.7 | 0.559 | Não |
| **BC-01 V3** | `yaw` | **0.1682** | 0.2993 | +0.0672 | -0.056 | +0.051 | 0.2994 | 0.0311 | `0.67 / 0.22 / 0.326` | 0.111 | 0.463 | 0.093 | -0.0 | 0.127 | **Sim** |
| **BC-01 V3** | `pitch` | 0.1320 | 0.3002 | -0.0586 | -0.029 | +0.152 | 0.4566 | 0.0162 | `— / 0.00 / 0.000` | 0.000 | 0.819 | 0.000 | — | 0.038 | **Sim** |
| **BC-01 V3** | `roll` | 0.1019 | 0.2581 | +0.0054 | -0.006 | -0.059 | 0.4986 | 0.0150 | `0.00 / 0.00 / 0.000` | 0.001 | 0.555 | 0.051 | -50.0 | 0.037 | **Sim** |
| **BC-01 V5-B** | `throttle` | 0.2416 | 0.3280 | +0.0588 | -0.193 | +0.208 | 0.2409 | 0.2429 | `0.68 / 0.85 / 0.754` | 0.721 | 0.841 | **0.196** | -5.6 | 0.653 | Não |
| **BC-01 V5-B** | `yaw` | 0.1817 | 0.3080 | +0.0436 | -0.119 | -0.028 | 0.3018 | 0.0563 | `0.57 / 0.42 / 0.484` | 0.336 | 0.549 | **0.188** | +0.4 | **0.284** | Não |
| **BC-01 V5-B** | `pitch` | 0.1403 | 0.2993 | -0.0505 | -0.023 | +0.095 | 0.4503 | 0.0297 | `0.32 / 0.23 / 0.265` | 0.178 | 0.692 | **0.252** | +2.9 | 0.147 | **Sim** |
| **BC-01 V5-B** | `roll` | 0.1076 | 0.2608 | +0.0163 | -0.027 | -0.052 | 0.5015 | 0.0213 | `0.20 / 0.08 / 0.111` | 0.069 | 0.484 | **0.113** | -12.5 | 0.110 | **Sim** |
| **BC-01 V5-A** | `throttle` | 0.2411 | 0.3097 | +0.0354 | -0.064 | +0.259 | 0.2466 | 0.2314 | `0.65 / 0.90 / 0.750` | 0.886 | 0.816 | 0.110 | +25.0 | 0.600 | Não |
| **BC-01 V5-A** | `yaw` | 0.1693 | 0.3008 | +0.0712 | -0.067 | +0.023 | 0.3062 | 0.0261 | `0.76 / 0.22 / 0.347` | 0.073 | 0.408 | 0.133 | +66.7 | 0.113 | **Sim** |
| **BC-01 V5-A** | `pitch` | 0.1311 | 0.3018 | -0.0628 | -0.040 | +0.091 | 0.4604 | 0.0136 | `— / 0.00 / 0.000` | 0.000 | 0.793 | 0.000 | — | 0.038 | **Sim** |
| **BC-01 V5-A** | `roll` | **0.1004** | **0.2580** | +0.0073 | -0.005 | -0.045 | 0.4979 | 0.0134 | `— / 0.00 / 0.000` | 0.000 | 0.548 | 0.000 | — | 0.037 | **Sim** |
| **BC-01 V4-C** | `throttle` | 0.2500 | 0.3429 | +0.1802 | -0.304 | +0.262 | **0.1810** | 0.3744 | `0.64 / 0.98 / 0.777` | 0.971 | 0.877 | 0.050 | -100.1 | 0.375 | Não |
| **BC-01 V4-C** | `yaw` | 0.1757 | **0.2976** | +0.0605 | -0.045 | **+0.138** | **0.2922** | 0.0540 | `0.58 / 0.58 / 0.583` | 0.434 | 0.585 | 0.152 | -10.7 | 0.282 | Não |
| **BC-01 V4-C** | `pitch` | 0.1533 | **0.2925** | -0.0186 | **+0.023** | **+0.165** | **0.4226** | 0.0572 | `0.32 / 0.71 / 0.437` | 0.549 | 0.863 | 0.194 | +80.0 | 0.151 | **Sim** |
| **BC-01 V4-C** | `roll` | 0.1109 | 0.2624 | +0.0141 | -0.040 | -0.104 | 0.5079 | 0.0240 | `0.15 / 0.07 / 0.097` | 0.086 | 0.355 | 0.060 | -0.0 | 0.114 | **Sim** |
| **BC-03 MobileNetV3** | `throttle` | 0.2363 | 0.3025 | +0.0096 | -0.015 | +0.262 | 0.2654 | **0.1840** | `0.67 / 0.87 / 0.760` | 0.766 | 0.796 | 0.194 | +25.0 | 0.549 | Não |
| **BC-03 MobileNetV3** | `yaw` | 0.1760 | 0.2996 | +0.0564 | -0.059 | +0.002 | 0.3023 | 0.0440 | `0.47 / 0.23 / 0.309` | 0.277 | 0.503 | 0.110 | -50.0 | 0.148 | **Sim** |
| **BC-03 MobileNetV3** | `pitch` | **0.1298** | 0.3044 | -0.0676 | -0.058 | -0.103 | 0.4652 | **0.0100** | `— / 0.00 / 0.000` | 0.000 | 0.727 | 0.000 | — | 0.025 | **Sim** |
| **BC-03 MobileNetV3** | `roll` | 0.1010 | 0.2579 | +0.0067 | -0.005 | -0.046 | 0.4984 | 0.0140 | `— / 0.00 / 0.000` | 0.000 | 0.555 | 0.000 | — | 0.033 | **Sim** |

---

## 3. Resultados na Partição Fora do Domínio `OOD` (`20261213-162128`, Mapa `Warehouse`, `N = 838`)

### 3.1 Visão Macro — Modelos Visuais vs Baselines `BC-00`

| Modelo | Categoria | N | Macro MAE | Macro RMSE | Active-MAE | Neutral-MAE | Active F1 | Event F1 (`±150 ms`) | FAR | Dir. Acc (TA) | Colapso (`<0.25`) | Interm. Throttle MAE | Sat. Throttle `(lo/hi)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC-00A Neutral` | Baseline constante | 838 | 0.1418 | 0.2804 | 0.4255 | 0.0080 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4/4 | 0.0302 | `0.0% / 0.0%` |
| `BC-00B Mean` | Baseline constante | 838 | 0.1514 | **0.2582** | 0.3687 | 0.0757 | 0.2588 | 0.0139 | 0.5000 | 0.7626 | 4/4 | 0.1870 | `0.0% / 0.0%` |
| `BC-00C Median` | Baseline constante | 838 | **0.1417** | 0.2597 | 0.3849 | 0.0538 | 0.1737 | 0.0139 | 0.2500 | 0.4840 | 4/4 | 0.1632 | `0.0% / 0.0%` |
| **BC-01 V3** | **Candidato prioritário** | 838 | 0.1559 | 0.2684 | 0.3769 | 0.0860 | 0.2603 | 0.0622 | 0.3672 | 0.7049 | 3/4 | 0.2310 | `0.0% / 0.4%` |
| **BC-01 V5-B** | **Candidato prioritário** | 838 | 0.1771 | 0.2873 | 0.4134 | 0.0863 | 0.3686 | **0.1910** | 0.4099 | 0.5901 | **2/4** | **0.1436** | `0.0% / 2.6%` |
| **BC-01 V5-A** | Candidato alternativo | 838 | **0.1496** | 0.2687 | 0.3856 | **0.0653** | 0.2224 | 0.1009 | **0.2602** | 0.7040 | 3/4 | 0.1805 | `0.0% / 4.4%` |
| **BC-01 V4-C** | Candidato alternativo | 838 | 0.1790 | 0.2807 | **0.3554** | 0.1423 | **0.4008** | 0.1512 | 0.6283 | 0.6911 | **2/4** | 0.3612 | `0.0% / 23.0%` |
| **BC-03 MobileNetV3** | Candidato alternativo | 838 | 0.1501 | 0.2691 | 0.3782 | 0.0740 | 0.2242 | 0.0925 | 0.2810 | **0.7329** | 3/4 | 0.2142 | `0.0% / 3.9%` |
| *`BC-00D Persistence`* | *Ref. diagnóstica (ação humana `t-1`, não visual)* | *837* | *0.0518* | *0.1422* | *0.1440* | *0.0205* | *0.8408* | *1.0000* | *0.0723* | *0.9670* | *0/4* | *0.0402* | *`0.0% / 31.2%`* |

### 3.2 Métricas por Eixo no `OOD` (`Warehouse`, `N = 838`)

| Modelo | Eixo | MAE | RMSE | Bias | `R²` | Pearson `r` | Act-MAE | Neu-MAE | Act P / R / F1 | FAR | Dir. Acc | Event F1 | Onset Mean (ms) | Std Ratio | Colapso |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| **BC-01 V3** | `throttle` | 0.2328 | **0.2590** | +0.0356 | -0.331 | -0.119 | 0.2064 | 0.2630 | `0.53 / 0.98 / 0.686` | 0.987 | 0.993 | 0.130 | -33.3 | 0.447 | Não |
| **BC-01 V3** | `yaw` | 0.1814 | 0.3000 | +0.0221 | -0.030 | -0.022 | 0.3598 | 0.0464 | `0.36 / 0.35 / 0.355` | 0.476 | 0.432 | 0.119 | -56.2 | 0.136 | **Sim** |
| **BC-01 V3** | `pitch` | 0.0958 | 0.2366 | -0.0393 | -0.030 | -0.001 | 0.4038 | 0.0163 | `— / 0.00 / 0.000` | 0.000 | 0.849 | 0.000 | — | 0.044 | **Sim** |
| **BC-01 V3** | `roll` | 0.1138 | **0.2778** | -0.0146 | **+0.001** | **+0.069** | 0.5377 | 0.0183 | `0.00 / 0.00 / 0.000` | 0.006 | 0.545 | 0.000 | — | 0.041 | **Sim** |
| **BC-01 V5-B** | `throttle` | 0.2271 | 0.2768 | -0.0748 | -0.521 | -0.072 | 0.2940 | **0.1510** | `0.52 / 0.71 / 0.599` | 0.755 | 0.899 | 0.260 | -17.5 | 0.572 | Não |
| **BC-01 V5-B** | `yaw` | 0.2561 | 0.3505 | +0.0914 | **-0.406** | +0.001 | 0.4042 | 0.1440 | `0.44 / 0.73 / 0.550` | 0.709 | 0.443 | 0.173 | +13.3 | **0.558** | Não |
| **BC-01 V5-B** | `pitch` | 0.1057 | 0.2417 | -0.0506 | -0.075 | -0.010 | 0.4135 | 0.0262 | `0.26 / 0.18 / 0.214` | 0.131 | 0.512 | 0.210 | +11.5 | 0.157 | **Sim** |
| **BC-01 V5-B** | `roll` | 0.1194 | 0.2802 | +0.0087 | -0.016 | -0.020 | 0.5419 | 0.0243 | `0.26 / 0.07 / 0.112` | 0.045 | 0.506 | 0.121 | +37.5 | 0.103 | **Sim** |
| **BC-01 V5-A** | `throttle` | **0.2258** | 0.2626 | -0.0229 | -0.369 | -0.080 | 0.2450 | 0.2040 | `0.54 / 0.91 / 0.678` | 0.875 | 0.978 | **0.297** | +36.4 | 0.524 | Não |
| **BC-01 V5-A** | `yaw` | **0.1656** | **0.2959** | -0.0054 | -0.002 | +0.052 | 0.3468 | **0.0284** | `0.40 / 0.14 / 0.211` | 0.166 | 0.562 | 0.106 | -16.6 | 0.117 | **Sim** |
| **BC-01 V5-A** | `pitch` | 0.0935 | 0.2377 | -0.0464 | -0.040 | +0.020 | 0.4089 | 0.0120 | `— / 0.00 / 0.000` | 0.000 | 0.750 | 0.000 | — | 0.046 | **Sim** |
| **BC-01 V5-A** | `roll` | 0.1134 | 0.2784 | -0.0066 | -0.003 | -0.014 | 0.5417 | 0.0170 | `— / 0.00 / 0.000` | 0.000 | 0.526 | 0.000 | — | 0.037 | **Sim** |
| **BC-01 V4-C** | `throttle` | 0.2513 | 0.2946 | +0.1795 | **-0.723** | +0.019 | **0.1340** | 0.3846 | `0.53 / 1.00 / 0.695` | 1.000 | 1.000 | 0.056 | 0.0 | 0.308 | Não |
| **BC-01 V4-C** | `yaw` | 0.2056 | 0.3098 | +0.0548 | -0.098 | +0.013 | 0.3686 | 0.0823 | `0.44 / 0.62 / 0.517` | 0.597 | 0.432 | 0.137 | -11.1 | 0.265 | Não |
| **BC-01 V4-C** | `pitch` | 0.1207 | **0.2355** | +0.0004 | -0.021 | +0.002 | **0.3748** | 0.0551 | `0.18 / 0.49 / 0.267` | 0.569 | 0.878 | **0.230** | +11.5 | 0.147 | **Sim** |
| **BC-01 V4-C** | `roll` | 0.1386 | 0.2830 | +0.0449 | -0.036 | -0.008 | 0.5443 | 0.0472 | `0.10 / 0.17 / 0.125` | 0.346 | 0.455 | **0.182** | -5.6 | 0.093 | **Sim** |
| **BC-03 MobileNetV3** | `throttle` | 0.2263 | 0.2650 | +0.0213 | -0.394 | -0.022 | 0.2220 | 0.2311 | `0.54 / 0.90 / 0.671` | 0.885 | 0.973 | 0.182 | -0.0 | 0.599 | Não |
| **BC-03 MobileNetV3** | `yaw` | 0.1690 | 0.2961 | -0.0303 | -0.003 | **+0.091** | **0.3429** | 0.0374 | `0.32 / 0.15 / 0.201` | 0.239 | 0.524 | **0.188** | +18.7 | 0.124 | **Sim** |
| **BC-03 MobileNetV3** | `pitch` | **0.0923** | 0.2367 | -0.0444 | -0.031 | **+0.092** | 0.4056 | **0.0114** | `— / 0.00 / 0.000` | 0.000 | 0.890 | 0.000 | — | 0.038 | **Sim** |
| **BC-03 MobileNetV3** | `roll` | **0.1129** | 0.2787 | -0.0106 | -0.005 | -0.050 | 0.5423 | 0.0162 | `1.00 / 0.01 / 0.026` | 0.000 | 0.545 | 0.000 | — | 0.026 | **Sim** |

---

## 4. Análise Específica de `Throttle` (Faixa Intermediária `[0.25, 0.75]`, Saturação e Distribuição)

| População (`true p05 / p50 / p95`) | Modelo | `N` Interm. (`%`) | Interm. MAE | Interm. Bias | Pred. na Faixa `[0.25, 0.75]` | Pred. Sat. Alta em Alvos Interm. | Sat. Pred. `(lo / hi)` | Subida / Descida Dir. | `pred p05 / p50 / p95` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Test Freestyle** (`0.00 / 0.78 / 1.00`) | **BC-01 V3** | 366 (42.4%) | 0.2233 | +0.2115 | 53.8% | 12.0% | `0.0% / 14.3%` | `0.507 / 0.474` | `0.47 / 0.78 / 0.97` |
| **Test Freestyle** | **BC-01 V5-B** | 366 (42.4%) | 0.2383 | +0.2196 | 51.4% | 25.4% | `0.0% / 31.7%` | `0.567 / 0.526` | `0.46 / 0.82 / 1.00` |
| **Test Freestyle** | **BC-01 V5-A** | 366 (42.4%) | 0.2260 | +0.2093 | 54.6% | 16.9% | `0.0% / 18.9%` | `0.552 / 0.474` | `0.47 / 0.76 / 0.98` |
| **Test Freestyle** | **BC-01 V4-C** | 366 (42.4%) | 0.3615 | +0.3595 | 19.1% | 39.6% | `0.0% / 45.8%` | `0.522 / 0.544` | `0.68 / 0.94 / 1.00` |
| **Test Freestyle** | **BC-03 MobileNetV3** | 366 (42.4%) | **0.1860** | +0.1652 | **65.6%** | **6.3%** | `0.0% / 10.3%` | `0.582 / 0.544` | `0.47 / 0.73 / 0.98` |
| **OOD Warehouse** (`0.50 / 0.58 / 1.00`) | **BC-01 V3** | 490 (58.5%) | 0.2310 | +0.2272 | 48.6% | 0.6% | `0.0% / 0.4%` | `0.573 / 0.543` | `0.58 / 0.75 / 0.92` |
| **OOD Warehouse** | **BC-01 V5-B** | 490 (58.5%) | **0.1436** | +0.1146 | **78.2%** | 2.2% | `0.0% / 2.6%` | `0.483 / 0.617` | `0.48 / 0.60 / 0.90` |
| **OOD Warehouse** | **BC-01 V5-A** | 490 (58.5%) | 0.1805 | +0.1662 | 69.4% | 7.3% | `0.0% / 4.4%` | `0.573 / 0.564` | `0.53 / 0.68 / 0.93` |
| **OOD Warehouse** | **BC-01 V4-C** | 490 (58.5%) | 0.3612 | +0.3612 | 5.1% | 26.9% | `0.0% / 23.0%` | `0.517 / 0.606` | `0.75 / 0.90 / 0.97` |
| **OOD Warehouse** | **BC-03 MobileNetV3** | 490 (58.5%) | 0.2142 | +0.2067 | 52.2% | 5.7% | `0.0% / 3.9%` | `0.494 / 0.511` | `0.51 / 0.73 / 0.94` |

**Observações críticas sobre `throttle`:**
1. **Nenhum modelo atingiu saturação baixa (`<= 0.05`) em nenhuma população** (`0.0%` em todos os casos), embora o piloto humano tenha reduzido o throttle a `<= 0.05` em `6.6%` do `test` (`p05 = 0.00`). O piso prático previsto ficou entre `0.46` e `0.68` (`p05`), implicando que **nenhum candidato consegue cortar potência autonomamente** — reforçando a obrigatoriedade do corte de emergência e devolução humana na Etapa 06.
2. Em todos os modelos e nas duas populações, há **viés positivo sistemático na faixa intermediária** (`+0.11` a `+0.36`), com destaque extremo para `BC-01 V4-C` (`p50 = 0.94` no `test`, `p50 = 0.90` no `ood`, saturando acima de `0.95` em `39.6%` dos momentos intermediários do `test`).

---

## 5. Comparação Transversal entre Populações (Validação → Complementares → Test → OOD)

| Modelo | Val Hist. `i5_c` (`N=602`) MAE / EvtF1 / FAR | Comp. Global (`N=7.207`) MAE / EvtF1 / FAR | **Test Freestyle (`N=863`)** MAE / EvtF1 / FAR | **OOD Warehouse (`N=838`)** MAE / EvtF1 / FAR | Diagnóstico Overfitting `v2.1` (Best) |
|---|---|---|---|---|---:|
| **BC-01 V3** | `0.1239 / 0.051 / 0.266` | `0.1218 / 0.093 / 0.242` | **`0.1585` / `0.059` / `0.246`** | `0.1559 / 0.062 / 0.367` | `0.8349` |
| **BC-01 V5-B** | `0.1250 / 0.177 / 0.356` | `0.1359 / 0.183 / 0.356` | `0.1678` / **`0.187`** / `0.326` | `0.1771` / **`0.191`** / `0.410` | **`2.0485`** |
| **BC-01 V5-A** | `0.1241 / 0.074 / 0.226` | `0.1218 / 0.080 / 0.221` | `0.1605 / 0.061 / 0.240` | **`0.1496` / `0.101` / `0.260`** | `0.8749` |
| **BC-01 V4-C** | `0.1337 / 0.175 / 0.528` | `0.1435 / 0.150 / 0.514` | `0.1725 / 0.114 / 0.510` | `0.1790 / 0.151 / 0.628` | `0.9379` |
| **BC-03 MobileNetV3** | `0.1212 / 0.081 / 0.213` | *Não avaliada em V5* | `0.1608 / 0.076 / 0.261` | `0.1501 / 0.093 / 0.281` | `0.8511` |
| *`BC-00C Median`* | — | — | *`0.1641 / 0.000 / 0.250`* | *`0.1417 / 0.014 / 0.250`* | — |

---

## 6. Síntese Científica: Achados Positivos, Negativos e Sensibilidade de Domínio

### 6.1 O que se manteve consistente (Achados Positivos Limitados)
1. **Separação clara de perfis operacionais no `test` (`Freestyle`):** a complementaridade prevista antes do acesso aos holdouts confirmou-se qualitativamente no `test`: **`BC-01 V3`** apresentou o menor erro físico global (`MAE 0.1585`, `RMSE 0.2877`, único `R² > 0` em `throttle = +0.047`, `Pearson r = +0.337`) e baixo `FAR` (`0.246`), enquanto **`BC-01 V5-B`** manteve o maior `Event F1` (`0.1869`, único com eventos não nulos nos 4 eixos) e reduziu o colapso de `yaw` (`Std Ratio = 0.284`).
2. **Estabilidade relativa de `BC-03 MobileNetV3` e `BC-01 V5-A`:** `BC-03` obteve o melhor controle na faixa intermediária de throttle no `test` (`MAE 0.1860`, apenas `6.3%` de saturação alta) e melhor `Direction Accuracy` macro no OOD (`0.7329`), enquanto `V5-A` manteve o menor `FAR` nas duas partições protegidas (`0.240` e `0.260`).

### 6.2 Falhas e Regressões Inequívocas (Achados Negativos)
1. **Falha generalizada no domínio `OOD` (`Warehouse`):** **todos os 5 modelos neurais perderam para o baseline constante `BC-00C Median` (`MAE 0.1417`, `RMSE 0.2597`) em `Macro MAE` e `Macro RMSE`**, e todos apresentaram **`R²` fortemente negativo em `throttle` (`-0.331` a `-0.723`)** e correlação linear nula ou negativa em `throttle` (`-0.119` a `+0.019`). Modelos treinados exclusivamente no mapa externo `Freestyle` **não generalizam para o ambiente fechado `Warehouse`**.
2. **Sinal preditivo extremamente fraco em `pitch` e `roll`:** tanto no `test` quanto no `ood`, **todos os 5 modelos** sofreram colapso de amplitude em `pitch` e `roll` (`Std Ratio` entre `0.025` e `0.157`), com `Active-MAE` entre `0.375` e `0.544` e `Pearson r` em `roll` negativo ou próximo de zero (`-0.104` a `+0.069`). As políticas atuais ainda não reproduzem com fidelidade as manobras laterais e de arfagem humanas.
3. **Confirmação do custo do sobreajuste na `BC-01 V5-B`:** exatamente como previsto pelo diagnóstico corrigido `v2.1` (`ratio = 2.0485` na época 11), `V5-B` exibiu a pior degradação de erro e direção no `OOD` (`MAE 0.1771`, `RMSE 0.2873`, `Active-MAE 0.4134`, `Dir. Acc 0.5901`, `yaw R² = -0.406`, `yaw FAR = 0.709`) e `R²` negativo nos 4 eixos também no `test`.
4. **Saturação excessiva e alto `FAR` na `BC-01 V4-C`:** `V4-C` teve o pior `Macro MAE` nas duas partições (`0.1725` no `test`, `0.1790` no `ood`), `FAR` de `0.510` (`test`) e `0.628` (`ood`), e viés de throttle de `+0.18` (`+0.36` na faixa intermediária).
5. **Incapacidade de reduzir `throttle` próximo a zero:** nenhum modelo previu throttle `<= 0.05` em qualquer frame protegido (`0.0%` vs `6.6%` humano no `test`).

---

## 7. Gráficos Comparativos e Artefatos Gerados

Todos os artefatos da `E05-I7` estão armazenados em [`experiments/behavioral_cloning/final_evaluation_e05_i7/`](../../experiments/behavioral_cloning/final_evaluation_e05_i7/):
- **Protocolo e proveniência:** `protocol_frozen.json`, `protocol_frozen.md`, `evaluation_manifest.json` (com SHA-256 de todos os checkpoints, tabelas e predições).
- **Tabelas e métricas:** `summary_by_model.csv`, `metrics_by_axis.csv`, `throttle_analysis.csv`, `metrics_consolidated.json`.
- **Gráficos comparativos (`plots/`, 18 SVGs):**
  - `test_{mae,rmse,active_mae,active_f1,event_f1,std_ratio,far}.svg` e `test_throttle_distributions.svg`
  - `ood_{mae,rmse,active_mae,active_f1,event_f1,std_ratio,far}.svg` e `ood_throttle_distributions.svg`
  - `cross_population_macro_mae.svg` e `cross_population_event_f1.svg`
- **Predições individuais mantidas localmente (`.parquet`, ignoradas pelo Git):** `predictions/{test,ood}_<run_id>_predictions.parquet` (`10` arquivos, com SHA-256 individuais registrados em `evaluation_manifest.json`).

---

## 8. Limitações Científicas

1. **Uma única sessão por partição protegida** (`863` frames no `test`, `838` frames no `ood`) e **semente única (`seed = 42`)** limitam qualquer inferência estatística formal.
2. **Autocorrelação temporal severa (`20 Hz`):** demonstrada pela referência `BC-00D Persistence` (`r = 0.77–0.95`); métricas por frame não devem ser tratadas como amostras i.i.d.
3. **Exposição exploratória prévia:** estatísticas agregadas de `20261214-161027` e `20261213-162128` foram inspecionadas em `E05-I1` (sem uso em treino ou seleção).
4. **Arquitetura `BC-03`:** utiliza Global Average Pooling (`MEDIUM-3`) e não possui benchmark de latência `batch_size=1` (`MEDIUM-4`).
5. **Ausência de malha fechada:** métricas offline não medem estabilidade dinâmica, recuperação de deriva ou segurança operacional no simulador.

---

## 9. Parecer para Encerramento Formal da Etapa 05 e Recomendações para a Etapa 06

- **Parecer sobre `E05-I7` e Etapa 05:** tecnicamente e cientificamente, a avaliação final protegida **`E05-I7` foi executada integralmente**, com integridade verificada, sem modificação dos checkpoints/datasets e preservando os mecanismos padrão de proteção dos holdouts. **O gate `E05-I7` (e o encerramento formal da Etapa 05) permanece pendente de aprovação explícita do pesquisador.**
- **Recomendações operacionais para a Etapa 06 (Shadow Mode → Testes Controlados):**
  1. **Iniciar obrigatoriamente em Shadow Mode** (inferência em tempo real sobre captura X11 ao vivo sem enviar comandos ao `uinput`), medindo latência ponta-a-ponta real, taxa de `20 Hz` sustentada, ausência de `NaN`/saturações travadas e aderência ao contrato físico ([`inference_contract.md`](inference_contract.md)).
  2. **Restringir testes iniciais em malha fechada ao mapa `Freestyle` (in-domain):** os resultados `OOD` contraindicam fortemente testar qualquer peso atual no mapa `Warehouse` antes de coletar demonstrações daquele ambiente.
  3. **Comparar em Shadow Mode e testes seguros os dois perfis prioritários:** **`BC-01 V3`** (mais conservador, menor erro/FAR, menor risco de oscilações espúrias em `yaw`) e **`BC-01 V5-B`** (maior responsividade temporal em eventos, exigindo monitoramento estrito de oscilações em `yaw` e sobre-aceleração). Caso se deseje incluir **`BC-03 MobileNetV3`** pelo melhor desempenho em throttle intermediário no `test`, executar primeiro seu benchmark de inferência `batch_size=1`.
  4. **Segurança obrigatória:** manter watchdog ativo, botão físico de devolução imediata ao controle humano e proteção de corte de throttle, pois **nenhum modelo atual demonstrou capacidade de reduzir `throttle` próximo a zero**.
  5. **Planejamento pós-Etapa 06:** dada a incapacidade generalizada em `pitch`/`roll` e no `Warehouse`, prever que a evolução real de autonomia exigirá coleta direcionada (ou DAgger / Human-in-the-loop na Etapa 07) após o diagnóstico empírico em malha fechada.
