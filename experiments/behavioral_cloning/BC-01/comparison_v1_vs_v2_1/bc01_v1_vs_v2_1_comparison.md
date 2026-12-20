# NeuroPilot — BC-01 V1 vs V2.1: Relatório Comparativo Consolidado e Decisão de Coleta (E05-I4.1)

- **Gerado em (UTC):** `2026-12-16T00:34:44Z`
- **Execuções válidas:** `BC-01 V1 = 3` sementes | `BC-01 V2.1 = 3` sementes
- **Validação histórica:** `i5_c_controlled` (`N = 602` @ 20 Hz; `N = 601` alinhado à persistência). Holdouts `test` e `ood` bloqueados.
- **Nota metodológica sobre confundidores controlados:** além do volume de treino (`7.207 → 13.209` amostras, `+83,3%`), a expansão V2.1 altera o número de atualizações do otimizador por época (`113 → 207` steps/época com `B = 64`) e a normalização RGB calculada exclusivamente no treino V2.1.
- **Nota sobre inferência estatística:** frames consecutivos a 20 Hz são fortemente autocorrelacionados (`AC1 = 0,71–0,92`) e **não** são tratados como observações independentes; diferenças são reportadas como médias ± DP entre sementes e comparações absolutas/percentuais descritivas.

---

## 1. Treinamento, Atualizações do Otimizador e Recursos por Semente

| Versão | Run ID | Seed | Amostras Treino | Batches/Época | Melhor Época | Steps até Best | Épocas | Best Val Loss | Final Train / Val | Tempo (s) | RAM RSS Pico (MiB) | VRAM Pico Aloc. (MiB) | Macro RMSE | Macro Act-MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `V1` | `bc01_v1_full_seed42` | 42 | 7207 | 113 | 1 | 113 | 16 | 0.1036 | 0.0207 / 0.1350 | 45.4 | N/A | 238.8 | 0.2321 | 0.3005 |
| `V1` | `bc01_v1_full_seed123` | 123 | 7207 | 113 | 1 | 113 | 16 | 0.0998 | 0.0190 / 0.1230 | 45.7 | N/A | 238.8 | 0.2320 | 0.2905 |
| `V1` | `bc01_v1_full_seed2026` | 2026 | 7207 | 113 | 1 | 113 | 16 | 0.1033 | 0.0186 / 0.1244 | 45.9 | N/A | 238.8 | 0.2310 | 0.2933 |
| `V2.1` | `bc01_v2_1_full_seed42` | 42 | 13209 | 207 | 1 | 207 | 16 | 0.1073 | 0.0201 / 0.1220 | 79.4 | 1686.9 | 238.8 | 0.2361 | 0.3107 |
| `V2.1` | `bc01_v2_1_full_seed123` | 123 | 13209 | 207 | 1 | 207 | 16 | 0.1104 | 0.0191 / 0.1204 | 81.3 | 1686.8 | 238.8 | 0.2406 | 0.3182 |
| `V2.1` | `bc01_v2_1_full_seed2026` | 2026 | 13209 | 207 | 3 | 621 | 18 | 0.1059 | 0.0152 / 0.1188 | 88.5 | 1686.6 | 238.8 | 0.2391 | 0.3076 |

---

## 2. Comparação Principal na Validação (`N = 602`): Baselines (`BC-00` V1 & V2.1) vs `BC-01 V1` vs `BC-01 V2.1`

| Modelo | Eixo | MAE | RMSE | Bias | R² | Pearson r | Active-MAE | Active-RMSE | Neutral-MAE | Dir.Agree(Act) | NMAE | NRMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC-00A` (V1) | `throttle` | 0.3394 | 0.4062 | -0.3248 | -1.7727 | N/A | 0.4686 | 0.4778 | 0.0031 | 0.0000 | 0.3394 | 0.4062 |
| `BC-00A` (V1) | `yaw` | 0.0719 | 0.1365 | -0.0209 | -0.0240 | N/A | 0.1553 | 0.2128 | 0.0150 | 0.0000 | 0.0359 | 0.0682 |
| `BC-00A` (V1) | `pitch` | 0.1567 | 0.3650 | -0.1130 | -0.1061 | N/A | 0.5672 | 0.6971 | 0.0018 | 0.0000 | 0.0784 | 0.1825 |
| `BC-00A` (V1) | `roll` | 0.0600 | 0.1711 | -0.0280 | -0.0276 | N/A | 0.2953 | 0.4069 | 0.0098 | 0.0000 | 0.0300 | 0.0856 |
| `BC-00A` (V1) | **Macro** | **0.1570** | **0.2697** | — | — | — | **0.3716** | **0.4487** | **0.0074** | **0.0000** | **0.1209** | **0.1856** |
| `BC-00B` (V1) | `throttle` | 0.2527 | 0.2628 | -0.0977 | -0.1605 | N/A | 0.2630 | 0.2756 | 0.2257 | 0.9747 | 0.2527 | 0.2628 |
| `BC-00B` (V1) | `yaw` | 0.0719 | 0.1364 | -0.0203 | -0.0226 | N/A | 0.1552 | 0.2126 | 0.0152 | 0.5369 | 0.0360 | 0.0682 |
| `BC-00B` (V1) | `pitch` | 0.1864 | 0.3506 | -0.0498 | -0.0206 | N/A | 0.5161 | 0.6620 | 0.0619 | 0.9091 | 0.0932 | 0.1753 |
| `BC-00B` (V1) | `roll` | 0.0639 | 0.1729 | -0.0375 | -0.0495 | N/A | 0.3014 | 0.4108 | 0.0131 | 0.1792 | 0.0319 | 0.0865 |
| `BC-00B` (V1) | **Macro** | **0.1437** | **0.2307** | — | — | — | **0.3089** | **0.3903** | **0.0790** | **0.6500** | **0.1034** | **0.1482** |
| `BC-00C` (V1) | `throttle` | 0.2586 | 0.2698 | -0.1152 | -0.2229 | N/A | 0.2780 | 0.2899 | 0.2083 | 0.9747 | 0.2586 | 0.2698 |
| `BC-00C` (V1) | `yaw` | 0.0721 | 0.1363 | -0.0194 | -0.0207 | N/A | 0.1552 | 0.2124 | 0.0154 | 0.5369 | 0.0360 | 0.0681 |
| `BC-00C` (V1) | `pitch` | 0.1567 | 0.3650 | -0.1130 | -0.1061 | N/A | 0.5672 | 0.6971 | 0.0018 | 0.0000 | 0.0784 | 0.1825 |
| `BC-00C` (V1) | `roll` | 0.0628 | 0.1725 | -0.0355 | -0.0443 | N/A | 0.3002 | 0.4099 | 0.0120 | 0.1792 | 0.0314 | 0.0863 |
| `BC-00C` (V1) | **Macro** | **0.1375** | **0.2359** | — | — | — | **0.3251** | **0.4023** | **0.0594** | **0.4227** | **0.1011** | **0.1517** |
| `BC-00B` (V2.1) | `throttle` | 0.2597 | 0.2711 | -0.1183 | -0.2350 | N/A | 0.2806 | 0.2924 | 0.2052 | 0.9747 | 0.2597 | 0.2711 |
| `BC-00B` (V2.1) | `yaw` | 0.0735 | 0.1356 | -0.0141 | -0.0109 | N/A | 0.1548 | 0.2109 | 0.0181 | 0.5369 | 0.0367 | 0.0678 |
| `BC-00B` (V2.1) | `pitch` | 0.1830 | 0.3516 | -0.0561 | -0.0262 | N/A | 0.5207 | 0.6653 | 0.0555 | 0.9091 | 0.0915 | 0.1758 |
| `BC-00B` (V2.1) | `roll` | 0.0635 | 0.1728 | -0.0369 | -0.0477 | N/A | 0.3010 | 0.4105 | 0.0127 | 0.1792 | 0.0317 | 0.0864 |
| `BC-00B` (V2.1) | **Macro** | **0.1449** | **0.2328** | — | — | — | **0.3143** | **0.3948** | **0.0729** | **0.6500** | **0.1049** | **0.1503** |
| `BC-00C` (V2.1) | `throttle` | 0.2762 | 0.2943 | -0.1647 | -0.4558 | N/A | 0.3213 | 0.3319 | 0.1587 | 0.9747 | 0.2762 | 0.2943 |
| `BC-00C` (V2.1) | `yaw` | 0.0724 | 0.1360 | -0.0175 | -0.0169 | N/A | 0.1550 | 0.2119 | 0.0161 | 0.5369 | 0.0362 | 0.0680 |
| `BC-00C` (V2.1) | `pitch` | 0.1567 | 0.3650 | -0.1130 | -0.1061 | N/A | 0.5672 | 0.6971 | 0.0018 | 0.0000 | 0.0784 | 0.1825 |
| `BC-00C` (V2.1) | `roll` | 0.0633 | 0.1727 | -0.0364 | -0.0466 | N/A | 0.3007 | 0.4103 | 0.0125 | 0.1792 | 0.0316 | 0.0864 |
| `BC-00C` (V2.1) | **Macro** | **0.1422** | **0.2420** | — | — | — | **0.3361** | **0.4128** | **0.0473** | **0.4227** | **0.1056** | **0.1578** |
| **`BC-01 V1`** | `throttle` | 0.2175±0.0103 | 0.2530±0.0044 | 0.0105±0.0278 | -0.0763±0.0373 | 0.0134±0.0332 | 0.1744±0.0240 | 0.2107±0.0191 | 0.3298±0.0258 | 0.9747±0.0000 | 0.2175±0.0103 | 0.2530±0.0044 |
| **`BC-01 V1`** | `yaw` | 0.0907±0.0084 | 0.1432±0.0021 | -0.0065±0.0317 | -0.1269±0.0326 | -0.0718±0.0335 | 0.1603±0.0048 | 0.2145±0.0053 | 0.0433±0.0174 | 0.4399±0.0989 | 0.0454±0.0042 | 0.0716±0.0010 |
| **`BC-01 V1`** | `pitch` | 0.1659±0.0042 | 0.3593±0.0016 | -0.1006±0.0062 | -0.0716±0.0094 | 0.1315±0.0060 | 0.5509±0.0055 | 0.6850±0.0033 | 0.0205±0.0062 | 0.7333±0.0833 | 0.0829±0.0021 | 0.1796±0.0008 |
| **`BC-01 V1`** | `roll` | 0.0648±0.0002 | 0.1713±0.0020 | -0.0259±0.0101 | -0.0301±0.0241 | 0.0247±0.0465 | 0.2935±0.0076 | 0.4060±0.0052 | 0.0160±0.0015 | 0.5157±0.2173 | 0.0324±0.0001 | 0.0857±0.0010 |
| **`BC-01 V1`** | **Macro** | **0.1347±0.0021** | **0.2317±0.0006** | — | — | — | **0.2947±0.0052** | **0.3791±0.0043** | **0.1024±0.0081** | **0.6659±0.0774** | **0.0945±0.0021** | **0.1475±0.0008** |
| **`BC-01 V2.1`** | `throttle` | 0.2431±0.0135 | 0.2831±0.0065 | -0.0703±0.0103 | -0.3475±0.0623 | 0.0125±0.1122 | 0.2410±0.0191 | 0.2846±0.0094 | 0.2486±0.0021 | 0.9494±0.0226 | 0.2431±0.0135 | 0.2831±0.0065 |
| **`BC-01 V2.1`** | `yaw` | 0.0830±0.0054 | 0.1368±0.0023 | -0.0070±0.0032 | -0.0287±0.0338 | 0.0626±0.0794 | 0.1514±0.0055 | 0.2071±0.0036 | 0.0364±0.0085 | 0.5396±0.0586 | 0.0415±0.0027 | 0.0684±0.0011 |
| **`BC-01 V2.1`** | `pitch` | 0.1637±0.0036 | 0.3625±0.0038 | -0.1077±0.0093 | -0.0912±0.0227 | 0.0947±0.0733 | 0.5601±0.0086 | 0.6918±0.0071 | 0.0141±0.0025 | 0.6768±0.1490 | 0.0819±0.0018 | 0.1813±0.0019 |
| **`BC-01 V2.1`** | `roll` | 0.0655±0.0060 | 0.1720±0.0033 | -0.0320±0.0151 | -0.0383±0.0402 | 0.0524±0.0393 | 0.2962±0.0108 | 0.4075±0.0067 | 0.0162±0.0050 | 0.5126±0.2652 | 0.0327±0.0030 | 0.0860±0.0017 |
| **`BC-01 V2.1`** | **Macro** | **0.1388±0.0026** | **0.2386±0.0023** | — | — | — | **0.3122±0.0054** | **0.3978±0.0036** | **0.0788±0.0024** | **0.6696±0.0661** | **0.0998±0.0029** | **0.1547±0.0019** |

*(Referência diagnóstica `BC-00D` Persistence em `N = 601` alinhado: Macro MAE=`0.0448`, RMSE=`0.1354`, Active-MAE=`0.1037`.)*

### 2.1 Diferenças Diretas (`V2.1 − V1`, Média das 3 Sementes)

*(Percentual omitido em Bias, R² e Pearson r por cruzarem zero; sinal negativo em MAE/RMSE/Active-MAE indica melhora; sinal positivo em R²/Pearson/Std Ratio indica melhora.)*

| Eixo | Δ MAE | Δ RMSE | Δ Active-MAE | Δ R² | Δ Pearson r | Δ Std Ratio | Δ Active Amp Ratio | Δ Smooth Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `throttle` | +0.0257 (+11.8%) | +0.0301 (+11.9%) | +0.0667 (+38.3%) | -0.2713 | -0.0009 | +0.268 (+101.4%) | -0.154 (-21.4%) | +0.422 (+187.3%) |
| `yaw` | -0.0077 (-8.5%) | -0.0064 (-4.5%) | -0.0089 (-5.5%) | +0.0982 | +0.1343 | -0.005 (-2.1%) | -0.048 (-23.6%) | +0.094 (+23.3%) |
| `pitch` | -0.0021 (-1.3%) | +0.0033 (+0.9%) | +0.0093 (+1.7%) | -0.0196 | -0.0368 | -0.020 (-30.7%) | -0.017 (-38.0%) | -0.006 (-7.5%) |
| `roll` | +0.0006 (+1.0%) | +0.0007 (+0.4%) | +0.0027 (+0.9%) | -0.0082 | +0.0277 | -0.016 (-18.9%) | +0.004 (+7.6%) | -0.015 (-12.0%) |
| **Macro** | **+0.0041 (+3.1%)** | **+0.0069 (+3.0%)** | **+0.0174 (+5.9%)** | — | — | — | — | — |

---

## 3. Diagnósticos Individuais por Semente (Indicadores de Colapso em TODAS as Sementes)

| Versão | Seed | Eixo | RMSE | Active-MAE | R² | Pearson r | Std Ratio | Act. Amp Ratio | Pred Neutro% (Real%) | Pred AC1 (Real) | Smooth Ratio | Rapid Trans. MAE | Colapso (<0.25) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| `V1` | 42 | `throttle` | 0.2578 | 0.1970 | -0.1170 | -0.0246 | 0.313 | 0.663 | 0.0% (27.7%) | 0.978 (0.904) | 0.242 | 0.2436 | `False` |
| `V1` | 42 | `yaw` | 0.1409 | 0.1625 | -0.0909 | -0.0753 | 0.216 | 0.154 | 90.4% (59.5%) | 0.888 (0.841) | 0.348 | 0.1825 | `True` |
| `V1` | 42 | `pitch` | 0.3577 | 0.5456 | -0.0624 | 0.1296 | 0.050 | 0.043 | 94.0% (72.6%) | 0.906 (0.811) | 0.062 | 0.4802 | `True` |
| `V1` | 42 | `roll` | 0.1720 | 0.2968 | -0.0380 | 0.0335 | 0.080 | 0.035 | 100.0% (82.4%) | 0.871 (0.628) | 0.109 | 0.2668 | `True` |
| `V1` | 123 | `throttle` | 0.2521 | 0.1492 | -0.0682 | 0.0365 | 0.242 | 0.784 | 0.0% (27.7%) | 0.967 (0.904) | 0.231 | 0.2614 | `True` |
| `V1` | 123 | `yaw` | 0.1437 | 0.1635 | -0.1354 | -0.0366 | 0.238 | 0.162 | 84.7% (59.5%) | 0.855 (0.841) | 0.463 | 0.1862 | `True` |
| `V1` | 123 | `pitch` | 0.3592 | 0.5503 | -0.0710 | 0.1383 | 0.090 | 0.052 | 89.0% (72.6%) | 0.913 (0.811) | 0.104 | 0.4843 | `True` |
| `V1` | 123 | `roll` | 0.1729 | 0.2988 | -0.0492 | -0.0256 | 0.102 | 0.051 | 99.5% (82.4%) | 0.853 (0.628) | 0.159 | 0.2689 | `True` |
| `V1` | 2026 | `throttle` | 0.2492 | 0.1769 | -0.0436 | 0.0283 | 0.238 | 0.710 | 0.0% (27.7%) | 0.975 (0.904) | 0.203 | 0.2475 | `True` |
| `V1` | 2026 | `yaw` | 0.1449 | 0.1547 | -0.1544 | -0.1034 | 0.244 | 0.295 | 49.0% (59.5%) | 0.892 (0.841) | 0.407 | 0.1758 | `True` |
| `V1` | 2026 | `pitch` | 0.3609 | 0.5567 | -0.0813 | 0.1267 | 0.055 | 0.039 | 99.5% (72.6%) | 0.926 (0.811) | 0.065 | 0.4847 | `True` |
| `V1` | 2026 | `roll` | 0.1691 | 0.2848 | -0.0030 | 0.0661 | 0.078 | 0.055 | 100.0% (82.4%) | 0.891 (0.628) | 0.106 | 0.2617 | `True` |
| `V2.1` | 42 | `throttle` | 0.2770 | 0.2443 | -0.2900 | -0.0321 | 0.425 | 0.547 | 3.2% (27.7%) | 0.978 (0.904) | 0.327 | 0.2440 | `False` |
| `V2.1` | 42 | `yaw` | 0.1381 | 0.1568 | -0.0479 | -0.0266 | 0.181 | 0.109 | 93.7% (59.5%) | 0.860 (0.841) | 0.308 | 0.1795 | `True` |
| `V2.1` | 42 | `pitch` | 0.3589 | 0.5517 | -0.0695 | 0.1730 | 0.040 | 0.031 | 97.7% (72.6%) | 0.905 (0.811) | 0.048 | 0.4807 | `True` |
| `V2.1` | 42 | `roll` | 0.1705 | 0.2901 | -0.0196 | 0.0177 | 0.059 | 0.033 | 100.0% (82.4%) | 0.896 (0.628) | 0.072 | 0.2638 | `True` |
| `V2.1` | 123 | `throttle` | 0.2900 | 0.2584 | -0.4137 | -0.0705 | 0.485 | 0.521 | 10.6% (27.7%) | 0.972 (0.904) | 0.444 | 0.2447 | `False` |
| `V2.1` | 123 | `yaw` | 0.1342 | 0.1458 | 0.0103 | 0.1255 | 0.177 | 0.131 | 91.7% (59.5%) | 0.836 (0.841) | 0.373 | 0.1742 | `True` |
| `V2.1` | 123 | `pitch` | 0.3622 | 0.5600 | -0.0893 | 0.0832 | 0.039 | 0.025 | 99.8% (72.6%) | 0.869 (0.811) | 0.060 | 0.4869 | `True` |
| `V2.1` | 123 | `roll` | 0.1758 | 0.3086 | -0.0844 | 0.0442 | 0.068 | 0.079 | 99.7% (82.4%) | 0.827 (0.628) | 0.105 | 0.2724 | `True` |
| `V2.1` | 2026 | `throttle` | 0.2823 | 0.2205 | -0.3389 | 0.1402 | 0.686 | 0.628 | 8.3% (27.7%) | 0.912 (0.904) | 1.171 | 0.2749 | `False` |
| `V2.1` | 2026 | `yaw` | 0.1381 | 0.1515 | -0.0486 | 0.0887 | 0.325 | 0.227 | 71.1% (59.5%) | 0.770 (0.841) | 0.820 | 0.1760 | `False` |
| `V2.1` | 2026 | `pitch` | 0.3664 | 0.5688 | -0.1147 | 0.0278 | 0.056 | 0.028 | 97.5% (72.6%) | 0.819 (0.811) | 0.105 | 0.5010 | `True` |
| `V2.1` | 2026 | `roll` | 0.1697 | 0.2897 | -0.0109 | 0.0951 | 0.084 | 0.040 | 100.0% (82.4%) | 0.800 (0.628) | 0.153 | 0.2619 | `True` |

---

## 4. Diagnóstico Orientado à Decisão sobre Novas Gravações

### 4.1 Evidências do dataset (`V1 → V2.1`)
- **Cobertura de throttle baixo (`[0.00, 0.05]`):** `2.25% → 3.24%` (`162 → 428` amostras; `2,64×`), com saturação alta (`[0.95, 1.00]`) caindo de `38.44%` para `34.11%` e taxa de transições de faixa subindo de `17.27%` para `19.63%`.
- **Lacuna persistente em throttle intermediário-baixo `(0.05, 0.45)`:** apenas `0.77%` das amostras em V2.1 (`102 / 13.209`).
- **Representação de atitude ativa (`pitch`/`roll`/`yaw`):** embora a contagem absoluta de frames ativos tenha subido (~`+57%`), a proporção ativa diminuiu (`yaw`: `43.9% → 40.2%`; `pitch`: `21.1% → 18.1%`; `roll`: `14.1% → 12.1%`), e frames com os 3 bipolares neutros subiram de `39.9%` para `46.0%`.

### 4.2 Impacto observado no modelo (`V1 → V2.1`)
- **Colapso (`Std Ratio < 0.25`):** `11/12` pares (seed×eixo) colapsados em V1 → `8/12` em V2.1.
- **Eixo com maior Active-MAE médio em V2.1:** `pitch` (`0.5601±0.0086`).
- **Inspeção visual dos maiores erros:** verificar `experiments/behavioral_cloning/BC-01/<run_id>/plots/worst_val_errors_grid.png` para associar erros máximos às cenas visuais (sem gerar rótulos automáticos).

#### Top 5 erros na validação (referência `bc01_v2_1_full_seed123`)

| Rank | Frame | Tempo (s) | Eixo Dominante | Norm Err | Real (T, Y, P, R) | Prev (T, Y, P, R) |
|---:|---:|---:|---|---:|---|---|
| 1 | 519 | 8.65 | `roll` | 0.2981 | (1.00, -0.00, +0.33, +1.00) | (0.50, -0.01, -0.02, -0.03) |
| 2 | 516 | 8.60 | `roll` | 0.2851 | (1.00, -0.00, +0.33, +1.00) | (0.54, -0.02, +0.00, -0.02) |
| 3 | 96 | 1.60 | `roll` | 0.2745 | (1.00, +0.05, +0.31, +0.93) | (0.57, -0.03, +0.00, -0.01) |
| 4 | 942 | 15.70 | `pitch` | 0.2691 | (0.50, +0.00, +1.00, +0.27) | (0.91, +0.07, +0.01, -0.01) |
| 5 | 939 | 15.65 | `pitch` | 0.2649 | (0.50, +0.00, +1.00, +0.26) | (0.91, +0.05, +0.03, -0.02) |

### 4.3 Recomendações para a Próxima Coleta e Validação Complementar
- **Prioridade de coleta:** combinar **(a)** navegação controlada entre obstáculos e curvas/correções com comandos ativos de `pitch`, `roll` e `yaw` (para combater a alta neutralidade de 82–88% e o colapso em `pitch`/`roll`) e **(b)** descidas suaves moduladas em `throttle ∈ (0.05, 0.45)` (hoje < 1% do acervo), mantendo ciclos moderados de decolagem/pouso sem dominar excessivamente a fração de frames neutros.
- **Ressalva científica obrigatória:** métricas agregadas offline na validação (`i5_c_controlled`) **não** comprovam que o modelo aprendeu a decolar, pousar ou pilotar em loop fechado.
- **Proposta de validação complementar sem alterações no Explorer:** gravar 1–2 sessões curtas independentes no mapa Freestyle (45–60 s cada), aprová-las no fluxo oficial existente e, opcionalmente, registrar um arquivo externo auxiliar (fora do Explorer, sem cortes físicos) com intervalos `[t_inicio_s, t_fim_s]` identificados manualmente pelo pesquisador para avaliação estratificada de trechos específicos de interesse.

---

## 5. Benchmark de Inferência (`batch_size = 1`)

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

## 6. Gráficos Comparativos Individuais (SVG)

- `plots/v1_vs_v2_1_mae.svg`
- `plots/v1_vs_v2_1_rmse.svg`
- `plots/v1_vs_v2_1_active_mae.svg`
- `plots/v1_vs_v2_1_std_ratio.svg`
- `plots/v1_vs_v2_1_active_amp_ratio.svg`
- `plots/v1_vs_v2_1_learning_curves.svg`
