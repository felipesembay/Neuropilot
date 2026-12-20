# NeuroPilot — E05-I3: Baselines Estatísticos (`BC-00`) e Framework de Avaliação

**Data:** 2026-12-15  
**Etapa / Incremento:** E05-I3 (`Statistical Baselines and Evaluation Framework`)  
**Snapshot oficial utilizado (sem modificação):** `bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249` (`manifest_digest = 3404fa0eac47d2c81ba047a4304d5a3d54f459aedbb9bc08ebd1f421d5ab8bc6`)  
**Execução registrada:** [`experiments/behavioral_cloning/BC-00/20261215_e05i3_val_20hz_T1/`](../../experiments/behavioral_cloning/BC-00/20261215_e05i3_val_20hz_T1/)  
**Restrições cumpridas:** nenhuma CNN implementada ou treinada; nenhuma dependência instalada; nenhum arquivo do gravador, do Explorer ou de `data/sessions/` modificado; holdouts `test` e `ood` bloqueados até a E05-I7.

---

## 1. Verificação Pontual do Snapshot e Proteção em Tempo de Execução

1. **Integridade do snapshot oficial:** `.venv/bin/python scripts/prepare_bc_dataset.py --verify-only data/bc_snapshots/bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249 --verify-full-mp4-sha256` retornou `verified_ok` (`768,36 MiB`, 100% dos hashes do snapshot e dos `session.mp4` originais conferidos).
2. **Correção mínima aplicada para proteção durante a execução:**
   - Em [`src/neuropilot/bc/manifest.py`](../../src/neuropilot/bc/manifest.py), `verify_source_sessions_against_manifest()` passou a adquirir `guard.session_lock(sdir, read=True)` não bloqueante e rejeitar sessões com marcador pendente (`guard.incomplete(sdir)`), impedindo leitura concorrente durante curadoria/validação no Explorer.
   - Em [`src/neuropilot/bc/snapshot.py`](../../src/neuropilot/bc/snapshot.py), foi adicionado o gerenciador de contexto `verified_snapshot_guard()`, que valida o snapshot na entrada e confirma durante/ao final da execução que nenhum arquivo do snapshot foi alterado e que as sessões-fonte continuam elegíveis, sem re-executar `ffprobe` nem alterar `iter_eligible_frames`.

---

## 2. Framework de Avaliação Reutilizável (`src/neuropilot/bc/evaluation/`)

Implementado para reutilização direta, sem duplicação, por `BC-00` e pelas futuras arquiteturas neurais (`BC-01`–`BC-05`):

- [`metrics.py`](../../src/neuropilot/bc/evaluation/metrics.py): métricas por eixo, agregados macro, decomposição por sessão e por mapa, e guarda de holdout (`enforce_split_access` bloqueia `test` e `ood` por padrão).
- [`baselines.py`](../../src/neuropilot/bc/evaluation/baselines.py): `NeutralBaseline` (`BC-00A`), `MeanBaseline` (`BC-00B`), `MedianBaseline` (`BC-00C`) e `PersistenceBaseline` (`BC-00D`).
- [`plots.py`](../../src/neuropilot/bc/evaluation/plots.py): gerador de gráficos vetoriais SVG em Python puro (stdlib, sem instalar bibliotecas externas).
- [`artifacts.py`](../../src/neuropilot/bc/evaluation/artifacts.py): escrita padronizada e não destrutiva de `metrics.json`, `metrics_by_axis.csv`, `metrics_by_session.csv`, `predictions.parquet` (ignorado pelo `.gitignore`), `experiment_config.json`, `dataset_manifest.json`, `report.md` e `plots/`.

### 2.1 Definições matemáticas exatas

Para $N$ observações em um eixo $a$ com valor real $y_i$, previsão $\hat{y}_i$, centro $c_a$ (`0,5` para `throttle`; `0,0` para `yaw`, `pitch`, `roll`) e amplitude $S_a$ (`1,0` para `throttle ∈ [0, 1]`; `2,0` para `yaw, pitch, roll ∈ [-1, 1]`):

- **MAE:** $\frac{1}{N}\sum_{i=1}^N |\hat{y}_i - y_i|$
- **MSE:** $\frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)^2$
- **RMSE:** $\sqrt{\text{MSE}}$
- **Bias (viés):** $\frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)$ *(previsão menos valor real)*
- **$R^2$:** $1 - \frac{\sum (\hat{y}_i - y_i)^2}{\sum (y_i - \bar{y})^2}$ *(retorna `null` se $N < 2$ ou $\sum (y_i - \bar{y})^2 = 0$)*
- **Pearson $r$:** $\frac{\sum (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum (y_i - \bar{y})^2 \sum (\hat{y}_i - \bar{\hat{y}})^2}}$ *(retorna `null`/`N/A` sempre que $N < 2$ ou um dos vetores for constante — nunca `0,0` artificial)*
- **Subconjunto Ativo:** $\mathcal{A}_a = \{i : |y_i - c_a| > 0{,}05\}$ → **Active-MAE** e **Active-RMSE** calculados apenas sobre $\mathcal{A}_a$ (`null` se $|\mathcal{A}_a| = 0$).
- **Subconjunto Neutro:** $\mathcal{N}_a = \{i : |y_i - c_a| \le 0{,}05\}$ → **Neutral-MAE** sobre $\mathcal{N}_a$ (`null` se $|\mathcal{N}_a| = 0$).
- **Direction Agreement:** $\frac{1}{|S|}\sum_{i \in S} \mathbb{I}[\operatorname{sign}(\hat{y}_i - c_a) = \operatorname{sign}(y_i - c_a)]$, calculado no conjunto total e separadamente em $\mathcal{A}_a$.
- **Métricas normalizadas por amplitude:** $\text{NMAE} = \text{MAE} / S_a$, $\text{NRMSE} = \text{RMSE} / S_a$, $\text{Active-NMAE} = \text{Active-MAE} / S_a$, $\text{Active-NRMSE} = \text{Active-RMSE} / S_a$.
- **Métricas macro:** média aritmética simples entre os 4 eixos (sempre acompanhada da tabela completa por eixo para nunca mascarar falhas individuais).

---

## 3. Resultados Consolidados na Validação (`val` = `i5_c_controlled`, 20 Hz, `T = 1`)

### 3.1 Parâmetros ajustados exclusivamente no `train` (`full_train`, $N_{\text{train}} = 7.207$)

| Baseline | Natureza | `throttle` | `yaw` | `pitch` | `roll` |
|---|---|---:|---:|---:|---:|
| **`BC-00A` Neutral Control** | Referência central fixa *(não é ausência de potência nem garantia de hover)* | `0,500000` | `0,000000` | `0,000000` | `0,000000` |
| **`BC-00B` Mean** | Média no `train` (`demo_002_freestyle` + `i5_d_freeflight`) | `0,727048` | `+0,000634` | `+0,063223` | `-0,009522` |
| **`BC-00C` Median** | Mediana no `train` (`demo_002_freestyle` + `i5_d_freeflight`) | `0,709606` | `+0,001501` | `0,000000` | `-0,007513` |
| **`BC-00D` Persistence** | Diagnóstico causal $u_{t-1} \to u_t$ intrassegmento *(não é política visual executável)* | $u_{t-1}$ | $u_{t-1}$ | $u_{t-1}$ | $u_{t-1}$ |

### 3.2 Tabela consolidada por baseline e por eixo — Subconjunto alinhado à persistência ($N = 601$ de $602$)

*(A primeira observação de `i5_c_controlled` é excluída em todos os baselines abaixo para comparação estritamente justa com `BC-00D`. As métricas de `BC-00A/B/C` sobre o split completo $N = 602$ constam em `metrics.json` e `metrics_by_axis.csv`, diferindo em $\le 0{,}001$.)*

| Baseline | Eixo | MAE | RMSE | Bias (`pred-real`) | $R^2$ | Pearson $r$ | Active-MAE | Active-RMSE | Neutral-MAE | Dir. Agree (Ativo) | NMAE | NRMSE | Ativos / Neutros |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BC-00A`** | `throttle` | `0,3400` | `0,4065` | `-0,3253` | `-1,7809` | `N/A` | `0,4686` | `0,4778` | `0,0031` | `0,000` | `0,3400` | `0,4065` | 435 / 166 |
| `Neutral` | `yaw` | `0,0720` | `0,1366` | `-0,0209` | `-0,0241` | `N/A` | `0,1553` | `0,2128` | `0,0150` | `0,000` | `0,0360` | `0,0683` | 244 / 357 |
| | `pitch` | `0,1570` | `0,3653` | `-0,1132` | `-0,1063` | `N/A` | `0,5672` | `0,6971` | `0,0018` | `0,000` | `0,0785` | `0,1827` | 165 / 436 |
| | `roll` | `0,0601` | `0,1713` | `-0,0281` | `-0,0276` | `N/A` | `0,2953` | `0,4069` | `0,0098` | `0,000` | `0,0301` | `0,0856` | 106 / 495 |
| | **Macro** | **`0,1573`** | **`0,2699`** | — | — | — | **`0,3716`** | **`0,4486`** | **`0,0074`** | **`0,000`** | **`0,1211`** | **`0,1858`** | — |
| **`BC-00B`** | `throttle` | `0,2527` | `0,2628` | `-0,0983` | `-0,1625` | `N/A` | `0,2630` | `0,2756` | `0,2257` | `0,975` | `0,2527` | `0,2628` | 435 / 166 |
| `Mean` | `yaw` | `0,0720` | `0,1365` | `-0,0203` | `-0,0226` | `N/A` | `0,1552` | `0,2126` | `0,0152` | `0,537` | `0,0360` | `0,0683` | 244 / 357 |
| | `pitch` | `0,1866` | `0,3509` | `-0,0500` | `-0,0207` | `N/A` | `0,5161` | `0,6620` | `0,0619` | `0,909` | `0,0933` | `0,1755` | 165 / 436 |
| | `roll` | `0,0640` | `0,1731` | `-0,0376` | `-0,0495` | `N/A` | `0,3014` | `0,4108` | `0,0131` | `0,179` | `0,0320` | `0,0865` | 106 / 495 |
| | **Macro** | **`0,1438`** | **`0,2308`** | — | — | — | **`0,3089`** | **`0,3902`** | **`0,0790`** | **`0,650`** | **`0,1035`** | **`0,1483`** | — |
| **`BC-00C`** | `throttle` | `0,2587` | `0,2698` | `-0,1157` | `-0,2253` | `N/A` | `0,2780` | `0,2899` | `0,2083` | `0,975` | `0,2587` | `0,2698` | 435 / 166 |
| `Median` | `yaw` | `0,0722` | `0,1364` | `-0,0194` | `-0,0207` | `N/A` | `0,1552` | `0,2124` | `0,0155` | `0,537` | `0,0361` | `0,0682` | 244 / 357 |
| | `pitch` | `0,1570` | `0,3653` | `-0,1132` | `-0,1063` | `N/A` | `0,5672` | `0,6971` | `0,0018` | `0,000` | `0,0785` | `0,1827` | 165 / 436 |
| | `roll` | `0,0628` | `0,1727` | `-0,0356` | `-0,0444` | `N/A` | `0,3002` | `0,4099` | `0,0120` | `0,179` | `0,0314` | `0,0863` | 106 / 495 |
| | **Macro** | **`0,1377`** | **`0,2360`** | — | — | — | **`0,3251`** | **`0,4023`** | **`0,0594`** | **`0,423`** | **`0,1012`** | **`0,1518`** | — |
| **`BC-00D`** | `throttle` | `0,0378` | `0,1068` | `+0,0000` | `+0,8079` | `+0,9040` | `0,0336` | `0,0946` | `0,0489` | `0,993` | `0,0378` | `0,1068` | 435 / 166 |
| `Persistence` | `yaw` | `0,0248` | `0,0762` | `-0,0000` | `+0,6817` | `+0,8409` | `0,0391` | `0,0959` | `0,0150` | `0,955` | `0,0124` | `0,0381` | 244 / 357 |
| *(diagnóstico)* | `pitch` | `0,0764` | `0,2128` | `-0,0017` | `+0,6247` | `+0,8114` | `0,2076` | `0,3479` | `0,0268` | `0,891` | `0,0382` | `0,1064` | 165 / 436 |
| | `roll` | `0,0402` | `0,1456` | `-0,0003` | `+0,2569` | `+0,6282` | `0,1347` | `0,2581` | `0,0199` | `0,925` | `0,0201` | `0,0728` | 106 / 495 |
| | **Macro** | **`0,0448`** | **`0,1354`** | — | — | — | **`0,1037`** | **`0,1991`** | **`0,0277`** | **`0,941`** | **`0,0271`** | **`0,0810`** | — |

---

## 4. Ablação das Demonstrações (`full_train` vs. `no_i5_d_freeflight`)

Comparação sobre a **mesma validação (`i5_c_controlled`, $N = 601$ alinhado)** sem alterar o snapshot oficial:

| Regime | `train` amostras | `BC-00B` `throttle` (média / MAE / RMSE / Act-MAE) | `BC-00B` Macro MAE / RMSE / Act-MAE | `BC-00C` `throttle` (mediana / MAE / RMSE / Act-MAE) | `BC-00C` Macro MAE / RMSE / Act-MAE |
|---|---:|---|---|---|---|
| **`full_train`** (`demo_002` + `i5_d`) | 7.207 | `0,7270` / `0,2527` / `0,2628` / `0,2630` | `0,1438` / `0,2308` / `0,3089` | `0,7096` / `0,2587` / `0,2698` / `0,2780` | `0,1377` / `0,2360` / `0,3251` |
| **`no_i5_d_freeflight`** (`demo_002` só) | 6.004 | `0,7182` / `0,2557` / `0,2663` / `0,2706` | `0,1442` / `0,2317` / `0,3110` | `0,6968` / `0,2632` / `0,2756` / `0,2890` | `0,1390` / `0,2375` / `0,3281` |

**Leitura objetiva:** remover `i5_d_freeflight` altera muito pouco os baselines constantes (`throttle` cai `~0,009–0,013`, piorando marginalmente o MAE/RMSE em `val` por `0,003–0,006`, enquanto `yaw`/`pitch`/`roll` mudam `<= 0,001`). Como exigido metodologicamente, **esta ablação mede apenas o impacto sobre médias/medianas marginais, não o efeito causal das colisões de `i5_d_freeflight` nem o comportamento de uma CNN visual**.

---

## 5. Quais Baselines a Primeira CNN (`BC-01`) Deve Superar

1. **Piso obrigatório a superar em `val` (todos os 4 eixos):** **`BC-00A` (Neutral)**, **`BC-00B` (Mean)** e **`BC-00C` (Median)** — em particular, a CNN deve superar simultaneamente o **melhor baseline constante em cada métrica** por eixo:
   - **`throttle`:** `RMSE < 0,2628`, `Active-MAE < 0,2630`, `MAE < 0,2527`, $R^2 > 0$, $r > 0$.
   - **`yaw`:** `RMSE < 0,1364`, `Active-MAE < 0,1552`, `MAE < 0,0720`, $R^2 > 0$, $r > 0$.
   - **`pitch`:** `RMSE < 0,3509`, `Active-MAE < 0,5161` (evitando colapso ao neutro de `BC-00C`, que tem `MAE=0,1570` mas `Active-MAE=0,5672`!), $R^2 > 0$, $r > 0$.
   - **`roll`:** `RMSE < 0,1713`, `Active-MAE < 0,2953`, `MAE < 0,0601`, $R^2 > 0$, $r > 0$.
2. **Papel de `BC-00D` (Persistence):** **não é um piso obrigatório para uma CNN de frame único (`T = 1`)**, pois `BC-00D` tem acesso privilegiado ao comando humano exato de 50 ms atrás ($u_{t-1}$). Ele funciona como **referência diagnóstica de autocorrelação temporal** (mostrando, por exemplo, que `roll` descorrelaciona muito mais rápido em 50 ms [$R^2 = 0,257$] do que `throttle` [$R^2 = 0,808$]).

---

## 6. Gráficos Gerados e Limitações Metodológicas

- **Gráficos SVG gerados (stdlib Python, zero dependências novas)** em [`experiments/behavioral_cloning/BC-00/20261215_e05i3_val_20hz_T1/plots/`](../../experiments/behavioral_cloning/BC-00/20261215_e05i3_val_20hz_T1/plots/): `target_distributions.svg`, `mae_comparison.svg`, `rmse_comparison.svg`, `active_mae_comparison.svg`, `temporal_comparison.svg` e `residual_distributions.svg`.
- **Exposição prévia dos holdouts (limitação documentada):** a etapa `E05-I1` calculou anteriormente estatísticas exploratórias de média e mediana sobre `test` (`20261214-161027`) e `ood` (`20261213-162128`) para fundamentar o protocolo experimental; portanto, não alegamos que os holdouts nunca foram inspecionados. A partir da `E05-I3`, `test` e `ood` permanecem bloqueados pelo código (`HoldoutProtectedError`) até a avaliação final na `E05-I7`.
- **Tamanho da validação:** `val` contém atualmente uma única sessão de voo suave (`i5_c_controlled`, 30,05 s, 602 amostras @ 20 Hz, 1 mapa: Freestyle).
