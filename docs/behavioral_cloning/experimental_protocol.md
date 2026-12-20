# NeuroPilot — E05-I1: Protocolo Experimental Inicial de Behavioral Cloning

**Data:** 2026-12-14  
**Etapa / Incremento:** E05-I1 (preparação experimental para E05-I2)  
**Base de evidências:** [`docs/behavioral_cloning/dataset_assessment.md`](dataset_assessment.md) e [`scripts/analyze_bc_dataset.py`](../../scripts/analyze_bc_dataset.py)  
**Restrição cumprida:** nenhum modelo foi implementado ou treinado e nenhuma dependência foi instalada neste incremento.

---

## 1. Princípios Experimentais e Escopo do Primeiro Protótipo

De acordo com [`SPEC.md`](../../SPEC.md) (§7–8) e [`DATASET.md`](../../DATASET.md) (§6 e §12):

1. O primeiro objetivo experimental é validar um **protótipo supervisionado de Behavioral Cloning** capaz de regredir os 4 comandos contínuos (`throttle ∈ [0, 1]`, `yaw, pitch, roll ∈ [-1, 1]`) exclusivamente a partir de observações visuais presentes ou passadas.
2. **Nenhuma métrica offline comprova autonomia em loop fechado** (`SPEC.md` §8); o objetivo da E05-I2 é estabelecer uma baseline offline reproduzível, auditada e superior a preditores constantes em regimes ativos antes de avançar para a Etapa E06.
3. **Nenhuma sessão de teste diagnóstico da E03 (`i5_a_idle_r2`, `i5_b_axes`, `i5_b_axes_r2`, `i5_b_roll`)** entrará no experimento de BC (3.330 frames de controle com imagem parada), **sem alterar sua aprovação publicada** no acervo.

---

## 2. Divisão Experimental Reproduzível (Treino / Validação / Teste)

### 2.1 Limitação estrutural do acervo atual

O acervo possui apenas **5 sessões independentes de voo real** (4 no mapa **Freestyle** e **1** no mapa **Warehouse**), com forte desbalanceamento de duração (`demo_002_freestyle` concentra **63,1%** dos frames de voo). Portanto:

- **Não é possível estabelecer uma divisão treino/validação/teste independente para o mapa Warehouse** (há apenas 1 sessão real: `20261213-162128`).
- **Uma divisão 80/10/10 automática é inadequada** para o acervo atual: qualquer corte aleatório por frame violaria a independência temporal (`r(lag-1) >= 0,94` e `SSIM >= 0,95` em até 77% dos pares), gerando vazamento massivo; já uma divisão por sessões inteiras impõe proporções discretas ditadas pela duração de cada sessão.
- **Proveniência auditada:** os 9 hashes `SHA-256` originais de `session.mp4` em `capture_evidence.json` são distintos; não há sessões derivadas da mesma gravação entre as sessões ativas.

### 2.2 Divisão primária proposta para o experimento exploratório (Freestyle-first)

Para o primeiro experimento exploratório (E05-I2), propõe-se concentrar o treinamento e a avaliação em domínio no mapa **Freestyle** (4 sessões independentes) e reservar a única sessão real de **Warehouse** como sonda *out-of-distribution* (OOD) estritamente fora do treino:

| Partição | Sessões incluídas | Mapa | Frames (60 Hz) | Frames (20 Hz, grade) | Duração | Papel experimental |
|---|---|---|---:|---:|---:|---|
| **Treino** (`train`) | `demo_002_freestyle` + `i5_d_freeflight` | Freestyle | **21.618** (83,1% FS) | **7.207** | 360,27 s (6,00 min) | Ajuste de pesos e estatísticas de normalização visual |
| **Validação** (`val`) | `i5_c_controlled` | Freestyle | **1.804** (6,9% FS) | **602** | 30,05 s (0,50 min) | *Early stopping*, escolha de taxa de aprendizado e ablações (ex.: `T=1` vs. `T=4`, resolução, frequência) |
| **Teste Holdout** (`test`) | `20261214-161027` *(schema 1.5, gravada em outro dia)* | Freestyle | **2.589** (10,0% FS) | **863** | 43,13 s (0,72 min) | **Avaliação final única e intocada** (contém decolagem, navegação em treliça 3D e pouso) |
| **Sonda OOD** (`ood_warehouse`) | `20261213-162128` *(schema 1.5)* | Warehouse | **2.515** | **838** | 41,90 s (0,70 min) | Medir transferência *zero-shot* para ambiente fechado (não usar para seleção de hiperparâmetros) |
| **Excluídas do pool BC** | `i5_a_idle_r2`, `i5_b_axes`, `i5_b_axes_r2`, `i5_b_roll` | 3 WH / 1 FS | 3.330 | 1.110 | 55,43 s | Testes técnicos de calibração E03 (não-voo); preservadas intactas no disco |

**Justificativa da escolha de `20261214-161027` como Teste Holdout:**
- Foi gravada em **dia distinto** (14/12/2026 vs. 13/12/2026 das demais), reduzindo correlação de sessão/estado mental do piloto.
- Já passou por curadoria física (`schema 1.5`, 0 recodificações).
- Contém os comportamentos centrais do protótipo: partida no solo, decolagem, navegação entre obstáculos densos (treliça 3D) e pouso.

### 2.3 Alternativas metodológicas sem comprometer a independência do teste

Como `val` contém apenas 1 sessão curta (30 s, voo suave) e `i5_d_freeflight` contém trechos de colisão/inversão (~19–21 s e ~56,6–60,1 s), duas práticas complementares são recomendadas **mantendo `20261214-161027` 100% bloqueada como teste final**:

1. **Ablação de qualidade no treino (E05-I2):** comparar `train = demo_002_freestyle + i5_d_freeflight` contra `train = demo_002_freestyle` apenas (ou após o operador curar fisicamente os 2 intervalos de colisão em `i5_d_freeflight` no Dataset Explorer).
2. **Validação cruzada Leave-One-Session-Out (LOSO) interna nas 3 sessões de desenvolvimento** (`demo_002_freestyle`, `i5_d_freeflight`, `i5_c_controlled`) para decisões de hiperparâmetros, antes de re-treinar nas 3 sessões ou usar a divisão primária e avaliar uma única vez no holdout `20261214-161027`.
3. **Expansão dirigida antes da Etapa E06:** ao adicionar as novas sessões recomendadas no `dataset_assessment.md`, congelar um `split_v2` com ≥ 2 sessões em `val` e ≥ 2 sessões em `test` por mapa alvo.

---

## 3. Baselines de Referência (Média e Mediana)

Os baselines constantes calculam a média e a mediana dos 4 alvos **exclusivamente no conjunto de treino** (`demo_002_freestyle` + `i5_d_freeflight`, 21.618 frames) e os preveem de forma fixa nos conjuntos de avaliação:

- **Vetor Média (Treino):** `throttle = +0,7272`, `yaw = +0,0006`, `pitch = +0,0631`, `roll = -0,0093`
- **Vetor Mediana (Treino):** `throttle = +0,7114`, `yaw = +0,0014`, `pitch = 0,0000`, `roll = -0,0075`

### 3.1 Desempenho exato já medido dos baselines (60 Hz)

A métrica **Ativo** avalia somente frames com comando ativo: `|y| > 0,05` para `yaw`, `pitch` e `roll`; `|y - 0,50| > 0,05` para `throttle` (desvio de potência em relação ao stick centralizado).

#### Validação Freestyle (`i5_c_controlled`, 1.804 frames)

| Eixo | Baseline Média — MAE / RMSE | Baseline Média — **Ativo MAE / RMSE** | Baseline Mediana — MAE / RMSE | Baseline Mediana — **Ativo MAE / RMSE** | Frames ativos |
|---|---:|---:|---:|---:|---:|
| `throttle` | `0,2530 / 0,2632` | `0,2636 / 0,2763` | `0,2583 / 0,2695` | `0,2770 / 0,2892` | 1.303 (72,2%) |
| `yaw` | `0,0720 / 0,1366` | `0,1549 / 0,2125` | `0,0721 / 0,1365` | `0,1548 / 0,2123` | 734 (40,7%) |
| `pitch` | `0,1871 / 0,3516` | `0,5163 / 0,6616` | `0,1576 / 0,3660` | `0,5664 / 0,6966` | 498 (27,6%) |
| `roll` | `0,0638 / 0,1723` | `0,2972 / 0,4058` | `0,0628 / 0,1719` | `0,2960 / 0,4051` | 323 (17,9%) |

#### Teste Holdout Freestyle (`20261214-161027`, 2.589 frames)

| Eixo | Baseline Média — MAE / RMSE | Baseline Média — **Ativo MAE / RMSE** | Baseline Mediana — MAE / RMSE | Baseline Mediana — **Ativo MAE / RMSE** | Frames ativos |
|---|---:|---:|---:|---:|---:|
| `throttle` | `0,2688 / 0,3009` | `0,2930 / 0,3358` | `0,2692 / 0,3007` | `0,3026 / 0,3413` | 1.656 (64,0%) |
| `yaw` | `0,1601 / 0,2988` | `0,2988 / 0,4166` | `0,1601 / 0,2990` | `0,2992 / 0,4169` | 1.330 (51,4%) |
| `pitch` | `0,1554 / 0,2953` | `0,4210 / 0,5647` | `0,1258 / 0,3044` | `0,4639 / 0,5910` | 686 (26,5%) |
| `roll` | `0,0982 / 0,2542` | `0,4774 / 0,5901` | `0,0981 / 0,2543` | `0,4776 / 0,5903` | 479 (18,5%) |

#### Sonda OOD Warehouse (`20261213-162128`, 2.515 frames)

| Eixo | Baseline Média — MAE / RMSE | Baseline Média — **Ativo MAE / RMSE** | Baseline Mediana — MAE / RMSE | Baseline Mediana — **Ativo MAE / RMSE** | Frames ativos |
|---|---:|---:|---:|---:|---:|
| `throttle` | `0,2167 / 0,2253` | `0,2094 / 0,2255` | `0,2144 / 0,2247` | `0,2191 / 0,2375` | 1.330 (52,9%) |
| `yaw` | `0,1559 / 0,2948` | `0,3475 / 0,4485` | `0,1561 / 0,2948` | `0,3477 / 0,4485` | 1.085 (43,1%) |
| `pitch` | `0,1248 / 0,2354` | `0,3851 / 0,5149` | `0,0878 / 0,2414` | `0,4332 / 0,5427` | 497 (19,8%) |
| `roll` | `0,1112 / 0,2786` | `0,5398 / 0,6469` | `0,1112 / 0,2786` | `0,5399 / 0,6469` | 465 (18,5%) |

**Evidência metodológica:** no holdout `20261214-161027`, a Mediana constante atinge MAE global de apenas `0,1258` em `pitch` e `0,0981` em `roll`, mas colapsa para **Ativo MAE = `0,4639` (`pitch`) e `0,4776` (`roll`)**. Qualquer CNN que não reduza substancialmente o erro **nos frames ativos** estará apenas imitando o baseline constante.

---

## 4. Proposta do Primeiro Modelo (E05-I2)

### 4.1 Arquitetura: CNN compacta treinada do zero

Alinhada ao [`SPEC.md`](../../SPEC.md) §7 ("Baseline CNN simples; comparar frame stacking, CNN+GRU e CNN+LSTM apenas se houver justificativa e autorização") e adequada ao porte atual (~7.200 amostras a 20 Hz no treino), evitando *overfitting* de backbones pesados:

- **Entrada inicial (`v0`):** frame único RGB (`T = 1`) em **`224 × 126`** (proporção exata `16:9`, tensor `(B, 3, 126, 224)`).
- **Backbone convolucional (5 blocos, ~0,6M–1,2M parâmetros):**
  - Bloco 1: `Conv2d(3 -> 32, k=5, s=2, p=2) + BatchNorm2d + SiLU` → `(32, 63, 112)`
  - Bloco 2: `Conv2d(32 -> 64, k=3, s=2, p=1) + BatchNorm2d + SiLU` → `(64, 32, 56)`
  - Bloco 3: `Conv2d(64 -> 128, k=3, s=2, p=1) + BatchNorm2d + SiLU` → `(128, 16, 28)`
  - Bloco 4: `Conv2d(128 -> 192, k=3, s=2, p=1) + BatchNorm2d + SiLU` → `(192, 8, 14)`
  - Bloco 5: `Conv2d(192 -> 256, k=3, s=2, p=1) + BatchNorm2d + SiLU` → `(256, 4, 7)`
  - **Preservação espacial:** evitar `GlobalAveragePooling` puro que apaga a posição esquerda/direita/cima/baixo dos obstáculos! Usar `Conv2d(256 -> 64, k=1)` + `Flatten` (`64 × 4 × 7 = 1.792` features) — ou *Spatial Softmax* — seguido de `Dropout(0,2) -> Linear(1792 -> 256) + SiLU + Dropout(0,2) -> Linear(256 -> 4)`.
- **Cabeças de saída respeitando o contrato físico (`SPEC.md` §7):**
  - `throttle_hat = sigmoid(z_0)` → garante `∈ (0, 1)` (ou `0.5 * (tanh(z_0) + 1)` — testar se a saturação de `throttle = 1,0` em 40% dos frames sofre menos amortecimento de gradiente com `sigmoid` ou linear + *clip* na inferência).
  - `yaw_hat, pitch_hat, roll_hat = tanh(z_1..3)` → garante `∈ (-1, 1)`.
- **Primeira ablação controlada (após `T=1` funcionar):** *frame stacking* causal de `T = 4` frames (`(B, 12, 126, 224)`, janela de 150–200 ms a 20 Hz, estritamente intrassegmento via `iter_eligible_segments()`), pois um único frame não observa velocidade angular nem deriva inercial — críticas dado o padrão de pulsos curtos em `pitch`/`roll`.

### 4.2 Hiperparâmetros iniciais recomendados

| Parâmetro | Recomendação inicial (`E05-I2`) | Justificativa baseada na auditoria |
|---|---|---|
| **Resolução inicial** | **`224 × 126`** RGB (`16:9` exato) | Preserva anéis amarelos distantes, arcos do Warehouse e feixes da treliça; 726 FPS de decodificação CPU; 768 MiB raw `uint8` a 20 Hz; `160 × 90` fica como ablação rápida |
| **Frequência de amostragem** | **20 Hz** (passo real `50 ms`, grade nominal) como ponto de partida; **ablação em 30 Hz e 15 Hz** | Corta 3× a redundância de 60 Hz (`SSIM ≥ 0,99` em 50% de `demo_002_freestyle`) mantendo autocorrelação alta em `pitch`/`roll` (`0,79` / `0,73` no lag-3 = 50 ms). Não fixar antes dos experimentos |
| **Função de perda** | **Smooth L1 (Huber, `beta = 0,10`)** média dos 4 eixos (comparada com **MSE** em ablação) | Menos sensível a outliers pontuais de colisão que MSE, preservando gradiente suave perto de 0; manter sem pesos arbitrários na v0 para evitar distorção prematura (testar ponderação leve de frames ativos apenas em ablação documentada) |
| **Otimizador / LR** | `AdamW(lr=3e-4, weight_decay=1e-4)` + *CosineAnnealingLR*, 30–50 épocas, *early stopping* por Val RMSE/Ativo-MAE | Adequado a ~7.200 amostras de treino e ~1M parâmetros |
| **Batch size inicial** | **`B = 64`** para `T = 1` (`B = 32` para `T = 4`) com AMP FP16/BF16 | Tensor de entrada ocupa apenas `10,3 MiB` (`B=64`, FP16); uso total de VRAM estimado `< 1,5 GiB` de `6,4 GiB` livres na RTX 4060 |
| **Normalização** | Pixels `/255.0` padronizados por **média e desvio-padrão RGB calculados exclusivamente no `train`**; alvos mantidos na escala contratual `[0, 1]` e `[-1, 1]` | Evita vazamento estatístico de `val`/`test` |
| **Data augmentation** | **Sem flip horizontal na v0** (se usado no futuro, exige inversão simultânea de sinal em `yaw` e `roll`); testar apenas jitter leve de brilho/contraste (`±10%`) e ablação com máscara no canto inferior direito (caixa de chat) | Preserva rigorosamente a correspondência geométrica imagem↔comando |
| **Reprodutibilidade** | Semente fixa (`torch`, `numpy`, `random`), manifesto imutável do snapshot e versão do código registrados em cada run | Exigência de governança do projeto |

---

## 5. Estratégia de Avaliação e Critérios de Sucesso (Offline — E05-I2)

### 5.1 Métricas obrigatórias por eixo (sem usar acurácia de classificação)

Reportar separadamente para `throttle`, `yaw`, `pitch` e `roll` (além da média macro dos 4 eixos), em `val`, `test` e `ood_warehouse`:

1. **MAE global** e **RMSE global**.
2. **MAE condicionado à atividade** e **RMSE condicionado à atividade**:
   - `yaw`, `pitch`, `roll`: subconjunto com `|y| > 0,05` (e reportar também `|y| > 0,15` para manobras fortes).
   - `throttle`: subconjunto fora da faixa de stick centralizado (`|y - 0,50| > 0,05`), mais reporte separado para regime de baixa potência (`y <= 0,05`, decolagem/solo) e alta potência (`y >= 0,90`).
3. **Correlação de Pearson ($r$)** entre predição e alvo por eixo (verifica aderência temporal além da amplitude).
4. **Concordância de sinal em comandos ativos (`|y| > 0,10`)** nos eixos bipolares (diagnóstico de direção esquerda/direita e avanço/frenagem — métrica secundária auxiliar, nunca substituta de MAE/RMSE).
5. **Diagnóstico qualitativo por trajetória:** sobreposição temporal de `y_true` vs. `y_pred` ao longo de `20261214-161027` (especialmente nos trechos de decolagem, travessia da treliça e pouso).
6. **Latência de inferência:** P50/P95/P99 em ms/frame para `batch_size = 1` (simulação do loop fechado da E06) na RTX 4060, incluindo pré-processamento.

### 5.2 Critérios de sucesso para aprovação do gate E05-I2

Para considerar o primeiro modelo de Behavioral Cloning bem-sucedido **offline** (autorizando decidir o próximo passo rumo à E06 ou coleta dirigida):

- **Superação consistente dos baselines constantes:** reduzir **RMSE global** e **Ativo-MAE / Ativo-RMSE** abaixo tanto do Baseline Média quanto do Baseline Mediana nos **4 eixos** em `val` e `test` (meta exploratória inicial: redução ≥ 15% em RMSE global e ≥ 20% em Ativo-MAE em `yaw`/`pitch`/`throttle` no holdout `20261214-161027`).
- **Aderência direcional real:** Pearson $r > 0,30$ em `throttle`, `yaw` e `pitch` (e positivo em `roll`) no holdout, comprovando que a política reage à cena visual e não colapsou para a média/mediana.
- **Tempo real viável para E06:** latência P99 de inferência (`B=1`) **≤ 8 ms** (folga para operar em loop fechado a 20–60 Hz junto com captura X11 e injeção `uinput`).
- **Transparência de falhas:** documentar explicitamente o desempenho na sonda OOD `Warehouse` (`20261213-162128`) e nos 2–3 s iniciais de decolagem, sem extrapolar sucesso offline como prova de voo autônomo.

---

## 6. Consumo Seguro do Dataset no Treinamento (Proposta Arquitetural)

### 6.1 Diagnóstico do mecanismo atual

Atualmente, [`validator.py`](../../src/neuropilot/recorder/validator.py#L1131-L1200) fornece:
- `eligible_frame_snapshot(session_dir)`: abre trava compartilhada (`LOCK_SH`), verifica consistência dos metadados/parecer, adquire `validation_slot`, executa `validate_session()` integral (recalculando `ffprobe -threads 0`, SHA-256 e ressincronização) e verifica `guard.snapshot()` a cada frame iterado.
- `iter_eligible_segments(session_dir)`: devolve listas contíguas de `frame_id` respeitando `edit_manifest.json` e falhas locais.
- `iter_eligible_frames(session_dir)`: abre um novo `eligible_frame_snapshot()` a cada chamada.

**Gargalo medido:** validar integralmente as 5 sessões de voo leva **96,5 s** (~56,5 s só em `demo_002_freestyle`). Chamar `iter_eligible_frames` por época ou por batch é inviável; além disso, ler frames aleatórios direto do MP4 H.264 durante o treino seria lento e vulnerável a edições concorrentes caso a trava não seja mantida.

### 6.2 Proposta: Snapshot Imutável de Treinamento (sem alterar contratos existentes)

Propõe-se construir, na etapa E05-I2, um módulo consumidor dedicado (ex.: `src/neuropilot/bc/snapshot.py`) **em cima dos contratos existentes** (`eligible_frame_snapshot` + `iter_eligible_segments`), sem modificar `validator.py`, `session_guard.py` ou `DATASET.md`:

```mermaid
flowchart LR
    SESS["data/sessions/&lt;session_id&gt;<br/>(MP4 + Parquet + JSON)"] -->|"1. eligible_frame_snapshot()<br/>(LOCK_SH + validate_session integral 1x)"| VER{"Elegível<br/>verificado?"}
    VER -->|"Não"| REFUSE["Recusa fail-closed<br/>(ValidationError)"]
    VER -->|"Sim"| SEG["2. iter_eligible_segments()<br/>+ amostragem real por capture_ns"]
    SEG -->|"3. FFmpeg decode + resize 16:9<br/>sob trava ativa + check guard.snapshot()"| CACHE["4. data/bc_snapshots/&lt;snapshot_id&gt;/<br/>manifest.json + index.parquet + frames_seg_*.tar/npy"]
    CACHE -->|"5. Libera LOCK_SH;<br/>treino lê só o snapshot imutável (SHA-256)"| TRAIN["PyTorch DataLoader<br/>(0 revalidações por época/batch)"]
```

**Garantias atendidas pela proposta:**

1. **Validação integral única no início:** cada sessão incluída passa exatamente **uma vez** por `eligible_frame_snapshot()` + `iter_eligible_segments()`. Sessões inelegíveis, corrompidas ou em edição ativa levantam `ValidationError` (*fail-closed*) e abortam a criação do snapshot.
2. **Prevenção de alterações concorrentes durante a materialização:** toda a leitura do MP4 e do `dataset.parquet` de uma sessão ocorre **dentro** do bloco `with eligible_frame_snapshot(session_dir):`, mantendo `LOCK_SH` ativo (o Dataset Explorer recebe `Busy`/409 caso alguém tente editar ou mover a sessão para a lixeira durante a leitura) e confirmando `guard.snapshot()` ao final da leitura.
3. **Zero revalidação por batch ou época:** após materializar os frames redimensionados (ex.: `224×126` a 20 Hz ≈ **768 MiB** raw `uint8` ou **~80 MiB** em JPEG/WebP por snapshot) e o `index.parquet` com `(sample_idx, session_id, segment_id, frame_id, source_frame_id, capture_ns, throttle, yaw, pitch, roll, split)` em `data/bc_snapshots/<snapshot_id>/` (fora de `data/sessions/`), o treinamento lê apenas o snapshot imutável.
4. **Identidade, proveniência e integridade preservadas:** o arquivo `snapshot_manifest.json` grava `snapshot_id`, data/hora, commit git, parâmetros de resolução/frequência, regras do split, e para cada sessão: `session_id`, `schema_version`, `original_mp4_sha256` (`capture_evidence.json`), `current_mp4_sha256`, `frames_parquet_sha256`, `dataset_parquet_sha256`, `semantic.content_digest`, contagem de segmentos e `SHA-256` dos arquivos do próprio snapshot. Antes de iniciar cada treino, o carregador verifica apenas o `SHA-256` do snapshot (< 0,5 s).
5. **Fronteiras de segmento garantidas:** cada linha do `index.parquet` carrega `segment_id`; janelas temporais (`T = 4, 8, 16`) só podem ser construídas quando os `T` índices consecutivos pertencem ao mesmo `(session_id, segment_id)` e obedecem à cadência esperada.

---

## 7. Pré-requisitos e Decisões Pendentes para Autorizar E05-I2

1. **Instalação controlada na `.venv`:** autorizar a instalação mínima de `torch` (build CUDA compatível com driver `580.196.07`, ex.: `cu124`/`cu126` sem instalar CUDA Toolkit sistêmico), `torchvision`, `numpy` e `Pillow` exclusivamente na `.venv` do NeuroPilot (sem tocar `tf_env` ou ambientes Conda).
2. **Aprovação do escopo do primeiro treino:** confirmar o experimento exploratório **Freestyle-first** (excluindo os 4 testes `i5_a_*`/`i5_b_*` do manifesto de treino sem alterar suas aprovações) e definir se `i5_d_freeflight` será usada integralmente em ablação ou curada previamente pelo operador no Explorer.
3. **Decisão sobre novas gravações:** iniciar E05-I2 imediatamente sobre o acervo Freestyle atual (recomendado para validar pipeline e baselines) em paralelo ou antes das novas sessões focadas em decolagem/pouso e Warehouse.
