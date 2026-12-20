# NeuroPilot — E05-I1: Diagnóstico Científico e Computacional do Dataset para Behavioral Cloning

**Data:** 2026-12-14  
**Etapa / Incremento:** E05-I1 (`Dataset Assessment for Behavioral Cloning`)  
**Escopo:** Análise somente leitura das demonstrações ativas e da infraestrutura computacional. Nenhuma sessão, aprovação, schema, critério de qualidade ou dependência foi alterado; nenhuma rede neural foi treinada.  
**Script reproduzível:** [`scripts/analyze_bc_dataset.py`](../../scripts/analyze_bc_dataset.py)

---

## 1. Sumário Executivo

A auditoria integral (estrutura, integridade criptográfica SHA-256, ressincronização causal e inspeção visual) do acervo ativo em `data/sessions/` produziu cinco achados centrais que condicionam diretamente o início da etapa de Behavioral Cloning (BC):

1. **9 sessões ativas são oficialmente elegíveis** (`technical_status=approved`, `semantic_review=approved`, `eligible_for_training=true`), todas confirmadas integralmente por `validate_session()` e `iter_eligible_segments()`, somando **31.856 frames (8,85 min; 1,57 GiB em disco)**. Não há sessões pendentes de revisão, reprovadas tecnicamente ou inconsistentes entre as sessões ativas (as 8 sessões na lixeira foram ignoradas).
2. **Descoberta crítica de escopo semântico:** **4 das 9 sessões oficialmente elegíveis (`i5_a_idle_r2`, `i5_b_axes`, `i5_b_axes_r2`, `i5_b_roll`) são testes diagnósticos de hardware/eixos da Etapa E03**, e não demonstrações de pilotagem. Elas somam **3.330 frames (55,4 s; 10,5% do total)** contendo imagens 100% estáticas no chão pareadas com comandos extremos de `±1,0` em yaw/pitch/roll ou `throttle=0,50` imóvel. Sem modificar sua aprovação oficial, essas 4 sessões **devem ser excluídas do conjunto de treino de BC**.
3. **Acervo real de voo:** restam **5 sessões de pilotagem humana real**, somando **28.526 frames (475,36 s = 7,92 min)** em **5 segmentos contínuos**:
   - **Freestyle (4 sessões):** `demo_002_freestyle` (300,16 s), `i5_d_freeflight` (60,12 s), `20261214-161027` (43,13 s) e `i5_c_controlled` (30,05 s) — **26.011 frames (7,22 min; 91,2% dos frames de voo)**.
   - **Warehouse (1 sessão):** `20261213-162128` (41,90 s) — **2.515 frames (0,70 min; 8,8% dos frames de voo)**.
4. **Cobertura comportamental assimétrica:** deslocamento frontal, curvas, travessia de obstáculos (anéis, túnel, treliça, arcos) e subida estão bem representados no Freestyle, mas **decolagens são escassas** (apenas **4 episódios reais no Freestyle** ≈ 4–8 s; **0 no Warehouse**), **pousos controlados são raros** (2 episódios ≈ 4 s), **descida com throttle abaixo de 0,45 é quase inexistente** (0,54% dos frames) e há **colisões/inversões não recortadas** em `i5_d_freeflight`.
5. **Impedimento técnico objetivo para E05-I2:** a `.venv` atual (`Python 3.12.3`) contém apenas `pyarrow 18.1.0`, `evdev` e a stack do Dataset Explorer — **`torch`, `torchvision`, `numpy`, `PIL`/`cv2` ainda não estão instalados**. O hardware local (**RTX 4060 8 GiB, Ryzen 7 5700X, 31 GiB RAM, 136 GiB livres em NVMe, FFmpeg 6.1.1 decodificando a 726 FPS em 224×126**) é amplamente suficiente após autorização da instalação das dependências de treino.

---

## 2. Referências e Contratos Verificados

Foram auditados como fonte de verdade:

- Documentação: [`README.md`](../../README.md), [`AGENTS.md`](../../AGENTS.md), [`CLAUDE.md`](../../CLAUDE.md), [`SPEC.md`](../../SPEC.md), [`DATASET.md`](../../DATASET.md) (schemas `1.0`–`1.5`), [`ROADMAP.md`](../../ROADMAP.md), [`docs/auditoria_e4_i4.md`](../auditoria_e4_i4.md), [`docs/explorer_physical_editing_proposal.md`](../explorer_physical_editing_proposal.md), [`docs/explorer_performance_report.md`](../explorer_performance_report.md), [`docs/environment_audit.md`](../environment_audit.md) e [`docs/data_recorder_validation.md`](../data_recorder_validation.md).
- Código: [`config.py`](../../src/neuropilot/recorder/config.py), [`controller.py`](../../src/neuropilot/recorder/controller.py), [`video.py`](../../src/neuropilot/recorder/video.py), [`sync.py`](../../src/neuropilot/recorder/sync.py), [`segments.py`](../../src/neuropilot/recorder/segments.py), [`validator.py`](../../src/neuropilot/recorder/validator.py) (`validate_session`, `eligible_frame_snapshot`, `iter_eligible_segments`, `iter_eligible_frames`), [`session_guard.py`](../../src/neuropilot/recorder/session_guard.py), [`lock.py`](../../src/neuropilot/recorder/lock.py), [`catalog.py`](../../src/neuropilot/explorer/catalog.py) e [`analytics.py`](../../src/neuropilot/explorer/analytics.py).

Nenhum mecanismo de sincronização foi reconstruído; todas as verificações reutilizaram os contratos e validadores oficiais.

---

## 3. Inventário Completo das Demonstrações Ativas

### 3.1 Escopo do diretório `data/sessions/`

- **Sessões ativas descobertas por `catalog.discover()`:** **9 sessões**.
- **Diretórios auxiliares não-sessão em `data/sessions/` (ignorados corretamente pelo catálogo):** `_diagnostics`, `_i5_monitor`, `teste02_validation`.
- **Lixeira (`data/.sessions-explorer/trash/`):** **8 diretórios** presentes e estritamente ignorados conforme contrato.
- **Proveniência e duplicação:** os hashes `SHA-256` do `session.mp4` original em `capture_evidence.json` são **100% distintos entre todas as 9 sessões** (`shared_provenance_detected = {}`). As duas sessões em schema `1.5` (`20261213-162128` e `20261214-161027`) foram editadas *in place* por `stream_copy` na cauda (0 recodificações), preservando o próprio `session_id` original.

### 3.2 Separação por categoria de elegibilidade

| Categoria | Quantidade | Sessões |
|---|---:|---|
| **Sessões elegíveis** (publicadas e integralmente verificadas) | **9** | `20261213-162128`, `20261214-161027`, `demo_002_freestyle`, `i5_a_idle_r2`, `i5_b_axes`, `i5_b_axes_r2`, `i5_b_roll`, `i5_c_controlled`, `i5_d_freeflight` |
| **Tecnicamente aprovadas, aguardando revisão semântica** | **0** | — |
| **Tecnicamente reprovadas** | **0** | — |
| **Interrompidas ou estruturalmente inconsistentes** | **0** | — |

### 3.3 Tabela detalhada das sessões ativas

> **Nota sobre o campo `Mapa`:** em todas as 9 sessões, `metadata.json` registra `"game": null, "map": null, "mode": null`. A coluna **Mapa (visual)** abaixo foi determinada exclusivamente por inspeção visual dos frames extraídos dos vídeos (Seção 5).

| Session ID / Nome | Mapa (metadata / visual) | Tipo de registro | Duração (s) | Frames | FPS efetivo | Resolução | Schema | Téc. | Sem. | Eleg. pub. | Eleg. verif. | Frames elegíveis | Cortes | Segs. cont. | Tamanho (MiB) | Tempo val. (s) |
|---|---|---|---:|---:|---:|---|---|---|---|---|---|---:|---|---:|---:|---:|
| `20261213-162128` | `null` / **Warehouse** | Voo real (curado) | 41,90 | 2.515 | 59,999 | 1920×1080 | 1.5 | `approved` | `approved` | Sim | **Sim** | 2.515 | Sim (cauda, −1.096 fr) | 1 | 188,16 | 9,21 |
| `20261214-161027` | `null` / **Freestyle** | Voo real (curado) | 43,13 | 2.589 | 59,999 | 1920×1080 | 1.5 | `approved` | `approved` | Sim | **Sim** | 2.589 | Sim (cauda, −733 fr) | 1 | 146,33 | 13,52 |
| `demo_002_freestyle` | `null` / **Freestyle** | Voo real | 300,16 | 18.010 | 59,999 | 1920×1080 | 1.4 | `approved` | `approved` | Sim | **Sim** | 18.010 | Não | 1 | 871,67 | 56,51 |
| `i5_c_controlled` | `null` / **Freestyle** | Voo real controlado | 30,05 | 1.804 | 59,999 | 1920×1080 | 1.4 | `approved` | `approved` | Sim | **Sim** | 1.804 | Não | 1 | 65,92 | 4,93 |
| `i5_d_freeflight` | `null` / **Freestyle** (blocos) | Voo real livre c/ quedas | 60,12 | 3.608 | 59,999 | 1920×1080 | 1.4 | `approved` | `approved` | Sim | **Sim** | 3.608 | Não | 1 | 246,26 | 12,38 |
| `i5_a_idle_r2` | `null` / **Warehouse** | Teste E03 (repouso) | 10,05 | 604 | 59,999 | 1920×1080 | 1.4 | `approved` | `approved` | Sim | **Sim** | 604 | Não | 1 | 8,38 | 2,16 |
| `i5_b_axes` | `null` / **Warehouse** | Teste E03 (eixos) | 15,15 | 910 | 59,999 | 1920×1080 | 1.4 | `approved` | `approved` | Sim | **Sim** | 910 | Não | 1 | 29,63 | 3,29 |
| `i5_b_axes_r2` | `null` / **Warehouse** | Teste E03 (eixos) | 20,13 | 1.209 | 59,999 | 1920×1080 | 1.4 | `approved` | `approved` | Sim | **Sim** | 1.209 | Não | 1 | 43,60 | 4,10 |
| `i5_b_roll` | `null` / **Freestyle** | Teste E03 (roll) | 10,10 | 607 | 59,999 | 1920×1080 | 1.4 | `approved` | `approved` | Sim | **Sim** | 607 | Não | 1 | 6,15 | 1,91 |
| **Total elegível oficial (9)** | **5 Freestyle / 4 Warehouse** | **5 voos + 4 testes** | **530,79** | **31.856** | **59,999** | **1920×1080** | 1.4/1.5 | 9/9 | 9/9 | 9/9 | **9/9** | **31.856** | 2 editadas | **9** | **1.606,10** | **107,99** |
| **Subconjunto de voo real (5)** | **4 Freestyle / 1 Warehouse** | **Somente pilotagem** | **475,36** | **28.526** | **59,999** | **1920×1080** | 1.4/1.5 | 5/5 | 5/5 | 5/5 | **5/5** | **28.526** | 2 editadas | **5** | **1.518,34** | **96,53** |

**Integridade de sincronização e calibração:**
- **100% dos frames elegíveis são temporalmente válidos** (`0` frames inválidos, `0` violações causais `delta_ns > 0`, `0` marcadores `BTN_WEST` de reinício).
- `delta_ns` permanece sempre negativo (`-11,83 ms` a `-0,0001 ms`), com idade de controle P95 ≤ `8,20 ms`.
- A calibração em `metadata.json` coincide integralmente com `ControllerCalibration` de [`config.py`](../../src/neuropilot/recorder/config.py) nas 9 sessões.

---

## 4. Diagnóstico dos Comandos (4 Alvos Contínuos)

### 4.1 Confirmação dos intervalos e convenções no código

Verificado em [`src/neuropilot/recorder/config.py`](../../src/neuropilot/recorder/config.py#L131-L179) (controle físico ThrustMaster XB1 Classic Controller, `deadzone = 0.0`):

| Alvo | Eixo Linux | Tipo | `rest_raw` | Inversão | Intervalo | Semântica física confirmada |
|---|---|---|---:|---|---|---|
| `throttle` | `ABS_Y` | Unipolar | `32767` | `True` (`-32768 -> 1,0`) | **`[0, 1]`** | `0,0` = potência mínima; **`~0,5` = stick solto/centralizado com mola (potência intermediária/hover, NÃO ausência de potência)**; `1,0` = potência máxima |
| `yaw` | `ABS_X` | Bipolar | `120` | `False` | **`[-1, 1]`** | `-1,0` = giro à esquerda; `0,0` = neutro; `+1,0` = giro à direita |
| `pitch` | `ABS_RY` | Bipolar | `-1` | `True` (`-32768 -> +1,0`) | **`[-1, 1]`** | `+1,0` = stick à frente / nariz para baixo (avanço); `-1,0` = stick atrás / frenagem |
| `roll` | `ABS_RX` | Bipolar | `-557` | `False` | **`[-1, 1]`** | `-1,0` = inclinação à esquerda; `+1,0` = inclinação à direita |

### 4.2 Estatísticas globais — Subconjunto de Voo Real (5 sessões, 28.526 frames) vs. Elegível Oficial (9 sessões, 31.856 frames)

Como as 4 sessões de teste `i5_a_*`/`i5_b_*` distorcem a distribuição (ex.: `roll` de `i5_b_roll` tem 69,4% de saturação com imagem parada), apresentamos prioritariamente o **subconjunto de voo real (5 sessões, 28.526 frames)** e contrastamos com o total oficial (9 sessões).

#### Momentos, extremos e percentis (Voo Real — 28.526 frames)

| Eixo | Média | Mediana | Desvio-padrão | Mín | Máx | Assimetria ($g_1$) | Curtose exc. | P01 | P05 | P10 | P25 | P50 | P75 | P90 | P95 | P99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `throttle` | `+0,7309` | `+0,7196` | `0,2549` | `0,0000` | `1,0000` | `-0,40` | `-0,59` | `0,000` | `0,493` | `0,499` | `0,500` | `0,720` | `1,000` | `1,000` | `1,000` | `1,000` |
| `yaw` | `-0,0031` | `+0,0008` | `0,2369` | `-1,0000` | `+1,0000` | `-0,06` | `+7,35` | `-0,959` | `-0,320` | `-0,181` | `-0,041` | `+0,001` | `+0,024` | `+0,156` | `+0,373` | `+0,908` |
| `pitch` | `+0,0666` | `0,0000` | `0,2998` | `-1,0000` | `+1,0000` | `+0,81` | `+5,85` | `-1,000` | `0,000` | `0,000` | `0,000` | `0,000` | `+0,004` | `+0,347` | `+0,902` | `+1,000` |
| `roll` | `-0,0078` | `-0,0065` | `0,2099` | `-1,0000` | `+1,0000` | `-0,35` | `+14,36` | `-1,000` | `-0,117` | `-0,029` | `-0,024` | `-0,007` | `+0,002` | `+0,017` | `+0,169` | `+0,927` |

*(Comparação com todas as 9 sessões elegíveis, 31.856 frames: `throttle` média `0,7044` / mediana `0,6062` / DP `0,2602`; `yaw` média `-0,0002` / DP `0,2608`; `pitch` média `+0,0585` / DP `0,3112`; `roll` média `-0,0069` / DP `0,2312`. Os testes `i5_a`/`i5_b` inflam artificialmente o desvio-padrão e a saturação dos eixos bipolares.)*

#### Histogramas (10 faixas, % dos 28.526 frames de voo real)

- **`throttle` `[0, 1]` (faixas de 0,1):**  
  `[0,0–0,1)`: **2,41%** | `[0,1–0,2)`: **0,07%** | `[0,2–0,3)`: **0,11%** | `[0,3–0,4)`: **0,09%** | `[0,4–0,5)`: **12,95%** | `[0,5–0,6)`: **28,89%** | `[0,6–0,7)`: **4,17%** | `[0,7–0,8)`: **5,69%** | `[0,8–0,9)`: **3,51%** | `[0,9–1,0]`: **42,11%**
- **`yaw` `[-1, 1]` (faixas de 0,2):**  
  `[-1,0–-0,8)`: 1,57% | `[-0,8–-0,6)`: 0,94% | `[-0,6–-0,4)`: 1,59% | `[-0,4–-0,2)`: 4,94% | `[-0,2–0,0)`: **39,28%** | `[0,0–0,2)`: **43,60%** | `[0,2–0,4)`: 3,41% | `[0,4–0,6)`: 2,10% | `[0,6–0,8)`: 1,14% | `[0,8–1,0]`: 1,42%
- **`pitch` `[-1, 1]` (faixas de 0,2):**  
  `[-1,0–-0,8)`: 2,23% | `[-0,8–-0,6)`: 0,22% | `[-0,6–-0,4)`: 0,24% | `[-0,4–-0,2)`: 0,23% | `[-0,2–0,0)`: 1,56% | `[0,0–0,2)`: **83,49%** | `[0,2–0,4)`: 2,71% | `[0,4–0,6)`: 1,93% | `[0,6–0,8)`: 1,63% | `[0,8–1,0]`: **5,76%**
- **`roll` `[-1, 1]` (faixas de 0,2):**  
  `[-1,0–-0,8)`: 1,95% | `[-0,8–-0,6)`: 0,50% | `[-0,6–-0,4)`: 0,62% | `[-0,4–-0,2)`: 0,88% | `[-0,2–0,0)`: **65,63%** | `[0,0–0,2)`: **25,81%** | `[0,2–0,4)`: 1,75% | `[0,4–0,6)`: 0,77% | `[0,6–0,8)`: 0,62% | `[0,8–1,0]`: 1,47%

#### Frequência de comandos neutros, ativos e saturação (Voo Real — 28.526 frames)

- **`throttle` (`[0, 1]`):**
  - **Baixa potência / solo (`<= 0,05`):** **2,36%** (`<= 0,10`: 2,41%).
  - **Potência ativa (`> 0,05`):** **97,64%**.
  - **Faixa central (`0,45 <= throttle <= 0,55`):** **38,38%** (`0,48–0,52`: 35,62%). **Atenção física:** no gamepad XB1 com retorno por mola, `0,50` corresponde ao stick solto em voo sustentado/hover, e **não** à ausência de potência.
  - **Faixa intermediária inferior (`0,05 < throttle < 0,45`):** apenas **0,54%** (quase ausência de descida modulada com throttle reduzido).
  - **Acima do centro (`> 0,55`):** **58,71%**, com **forte saturação superior**: `>= 0,95` em **39,96%** (`>= 0,98` em **38,64%**; limites exatos `0,0`/`1,0` em **39,12%**).
  - **Diagnóstico:** distribuição **fortemente bimodal** em `~0,50` (stick centralizado) e `1,00` (potência máxima).

- **Eixos bipolares (`[-1, 1]`):**

| Eixo | Neutro `\|x\| <= 0,02` | Neutro `\|x\| <= 0,05` | Neutro `\|x\| <= 0,10` | Ativo `\|x\| > 0,05` | Positivo `> +0,05` | Negativo `< -0,05` | Saturação `<= -0,95` / `>= +0,95` | Limites exatos `±1,0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yaw` | 44,48% | **55,65%** | 69,04% | **44,35%** | 20,87% | 23,48% | 1,04% / 0,59% | 1,23% |
| `pitch` | 74,22% | **78,05%** | 82,16% | **21,95%** | **18,37%** | **3,59%** | 2,02% / 4,57% | 5,58% |
| `roll` | 58,18% | **84,81%** | 87,63% | **15,19%** | 8,01% | 7,18% | 1,53% / 0,87% | 1,93% |

*(Nota sobre `roll`: a diferença entre `<= 0,02` [58,2%] e `<= 0,05` [84,8%] reflete pequeno desvio mecânico de repouso do stick direito, cuja mediana é `-0,0065` e P25 é `-0,0244`, não intenção contínua de roll à esquerda.)*

#### Predominância de comandos neutros e dinâmica de pilotagem

**Sim, existe forte concentração em comandos neutros nos eixos de atitude (`pitch` 78,05% e `roll` 84,81% dentro de `±0,05`), e 39,04% de todos os frames de voo têm os três eixos bipolares simultaneamente neutros.** Esse padrão tem duas implicações críticas:

1. **Natureza física compatível com pilotagem FPV por pulsos/taxa:** o piloto aplica pulsos curtos de `pitch`/`roll` (autocorrelação cai rapidamente para `0,265` e `0,153` em 10 frames = 167 ms) e solta o stick para o centro enquanto o drone mantém inclinação/velocidade.
2. **Risco de colapso de regressão para o centro ("dead-stick policy"):** um modelo treinado apenas por L1/MSE simples pode obter MAE global aparentemente baixo prevendo `pitch ≈ 0` e `roll ≈ 0` quase sempre, mas falhar completamente nos momentos decisivos de manobra. Por isso, **métricas condicionadas à atividade são obrigatórias** (Seção 5 do protocolo). Nenhuma reamostragem, balanceamento ou remoção de dados é aplicada nesta etapa.

#### Variação temporal e autocorrelação (intrassegmento, sem atravessar cortes)

| Eixo | `mean \|Δx\|` (1 fr) | `p95 \|Δx\|` | `máx \|Δx\|` | `Δx == 0` (%) | Velocidade média (unid./s) | AC lag-1 (17 ms) | AC lag-3 (50 ms) | AC lag-5 (83 ms) | AC lag-10 (167 ms) | AC lag-30 (500 ms) | AC lag-60 (1 s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `throttle` | `0,0134` | `0,0923` | `0,6790` | 61,72% | `0,802` | `0,985` | `0,917` | `0,830` | `0,620` | `0,357` | `0,327` |
| `yaw` | `0,0120` | `0,0642` | `1,3338` | 30,24% | `0,718` | `0,981` | `0,902` | `0,808` | `0,616` | `0,349` | `0,179` |
| `pitch` | `0,0228` | `0,1492` | `1,4831` | 73,39% | `1,365` | `0,958` | `0,791` | `0,602` | `0,265` | `-0,029` | `+0,015` |
| `roll` | `0,0149` | `0,0728` | `1,4211` | 33,13% | `0,892` | `0,943` | `0,726` | `0,496` | `0,153` | `+0,031` | `-0,013` |

#### Combinações simultâneas de comandos (Voo Real, tolerância bipolar `±0,05`)

- **Quantidade de eixos bipolares simultaneamente ativos:** `0` eixos = **39,04%** | `1` eixo = **43,82%** | `2` eixos = **13,75%** | `3` eixos (`yaw+pitch+roll`) = **3,39%**.
- **Combinações bipolares mais frequentes:** neutro (`39,04%`), `yaw` isolado (`37,81%`), `pitch + roll` (`10,60%`), `pitch` isolado (`5,30%`), `yaw + pitch + roll` (`3,39%`), `yaw + pitch` (`2,66%`), `roll` isolado (`0,71%`), `yaw + roll` (`0,49%`).
- **Top 5 combinações conjuntas (`throttle × bipolares`):**
  1. `throttle > 0,55 | yaw`: **34,60%**
  2. `throttle ∈ [0,45; 0,55] | nenhum bipolar`: **23,91%**
  3. `throttle > 0,55 | nenhum bipolar`: **14,39%**
  4. `throttle ∈ [0,45; 0,55] | pitch + roll`: **8,84%**
  5. `throttle ∈ [0,45; 0,55] | pitch`: **3,38%**

---

## 5. Cobertura das Demonstrações e Separação por Mapa

### 5.1 Evidência visual e separação Warehouse vs. Freestyle

Foram geradas grades de amostragem visual para todas as 9 sessões (16–25 frames distribuídos ao longo de cada vídeo, além de grades de 1 FPS dos 6 s iniciais e 6 s finais das sessões de voo) e cruzadas com os sinais de controle.

| Mapa (confirmado visualmente) | Sessões de voo real | Frames de voo real | Duração voo real | Sessões de teste E03 | Frames teste E03 |
|---|---:|---:|---:|---:|---:|
| **Freestyle** (arena aberta: pad, anéis amarelos, túnel, torre, blocos azuis, treliça, árvores) | **4** (`demo_002_freestyle`, `i5_d_freeflight`, `20261214-161027`, `i5_c_controlled`) | **26.011** (91,2%) | **433,46 s (7,22 min)** | 1 (`i5_b_roll`) | 607 |
| **Warehouse** (galpão fechado: colunas, feixes de luz, arcos de corrida) | **1** (`20261213-162128`) | **2.515** (8,8%) | **41,90 s (0,70 min)** | 3 (`i5_a_idle_r2`, `i5_b_axes`, `i5_b_axes_r2`) | 2.723 |

#### Comparação estatística por mapa (Voo Real)

| Mapa (voo real) | Frames | `throttle` méd / DP / `>=0,95` / `<=0,05` | `yaw` méd / DP / neutro | `pitch` méd / DP / `+` / `-` | `roll` méd / DP / neutro |
|---|---:|---|---|---|---|
| **Freestyle (4 sessões)** | 26.011 | `0,733` / `0,258` / 40,8% / 2,59% | `-0,005` / `0,231` / 55,5% | `+0,068` / `0,305` / 18,4% / 3,7% | `-0,008` / `0,202` / 85,1% |
| **Warehouse (1 sessão)** | 2.515 | `0,710` / `0,225` / 31,2% / **0,00%** | `+0,012` / `0,295` / 56,9% | `+0,054` / `0,235` / 17,6% / 2,2% | `-0,009` / `0,279` / 81,5% |

O voo no **Warehouse** apresenta maior desvio-padrão lateral (`yaw` 0,295 e `roll` 0,279 vs. 0,231 e 0,202 no Freestyle) devido a curvas mais fechadas em corredores internos, menor saturação de throttle (31,2% vs. 40,8%) e **0% de frames com throttle ≤ 0,05** (a sessão já inicia em voo e pousa apenas nos instantes finais com stick próximo ao centro).

### 5.2 Matriz de cobertura comportamental (distinção de evidência)

> **Regra respeitada:** eventos `EV_FF` (Force Feedback: 3 em `20261213-162128`, 7 em `20261214-161027`, 9 em `demo_002_freestyle`, 30 em `i5_d_freeflight`) são registrados apenas como marcadores diagnósticos auxiliares, **nunca** como rótulos confiáveis de colisão. Nenhum rótulo automático definitivo foi criado.

| Comportamento | Confirmado visualmente | Inferido pelos comandos | Cobertura Freestyle | Cobertura Warehouse | Diagnóstico |
|---|---|---|---|---|---|
| **1. Drone parado no chão** | **Sim** — início de `20261214-161027`, `demo_002_freestyle`, `i5_c_controlled`, `i5_d_freeflight` (pad/solo com reflexo do farol); 100% de `i5_a_idle_r2` e `i5_b_roll` (testes E03) | `throttle <= 0,05` em 2,36% dos frames de voo (674 fr); 0% em Warehouse | Curta (1–2 s no início de 4 sessões + fim de `20261214-161027`) | Apenas fim de `20261213-162128` (~1–2 s) | **Sub-representado em voos reais** (e contaminado em testes E03) |
| **2. Decolagem** | **Sim** — 4 episódios reais nos 2–3 s iniciais de `20261214-161027`, `demo_002_freestyle`, `i5_c_controlled` e `i5_d_freeflight` | Rampas `<=0,10 -> >=0,40` detectadas, porém várias no meio de `demo_002_freestyle` são retomadas após corte de throttle em voo, não decolagens do solo | **Apenas 4 episódios (~4–8 s total)**; 3 deles no mesmo spawn pad | **0 episódios reais** (apenas 2 disparos verticais até o teto em testes `i5_b_axes*`) | **Criticamente sub-representado** para aprender decolagem robusta |
| **3. Subida** | **Sim** — saída do cânion em `i5_d_freeflight`, escalada da torre em `demo_002_freestyle`, subida inicial em `20261214-161027` | `throttle >= 0,65` em ~48% dos frames; `>= 0,95` em 40,0% | **Bem representado** | Moderado (variações de altitude entre corredores) | **Adequado** no Freestyle |
| **4. Descida** | **Sim** — mergulhos a partir da torre em `demo_002_freestyle`, descida final em `20261214-161027` e `20261213-162128` | `0,05 < throttle <= 0,35` em apenas **0,54%** dos frames (descidas ocorrem principalmente por pitch negativo/mergulho ou stick solto em ~0,50, não por redução ativa de throttle) | Presente em mergulhos rápidos; **escassa em descida suave vertical** | Apenas nos ~2 s finais de `20261213-162128` | **Sub-representado** em descida controlada de baixa velocidade |
| **5. Deslocamento frontal** | **Sim** — presente em todas as 5 sessões de voo | `pitch >= +0,10` (18,4% dos frames) + manutenção de atitude com `pitch ≈ 0` e `throttle > 0,50` | **Bem representado** | **Presente** (41,9 s) | **Bem representado** |
| **6. Mudança de direção** | **Sim** — inversões de corredor, contornos da torre/treliça e arcos | `yaw` ativo em 44,4% (20,9% dir / 23,5% esq), `roll` ativo em 15,2% | **Bem representado** | **Bem representado** (curvas fechadas) | **Adequado**, mas com viés por sessão (`20261214-161027` 38,5% yaw esq vs. `i5_c_controlled` 22,0% dir) |
| **7. Curvas** | **Sim** — curvas abertas em `demo_002_freestyle` e `i5_c_controlled`; curvas fechadas em `20261213-162128` e `i5_d_freeflight` | Curvas coordenadas (`\|yaw\|>0,10` e `\|roll\|>0,10`) em apenas ~3,9% dos frames; predominam guinadas em `yaw` (37,8%) ou `pitch+roll` (10,6%) | **Bem representado** | **Presente** | **Adequado**, com pouca coordenação simultânea `yaw+roll` |
| **8. Aproximação de obstáculos** | **Sim** — aproximação de anéis, túnel, blocos, treliça, árvores (Freestyle) e arcos/colunas (Warehouse) | Ajustes finos de `yaw`/`pitch`/`roll` antes de travessias | **Bem representado** | **Presente** | **Adequado** no Freestyle; limitado no Warehouse |
| **9. Travessia de obstáculos** | **Sim** — passagem por anéis amarelos (`i5_c_controlled`, `demo_002_freestyle`, `i5_d_freeflight`), túnel cilíndrico (`demo_002_freestyle`), interior da treliça 3D (`20261214-161027`) e arcos metálicos (`20261213-162128`) | N/A (identificável apenas visualmente; não inferível só por comandos) | **Bem representado** (vários tipos de obstáculo) | **Presente** (múltiplos arcos em 41,9 s) | **Bom** para protótipo exploratório no Freestyle |
| **10. Pouso** | **Sim** — 2 episódios confirmados nos ~2 s finais de `20261213-162128` (Warehouse) e `20261214-161027` (Freestyle) | Apenas 2 cortes de throttle sustentados no meio de `demo_002_freestyle` (não são pousos) | **1 episódio (~2 s)** | **1 episódio (~2 s)** | **Criticamente sub-representado** |
| **11. Colisões** | **Sim** — confirmadas visualmente em `i5_d_freeflight` (~19–21 s inversão; ~56–60 s impacto em parede), em `20261214-161027` (rosto/inversão no topo da treliça) e toque no objeto estrelado ao fim de `demo_002_freestyle` (~294–300 s) | `EV_FF` presentes (diagnóstico apenas, não rótulo) + picos abruptos `\|Δu\| >= 0,35` (919 ocorrências) | Presentes como eventos esparsos (**e não recortados em `i5_d_freeflight`**) | Não confirmada em `20261213-162128` (ocorreu nos testes `i5_b_axes*`) | **Risco de contaminação** no treino se `i5_d_freeflight` não for curada/avaliada |
| **12. Recuperação** | **Parcial** — visualmente observada após inversão em `i5_d_freeflight` (~20–22 s, com botão A pressionado) e após toque na treliça em `20261214-161027` | Picos abruptos nos comandos | **Rara** (1–2 episódios) | **Não identificada** | **Sub-representada** (e recuperação por botão de reset/flip não é ação dos 4 eixos contínuos) |

**Observação visual adicional (artefato de tela):** todas as 9 sessões contêm a **caixa semitransparente de chat do jogo no canto inferior direito** (em `demo_002_freestyle` com texto visível de chat de outros jogadores). Embora pequena (~5% da área), ela é um ruído visual correlacionado com a identidade da sessão que pode induzir memorização de sessão em datasets pequenos.

---

## 6. Redundância Temporal e Quantidade Efetiva de Dados

### 6.1 Frames repetidos, similaridade visual e correlação de comandos

| Sessão | Mapa | Frames | Duplicados exatos (`raw_checksum`) | SSIM consec. 160×90 (média / med / P05) | Pares SSIM ≥ 0,99 | Pares SSIM ≥ 0,95 | Pearson pixel 32×18 (média / med) | MAE pixel 0–255 (média) | Lag-1 `r` (`thr`/`yaw`/`pit`/`rol`) |
|---|---|---:|---:|---|---:|---:|---|---:|---|
| `20261213-162128` | Warehouse | 2.515 | 3 (0,12%) | `0,901 / 0,939 / 0,672` | 7,1% | 42,4% | `0,980 / 0,992` | `4,70` | `0,983 / 0,985 / 0,962 / 0,959` |
| `20261214-161027` | Freestyle | 2.589 | 0 (0,00%) | `0,848 / 0,886 / 0,537` | 11,9% | 31,4% | `0,990 / 0,999` | `1,88` | `0,990 / 0,987 / 0,963 / 0,956` |
| `demo_002_freestyle` | Freestyle | 18.010 | 36 (0,20%) | `0,953 / 0,990 / 0,762` | **50,3%** | **76,5%** | `0,994 / 0,999` | `1,29` | `0,984 / 0,971 / 0,954 / 0,934` |
| `i5_c_controlled` | Freestyle | 1.804 | 0 (0,00%) | `0,955 / 0,988 / 0,784` | 40,5% | 77,0% | `0,995 / 0,999` | `1,15` | `0,981 / 0,969 / 0,965 / 0,930` |
| `i5_d_freeflight` | Freestyle | 3.608 | 0 (0,00%) | `0,786 / 0,810 / 0,515` | 2,8% | 14,6% | `0,985 / 0,994` | `4,09` | `0,989 / 0,990 / 0,965 / 0,944` |
| `i5_a_idle_r2` *(E03)* | Warehouse | 604 | 0 | `1,000 / 1,000 / 1,000` | **100,0%** | 100,0% | `1,000 / 1,000` | `0,00` | estático |
| `i5_b_axes` *(E03)* | Warehouse | 910 | 0 | `0,989 / 1,000 / 0,925` | **82,3%** | 89,6% | `0,999 / 1,000` | `0,34` | `0,993–0,996` |
| `i5_b_axes_r2` *(E03)* | Warehouse | 1.209 | 1 | `0,971 / 1,000 / 0,840` | **74,9%** | 79,3% | `0,999 / 1,000` | `0,48` | `0,991–0,998` |
| `i5_b_roll` *(E03)* | Freestyle | 607 | 0 | `1,000 / 1,000 / 1,000` | **100,0%** | 100,0% | `1,000 / 1,000` | `0,00` | `0,996–0,999` |

**Conclusões sobre redundância temporal:**
- **Frames idênticos na captura são desprezíveis:** apenas **39/28.526 (0,14%)** nos voos reais (40/31.856 no total).
- **Redundância visual a 60 Hz é altíssima:** na maior sessão (`demo_002_freestyle`, 63% dos frames de voo), **50,3% dos pares consecutivos têm SSIM ≥ 0,99** e **76,5% têm SSIM ≥ 0,95** (MAE médio de apenas `1,29` em 255 níveis). Em contrapartida, voos ágeis próximos a estruturas ricas em bordas (`i5_d_freeflight` e `20261214-161027`) apresentam movimento visual intenso (SSIM mediano `0,810` e `0,886`).
- **Redundância de comandos a 60 Hz também é muito alta:** correlação lag-1 entre `0,943` e `0,985`, com `30%–73%` de pares consecutivos sem mudança alguma (`Δx == 0`). Porém, `pitch` e `roll` descorrelacionam rapidamente até `167 ms` (lag-10: `0,265` e `0,153`), indicando que frequências abaixo de **10–15 Hz** perderiam pulsos curtos de atitude.
- **Mudança de comportamento entre sessões (domain/style shift):** há variações claras entre sessões — `i5_c_controlled` voa suave com `throttle` médio `0,825` e `yaw` DP `0,135`; `i5_d_freeflight` voa agressivo com `yaw` DP `0,370` e `roll` DP `0,320`; `20261214-161027` gira predominantemente à esquerda (`yaw < -0,05` em 38,5% vs. 12,8% à direita). Isso reforça a proibição de divisão aleatória de frames e a necessidade de avaliação por sessão completa.

### 6.2 Distribuição dos intervalos reais de captura e segmentos contínuos

- Em todas as 9 sessões, a cadência é excepcionalmente estável: **mediana exata `16,667 ms`**, **P95 ≤ `16,703 ms`**, **P99 ≤ `17,070 ms`**, **0 intervalos zero/negativos**, **0 lacunas > 100 ms**.
- Apenas `20261213-162128` tem máximo `38,38 ms` (3 intervalos > 25 ms, dentro do critério oficial); todas as demais sessões de voo têm máximo ≤ `20,27 ms`.
- **Segmentos contínuos após curadoria:** exatamente **1 segmento contínuo por sessão** (os cortes das 2 sessões `1.5` foram exclusivamente na cauda). Mesmo assim, qualquer consumidor futuro deve iterar por `iter_eligible_segments()` para nunca atravessar cortes futuros.

### 6.3 Estimativa de amostras disponíveis por frequência (timestamps reais `capture_ns`)

Como a taxa real é `59,999 Hz` (intervalo típico `16,667 ± 0,03 ms`), uma regra ingênua `dt >= 1/f` descarta frames quando `dt = 16,65 ms < 16,667 ms`. Abaixo reportamos **ambas** as contagens intrassegmento: seleção alinhada à grade nominal com tolerância de meio frame (`dt >= 1/f - 8,33 ms`, recomendada) e limite inferior estrito (`dt >= 1/f`). Nenhuma frequência definitiva é fixada antes dos experimentos.

| Frequência | Período alvo | Voo Real (5 sessões) — Grade nominal | Voo Real — Estrito `dt >= 1/f` | Freestyle Real (4 sessões) — Grade nominal | Warehouse Real (1 sessão) — Grade nominal | Todas elegíveis (9 sessões) — Grade nominal |
|---|---:|---:|---:|---:|---:|---:|
| **60 Hz** | 16,67 ms | **28.526** | 19.265 | 26.011 | 2.515 | 31.856 |
| **30 Hz** | 33,33 ms | **14.262** | 11.138 | 13.006 | 1.256 | 15.927 |
| **20 Hz** | 50,00 ms | **9.510** | 8.209 | 8.672 | 838 | 10.620 |
| **15 Hz** | 66,67 ms | **7.133** | 6.609 | 6.504 | 629 | 7.967 |
| **10 Hz** | 100,00 ms | **4.756** | 4.533 | 4.337 | 419 | 5.313 |

---

## 7. Diagnóstico Computacional

### 7.1 Ambiente e hardware verificados (sem instalar nem modificar nada)

| Componente | Estado verificado | Observação |
|---|---|---|
| **Python `.venv`** | `3.12.3` (`.venv/bin/python` na raiz do repositório) | Isolado (`include-system-site-packages=false`); ambientes Conda não foram tocados |
| **PyTorch (`torch`)** | **NÃO INSTALADO** na `.venv` | **Pré-requisito para E05-I2** (aguarda autorização explícita para instalar) |
| **torchvision** | **NÃO INSTALADO** na `.venv` | Necessário (ou equivalente mínimo + `numpy`/`Pillow`) na E05-I2 |
| **CUDA acessível via PyTorch** | Indisponível (PyTorch ausente) | Driver NVIDIA `580.196.07` suporta CUDA até 13.0; `nvcc 12.0` presente no sistema (não instalar CUDA Toolkit sistêmico) |
| **Outras libs na `.venv`** | `pyarrow 18.1.0`, `evdev 2.0.0`, `fastapi`, `uvicorn`, `pydantic` | `numpy`, `scipy`, `pandas`, `cv2`, `PIL`, `av`, `decord`, `sklearn` ausentes |
| **GPU / VRAM** | **NVIDIA GeForce RTX 4060** — `8.188 MiB` total (`6.408 MiB` livres na auditoria) | Excelente para CNNs compactas e inferência sub-5 ms |
| **CPU** | **AMD Ryzen 7 5700X** (8 núcleos / 16 threads) | Suficiente para decodificação e DataLoader paralelos |
| **RAM / Swap** | `31 GiB` total (`13 GiB` disponíveis; swap `7,9/8,0 GiB` usado) | Monitorar uso de memória do desktop/navegador antes de treinos com cache em RAM |
| **Disco** | `/dev/nvme1n1p2` — `915 GiB` total, **`136 GiB` livres** (85% uso) | Espaço confortável para caches derivados pequenos; manter margem acima dos 10 GiB do gravador |
| **FFmpeg** | `6.1.1-3ubuntu5` (hwaccels: `cuda`, `vdpau`, `vaapi`, `vulkan`, `opencl`) | Decodificação CPU e CUDA funcionais |

### 7.2 Capacidade real de decodificação dos vídeos

Medida diretamente sobre `data/sessions/20261213-162128/session.mp4` (2.515 frames, 1920×1080 H.264 NVENC):

| Pipeline FFmpeg | Tempo (s) | Taxa efetiva (FPS) | Tempo estimado para decodificar os 28.526 frames de voo |
|---|---:|---:|---:|
| CPU decode 1080p (`-threads 0`, null) | 2,92 s | **861,5 FPS** | ~33 s |
| CUDA decode 1080p (`-hwaccel cuda`, null) | 3,11 s | **809,3 FPS** | ~35 s |
| CPU decode + resize RGB24 **`160 × 90`** | 3,39 s | **740,9 FPS** | ~39 s |
| CPU decode + resize RGB24 **`224 × 126`** | 3,46 s | **726,4 FPS** | ~39 s |
| CPU decode + resize RGB24 **`320 × 180`** | 3,48 s | **722,1 FPS** | ~40 s |
| CPU decode + resize RGB24 **`640 × 360`** | 3,98 s | **632,1 FPS** | ~45 s |

**Conclusão:** gerar um snapshot/cache pré-redimensionado a partir dos vídeos originais levaria **menos de 45 segundos** para todo o acervo atual, eliminando o gargalo de busca aleatória em H.264 durante o embaralhamento de batches no treinamento.

### 7.3 Estimativa de custo de armazenamento (proporção exata 16:9, sem materializar dados)

| Resolução (16:9) | Bytes/frame RGB `uint8` | Voo Real 60 Hz (28.526 fr) — Raw `uint8` | Voo Real 20 Hz (9.510 fr) — Raw `uint8` | Voo Real 20 Hz — JPEG Q90 (est. 8–15%) | Voo Real 20 Hz — WebP Q85 (est. 5–10%) | Voo Real 20 Hz — PNG (est. 40–65%) | Elegíveis 60 Hz (31.856 fr) — Raw `uint8` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **160 × 90** | 43.200 B | 1,15 GiB | **391,8 MiB** | 31–59 MiB | 20–39 MiB | 157–255 MiB | 1,28 GiB |
| **224 × 126** | 84.672 B | 2,25 GiB | **767,9 MiB** | 61–115 MiB | 38–77 MiB | 307–499 MiB | 2,51 GiB |
| **320 × 180** | 172.800 B | 4,59 GiB | **1,53 GiB** | 125–235 MiB | 78–157 MiB | 627–1.019 MiB | 5,13 GiB |
| **640 × 360** | 691.200 B | 18,36 GiB | **6,12 GiB** | 502–940 MiB | 313–627 MiB | 2,45–3,98 GiB | 20,51 GiB |

### 7.4 Estimativa de memória de batches (tensor de entrada; ativações/gradientes somam ~4–8× em CNNs compactas)

| Resolução | Batch (`B`) | `T = 1` (FP32 / FP16) | `T = 4` (FP32 / FP16) | `T = 8` (FP32 / FP16) | `T = 16` (FP32 / FP16) |
|---|---:|---:|---:|---:|---:|
| **160 × 90** | 32 | 5,3 / 2,6 MiB | 21,1 / 10,5 MiB | 42,2 / 21,1 MiB | 84,4 / 42,2 MiB |
| **160 × 90** | 64 | 10,5 / 5,3 MiB | 42,2 / 21,1 MiB | 84,4 / 42,2 MiB | 168,8 / 84,4 MiB |
| **224 × 126** | 32 | 10,3 / 5,2 MiB | 41,3 / 20,7 MiB | 82,7 / 41,3 MiB | 165,4 / 82,7 MiB |
| **224 × 126** | 64 | 20,7 / 10,3 MiB | 82,7 / 41,3 MiB | 165,4 / 82,7 MiB | 330,8 / 165,4 MiB |
| **320 × 180** | 32 | 21,1 / 10,5 MiB | 84,4 / 42,2 MiB | 168,8 / 84,4 MiB | 337,5 / 168,8 MiB |
| **320 × 180** | 64 | 42,2 / 21,1 MiB | 168,8 / 84,4 MiB | 337,5 / 168,8 MiB | 675,0 / 337,5 MiB |
| **640 × 360** | 32 | 84,4 / 42,2 MiB | 337,5 / 168,8 MiB | 675,0 / 337,5 MiB | 1.350 / 675 MiB |
| **640 × 360** | 64 | 168,8 / 84,4 MiB | 675,0 / 337,5 MiB | 1.350 / 675 MiB | **2.700 / 1.350 MiB** *(estoura VRAM c/ ativações)* |

Na RTX 4060 (8 GiB, ~6,4 GiB livres), `160×90` e `224×126` cabem com enorme folga tanto para `T=1` quanto para `T=4`/`T=8` em `B=32–64`; `640×360` é desnecessariamente pesado para `T >= 8`.

---

## 8. Limitações Identificadas

1. **Pequeno número de sessões independentes de voo real (5 no total; apenas 1 no Warehouse):** impede qualquer divisão independente treino/validação/teste no mapa Warehouse e cria forte concentração em uma única sessão (`demo_002_freestyle` = 63,1% dos frames de voo).
2. **Contaminação semântica do subconjunto oficialmente elegível:** 4 testes técnicos `i5_a_*`/`i5_b_*` estão marcados `eligible_for_training=true`, exigindo filtragem explícita no manifesto de experimento (ou revisão futura pelo operador no Explorer).
3. **Trechos de colisão/inversão em `i5_d_freeflight` (~19–21 s e ~56,6–60,1 s) e toque final em `demo_002_freestyle` (~294–300 s):** ainda presentes nas sessões oficiais.
4. **Escassez severa de decolagens (4 episódios), pousos (2 episódios) e descidas moduladas (`throttle` em `(0,05; 0,45)` = 0,54%).**
5. **Dependência de metadados manuais ausentes:** `map`, `game` e `mode` são `null` em `metadata.json` (identificação de mapa hoje depende de inspeção visual).
6. **Forte predominância de neutros em `pitch`/`roll` e bimodalidade de `throttle` (`0,50` vs. `1,00`):** exige perda e métricas sensíveis à atividade, além de investigar se entrada temporal curta (`T=4`) é necessária para distinguir atitude/velocidade quando o stick retorna ao centro.
7. **Caixa de chat do simulador visível em todas as gravações** no canto inferior direito.
8. **Dependências de ML ausentes na `.venv`** (`torch`, `torchvision`, `numpy`, `Pillow`).

---

## 9. Recomendações Direcionadas de Novas Gravações

O acervo atual **já permite um primeiro experimento exploratório de BC no mapa Freestyle** (para validar pipeline, baselines, métricas e capacidade da CNN — ver [`experimental_protocol.md`](experimental_protocol.md)). Entretanto, **antes de esperar autonomia consistente em voo fechado (E06) ou qualquer suporte ao Warehouse**, recomendam-se gravações cirúrgicas e curtas (1–2 min cada, seguindo `DATASET.md` §5):

| Prioridade | Alvo da coleta | Meta sugerida | Justificativa baseada em evidências |
|---|---|---|---|
| **P0 (Antes da E06 no Freestyle)** | **Decolagem + hover estável + avanço suave + pouso** no Freestyle, a partir de **múltiplas posições/orientações iniciais** | 4–6 sessões curtas (45–60 s cada), total ~4–5 min | Hoje existem apenas 4 decolagens (~6 s), 3 delas no mesmo ponto exato; sem diversidade de partida, a política não aprenderá a decolar nem estabilizar no ar |
| **P0 (Curadoria opcional pelo operador)** | Revisar no Dataset Explorer os trechos de inversão/colisão em `i5_d_freeflight` (~18,8–21 s e ~56,6–60,1 s) e decidir sobre a elegibilidade dos 4 testes `i5_a_*`/`i5_b_*` | Decisão humana (sem alterar automaticamente) | Evita ensinar colisões ou comandos `±1,0` com imagem parada |
| **P1 (Para cobertura de obstáculos no Freestyle)** | Navegação controlada em velocidade moderada entre anéis, treliça e blocos, incluindo **curvas à esquerda e à direita balanceadas** e **descida modulada** (`throttle < 0,50`) | 4–5 sessões (60–90 s cada), total ~5–7 min | Reduz dominância de `demo_002_freestyle` (hoje 63%), melhora a cobertura de `throttle` entre `0,10` e `0,45` (hoje 0,54%) e permite 2–3 sessões independentes para validação/teste |
| **P2 (Para habilitar o mapa Warehouse)** | Voos reais completos no Warehouse incluindo **decolagem no solo, corredores, travessia de arcos, curvas nos dois sentidos e pouso** | Mínimo 5–6 sessões independentes (60 s cada) | Hoje existe apenas 1 sessão real (41,9 s) sem decolagem — insuficiente para treinar e testar no Warehouse |
| **P3 (Higiene visual e metadados)** | Se o simulador permitir, ocultar o chat em jogo; registrar o nome do mapa no nome da sessão (ex.: `freestyle_takeoff_01`, `warehouse_corridor_01`) | Boas práticas nas novas sessões | Evita viés espúrio do overlay de chat e facilita agrupamento automático por mapa |
