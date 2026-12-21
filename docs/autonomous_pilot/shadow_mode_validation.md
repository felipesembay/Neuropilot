# NeuroPilot — Validação da Inferência em Tempo Real e Shadow Mode (E06-I1 / E06-I2)

> **Status de governança:** Validações automatizadas e controladas (**Testes A, B e E**) concluídas com sucesso.
> **Testes interativos com simulador e pilotagem humana (Testes C, D e F): PENDENTES DE EXECUÇÃO PELO PESQUISADOR.**
>
> As entregas **E06-I1** e **E06-I2** **não** devem ser declaradas integralmente aprovadas antes da conclusão e aprovação dos testes reais no simulador FPV.

---

## 1. Teste A — Equivalência numérica offline (executado em `val`, sem holdouts)

**Metodologia:**
- **Imagens reais:** `128` frames RGB `224×126` (`uint8`) provenientes exclusivamente da partição `val` (`i5_c_controlled`) do snapshot congelado V3 (`bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2`, digest `831423ba80027943...`).
- **Holdouts protegidos (`test` e `ood`):** não acessados.
- **Referência oficial:** `load_model_from_checkpoint()` + `BCDataset(split="val")` com normalização específica de cada checkpoint.
- **Tolerância documentada:**
  - FP32 (padrão do runtime): `atol <= 1e-5` (diferença de arredondamento esperada `<= 1e-6`).
  - FP16 AMP (opcional, não padrão): reportado empiricamente antes de qualquer decisão de uso.
- **Dispositivo:** `NVIDIA GeForce RTX 4060` (`cuda:0`).

| Candidato | Arquitetura | SHA-256 (prefixo) | FP32 Max Abs Diff (N=128) | FP32 Mean Abs Diff | FP32 vs FP16 AMP Max Diff (N=64) | Dupla decodificação throttle |
|---|---|---|---:|---:|---:|---|
| **BC-01 V3** (`bc01_v3_full_seed42`) | `CompactCNN` | `e8b6c0bc5e54cf2c` | **`0.0`** | `0.0` | `0.000585` | Ausente (comprovado) |
| **BC-01 V5-B** (`bc01_v5b_tanh_seed42`) | `CompactCNN` | `d4658a90b3069d02` | **`0.0`** | `0.0` | `0.000299` | Ausente (comprovado) |
| **BC-01 V5-A** (`bc01_v5a_scale_seed42`) | `CompactCNN` | `ce5556316afdd8d0` | **`0.0`** | `0.0` | `0.000383` | Ausente (comprovado) |
| **BC-01 V4-C** (`bc01_v4c_combined_seed42`) | `CompactCNN` | `01955a80f0a72026` | **`0.0`** | `0.0` | `0.000421` | Ausente (comprovado) |
| **BC-03 MobileNetV3** (`bc03_mobilenetv3_seed42`) | `MobileNetV3SmallBC` | `14ae00c8dd023089` | **`0.0`** | `0.0` | `0.011218` | Ausente (comprovado) |

**Decisão técnica justificada:** manter **FP32 como precisão padrão** do motor de inferência. Em FP32 a equivalência numérica é exata (`0.0`), o consumo de VRAM é inferior a `30 MiB` e a latência total P95 permanece entre `0.93 ms` e `4.00 ms` (< 8% do orçamento nominal de `50 ms`), eliminando qualquer necessidade de aceitar drift de `0.0112` em FP16 AMP na `MobileNetV3`.

---

## 2. Teste B — Runtime controlado e benchmarks em GPU (executado)

### 2.1 Benchmark `batch_size=1` sem pacing (200 iterações após warmup=20, CUDA FP32)

| Candidato | Pré-proc P50 / P95 (ms) | H2D P50 / P95 (ms) | Inferência P50 / P95 (ms) | Pós-proc P50 / P95 (ms) | Total P50 / P95 / P99 / Max (ms) | Hz efetivo | VRAM alocada (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BC-01 V3** | `0.10 / 1.80` | `0.09 / 0.15` | `0.70 / 1.34` | `0.04 / 0.09` | `1.00 / 3.06 / 5.85 / 7.66` | `775.7` | `27.84` |
| **BC-01 V5-B** | `0.07 / 0.09` | `0.08 / 0.09` | `0.56 / 0.74` | `0.04 / 0.05` | `0.74 / 0.93 / 1.01 / 1.03` | `1272.1` | `27.84` |
| **BC-01 V5-A** | `0.07 / 0.10` | `0.08 / 0.09` | `0.61 / 0.81` | `0.04 / 0.04` | `0.80 / 1.03 / 1.22 / 1.43` | `1184.1` | `27.84` |
| **BC-01 V4-C** | `0.09 / 1.76` | `0.09 / 0.14` | `0.69 / 1.23` | `0.04 / 0.07` | `0.98 / 2.77 / 3.72 / 4.05` | `801.1` | `27.84` |
| **BC-03 MobileNetV3** | `0.08 / 0.11` | `0.08 / 0.09` | `3.27 / 3.78` | `0.04 / 0.05` | `3.47 / 4.00 / 4.53 / 4.88` | `279.4` | `29.34` |

### 2.2 Execução controlada de Shadow Mode com pacing a 20 Hz (`BC-01 V5-B`, 100 frames reais de `val`)

| Indicador (Seção 6.7) | Meta inicial | Resultado medido (Teste B) | Status |
|---|---:|---:|---|
| Frequência nominal | `20 Hz` | `20.0 Hz` | Atendido |
| Frequência efetiva | `>= 19 Hz` | `19.58 Hz` | Atendido |
| Latência E2E observável em software (P50 / P95 / P99 / Max) | `P95 <= 50 ms` | `1.86 / 2.39 / 14.88 / 17.29 ms` | Atendido |
| Violações de causalidade | `0` | `0` | Atendido |
| Comandos inválidos | `0` | `0` | Atendido |
| Crescimento ilimitado de filas / overflows do escritor | `0` | `0` | Atendido |
| Envio de comandos ao simulador | `0` | `0` | Atendido |
| Crescimento de RAM RSS (5 s) / VRAM pico alocada | — | `+2.1 MiB` / `39.69 MiB` | Estável |

> **Nota obrigatória:** a latência E2E medida acima corresponde exclusivamente ao pipeline observável em software (`CLOCK_MONOTONIC`). A latência física de renderização do simulador FPV não é mensurada por este teste.

---

## 3. Teste E — Falhas controladas (executado via testes automatizados em `tests/pilot/`)

| Cenário de falha controlada | Verificação executada | Resultado |
|---|---|---|
| Perda de captura (`EOF` / falha do produtor) | `ReplayFrameSource(stall_after_n=5)` -> `stop_reason="capture_loss"`, falha registrada | Aprovado |
| Desconexão do controle físico | `MockHumanControlReader(disconnect_after_s=0.05)` -> desconexão detectada e registrada | Aprovado |
| Checkpoint incompatível, externo, `last.pt` ou SHA-256 alterado | Rejeitados com `CheckpointTrustError` antes do carregamento | Aprovado |
| Falha numérica na inferência (`NaN` / `Inf` / fora dos limites físicos) | Capturada em `InferenceOutput(valid=False)`, sem propagação de comando inválido | Aprovado |
| Interrupção pelo usuário (`SIGINT` / `request_stop`) | Encerramento limpo, geração de `quality_report.json` e liberação de lock | Aprovado |
| Pressão sobre filas de captura | Fila limitada (`maxsize=2`) descarta frames antigos (`drop-oldest`), sem crescimento ilimitado | Aprovado |
| Falha de persistência (erro de disco/I/O) | Detectada em `BoundedSessionWriter`, `stop_reason="persistence_error"`, falha registrada | Aprovado |
| Concorrência entre sessões Shadow Mode | `ShadowSessionLock` (`flock`) bloqueia segunda sessão simultânea (`ShadowSessionConflictError`) | Aprovado |
| Frames obsoletos (`frame_age_ms > 150 ms`) | Marcados como `valid=False` (`stale_frame`) e excluídos das métricas comportamentais | Aprovado |
| Ausência estrutural de atuação | Auditoria AST + API + runtime comprova zero imports de `UInput`/`virtual_controller`, zero escrita em `/dev/uinput` e zero rotas de atuação | Aprovado |

---

## 4. Testes interativos pendentes de execução pelo pesquisador

| Teste | Escopo | Modelo inicial | Duração | Status |
|---|---|---|---|---|
| **Teste C** | Simulador FPV aberto no mapa Freestyle; captura X11 real, inferência, monitoramento e ausência de atuação | `BC-01 V5-B` (`seed 42`) | `60 s` | **PENDENTE (validação humana)** |
| **Teste D** | Pilotagem humana completa no Freestyle (decolagem, sustentação, deslocamento, curvas, obstáculos, recuperação, pouso) + anotações manuais | `BC-01 V5-B` (e opcional `BC-01 V3`) | `180 s` | **PENDENTE (validação humana)** |
| **Teste F** | Sessão prolongada de estabilidade (RAM, VRAM, latência P95/P99, frequência efetiva, integridade dos arquivos e encerramento) | `BC-01 V5-B` (`seed 42`) | `600 s` (10 min) | **PENDENTE (validação humana)** |

Todos os comandos prontos para execução pelo pesquisador (terminal e interface web) estão documentados em `shadow.txt`.
