# NeuroPilot — Arquitetura da Inferência em Tempo Real e Shadow Mode (E06-I1 / E06-I2)

> **Banner operacional obrigatório:** `SHADOW MODE — NO AUTONOMOUS CONTROL`
>
> Nesta entrega (E06-I1 e E06-I2), o sistema executa exclusivamente **observação, inferência em tempo real, registro sincronizado e diagnóstico comparativo**. Nenhum comando previsto é enviado ao simulador, nenhum dispositivo virtual é criado e `/dev/uinput` nunca é acessado.

---

## 1. Visão geral e separação de responsabilidades

A arquitetura da Etapa 06 (`src/neuropilot/pilot/`) separa explicitamente captura visual, pré-processamento, carregamento confiável de checkpoints, inferência `batch_size=1`, leitura não exclusiva do controle humano, telemetria computacional e persistência isolada, mantendo a camada de atuação completamente ausente nesta etapa (reservada à E06-I3 após implementação e validação independente de watchdog, parada de emergência e retomada humana).

```text
X11 / Simulador FPV
  │
  ▼ (1 processo contínuo FFmpeg x11grab, split=2)
  ├─► session.mp4 (fragmentado, NVENC ou libx264)
  └─► rawvideo rgb24 (224x126 bilinear @ 20 Hz)
        │
        ▼ (fila limitada maxsize=2, política drop-oldest)
  FramePreprocessor (RGB uint8 -> float32/255 -> RGBNormalizer -> buffer causal T)
        │
        ▼ (batch_size=1, model.eval(), torch.inference_mode(), FP32 padrão)
  RealTimeInferenceEngine ──► PhysicalCommand (throttle [0,1], yaw/pitch/roll [-1,1])
        │                                 │
        │                                 ▼ (ZERO atuação — somente registro e UI)
        │                    ShadowModeRunner ◄── HumanControlReader (evdev não exclusivo)
        │                          │
        │                          ├─► BoundedSessionWriter -> data/shadow_sessions/<id>/
        │                          ├─► TelemetryTracker (CLOCK_MONOTONIC, P50/P95/P99/max)
        │                          └─► Dataset Explorer (/api/v1/pilot/* -> #pilot)
```

---

## 2. Módulos implementados (`src/neuropilot/pilot/`)

| Módulo | Responsabilidade |
|---|---|
| `contracts.py` | Contratos de dados (`PhysicalCommand`, `CapturedFrame`, `HumanActionSample`, `InferenceOutput`, `CheckpointDescriptor`, `ShadowAnnotation`), banner obrigatório, metas iniciais de engenharia (Seção 6.7) e taxonomia de 16 categorias manuais de anotação. |
| `config.py` | Carregamento de `configs/pilot/shadow_default.json` com bloqueio *fail-closed* (`PilotSafetyError`) caso `mode != "shadow_only"` ou `actuation_enabled != False`. |
| `model_loader.py` | Descoberta e validação de checkpoints confiáveis em `models/behavioral_cloning/` (`best.pt` concluído/promovível, verificação SHA-256 contra `run_state.json`, carregamento exclusivo via `load_model_from_checkpoint()`, validação de `get_checkpoint_inference_contract()`, normalização RGB específica e descarga explícita de VRAM via `unload()`). |
| `preprocessing.py` | Reprodução exata do pré-processamento de treinamento (`rgb_uint8_to_tensor` + `RGBNormalizer` do checkpoint) e buffer circular estritamente causal para modelos temporais (`T > 1`), rejeitando regressão de timestamps e nunca preenchendo contexto com frames futuros. |
| `inference.py` | Motor `RealTimeInferenceEngine` (`batch_size=1`, `model.eval()`, `torch.inference_mode()`, CUDA quando disponível, FP32 como referência de equivalência numérica e suporte opcional a `fp16_amp` após verificação de equivalência). Valida finitude e limites físicos a cada passo e nunca aplica decodificação externa duplicada ao throttle. |
| `capture.py` | Captura contínua X11 (`X11ContinuousCapture`) por processo único FFmpeg com fila limitada (`drop-oldest`), detecção de frames repetidos/EOF/perda de captura; `ReplayFrameSource` determinístico para testes controlados; `HumanControlReader` reutilizando `PhysicalControllerRecorder` (`evdev`, não exclusivo, `CLOCK_MONOTONIC`) com busca estritamente causal (`timestamp_ns <= capture_ns`); `MockHumanControlReader` para testes sintéticos. |
| `telemetry.py` | Medição em relógio monotônico de FPS de captura, frequência efetiva de inferência, latências por estágio (captura, pré-processamento, H2D, inferência, pós-processamento, E2E observável em software), idade do frame, jitter, descartes, deadlines perdidos, CPU, RAM, GPU e VRAM. Distingue explicitamente latência de software da latência física de renderização do simulador. |
| `session.py` | Persistência isolada em `data/shadow_sessions/<session_id>/`, lock exclusivo `.shadow.lock`, `BoundedSessionWriter` com fila limitada (Parquet com timestamps `int64`, `metadata.json` atômico, `annotations.jsonl`, `shadow.log`), relatório `quality_report.json` com dupla análise comportamental (causal na captura e operacional na disponibilidade da previsão) reutilizando métricas auditadas BC v2.0. |
| `shadow.py` | Orquestrador `ShadowModeRunner` com tratamento de `SIGINT`/`SIGTERM`, detecção de perda de captura, desconexão do controle físico, frames obsoletos, falhas de inferência/persistência, preview JPEG com throttling para a UI (`ui_preview_hz = 5 Hz`) e alertas diagnósticos em tempo real. |

---

## 3. Componentes reutilizados sem duplicação

- **Behavioral Cloning (`neuropilot.bc`)**:
  - `load_model_from_checkpoint()`, `load_checkpoint()`, `get_checkpoint_inference_contract()`, `sha256_file()`, `resolve_device()` (`bc.training.trainer`).
  - `get_model_input_shape()` (`bc.models.registry`).
  - `RGBNormalizer`, `rgb_uint8_to_tensor()` (`bc.transforms`).
  - `evaluate_predictions()`, `compute_prediction_diagnostics()`, `compute_activity_and_natural_piloting_metrics()`, `evaluate_temporal_events()` (`bc.evaluation.*`, versão auditada `v2.0`).
- **Data Recorder (`neuropilot.recorder`)**:
  - `PhysicalControllerRecorder`, `discover_physical_controller()`, `ControllerConfig`, `WindowRegion`, `resolve_region()`, `load_config()`, trava de concorrência `lock.busy()`.
- **Dataset Explorer (`neuropilot.explorer` e `frontend/`)**:
  - `recording.monitors()`, `recording.thumbnail()`, middleware loopback + `TrustedHostMiddleware` + guarda CSRF (`writes` router), CSP (`img-src 'self' data:`), temas claro/escuro/sistema (`style.css`), helper `api()` (`Controls.tsx`) e geometria de joysticks virtuais de `Replay.tsx`.

---

## 4. Contrato obrigatório de inferência

Conforme `docs/behavioral_cloning/inference_contract.md`:

- Todos os modelos são carregados exclusivamente por `load_model_from_checkpoint()` com validação explícita de:
  - `public_output_space == "physical"`
  - `forward_returns_physical == True`
  - `apply_external_throttle_decode == False`
- A saída pública de `model(x)` já está na escala física:
  - `throttle ∈ [0, 1]` (`0.5` é apenas ponto médio estatístico, não garantia de hover)
  - `yaw, pitch, roll ∈ [-1, 1]`
- Para `BC-01 V5-A` e `BC-01 V5-B`, `CompactCNN.forward()` já executa a transformação inversa `(x + 1) / 2` internamente. O motor de inferência **nunca** aplica uma segunda decodificação.
- Apenas um modelo é mantido na GPU por vez; ao encerrar ou trocar de modelo, `LoadedPilotModel.unload()` libera memória CUDA.

---

## 5. Estrutura de persistência isolada

Cada sessão é gravada exclusivamente em `data/shadow_sessions/<session_id>/` (ignorado no `.gitignore`, totalmente isolado de `data/sessions/` e dos snapshots de treinamento):

```text
data/shadow_sessions/<session_id>/
├── metadata.json          # Metadados do modelo, contrato, captura, controle e status
├── session.mp4            # Vídeo sincronizado (opcional, fragmentado)
├── frames.parquet         # Timestamps int64 de captura e disponibilidade, drops, repetições
├── human_actions.parquet  # Ações humanas calibradas (CLOCK_MONOTONIC, int64)
├── predictions.parquet    # Previsões físicas, associações causal e operacional, latências, validade
├── telemetry.parquet      # Série temporal computacional (FPS, Hz, latências, CPU/RAM/GPU/VRAM)
├── annotations.jsonl      # Anotações comportamentais manuais (16 categorias)
├── quality_report.json    # Relatório consolidado (métricas BC v2.0 causal + operacional + telemetria)
└── shadow.log             # Registro de eventos, alertas e falhas
```

Na comunicação JSON com o frontend (`/api/v1/pilot/*`), todos os timestamps `int64` são serializados como `string` para impedir perda de precisão em IEEE-754 (`Number`).
