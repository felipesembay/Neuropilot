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
