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
