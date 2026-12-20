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
