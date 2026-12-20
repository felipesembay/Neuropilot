# CompactCNNGRU (T=8) — Benchmark de Inferência (`batch_size = 1`)

- **Data (UTC):** `2026-12-16T22:07:28Z`
- **Hardware:** `NVIDIA GeForce RTX 4060` (VRAM total: `7802.25 MiB`, PyTorch `2.14.1+cu126`, CUDA `12.6`)
- **Entrada:** `[1, 8, 3, 126, 224]` (RGB `224x126`, `T=8`)
- **Parâmetros:** `1,027,556` (treináveis: `1,027,556`) | **Pesos FP32:** `3.92 MiB` | **Checkpoint:** `11.818 MiB` (`best.pt`)
- **Custo (por inferência):** `667.431 MMACs` (`1334.863 MFLOPs`) | **RAM RSS Pico:** `1464.9 MiB`
- **Orçamento de referência (20 Hz):** `50.0 ms` por decisão

| Estágio / Modo | P50 (ms) | P95 (ms) | P99 (ms) | Média (ms) | FPS (P50) | VRAM Pico Aloc./Res. (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Pré-processamento RGB→Tensor (CPU) | 0.314 | 0.362 | 0.401 | 0.325 | 3181.0 | — |
| Transferência CPU→GPU (H2D) | 0.283 | 0.304 | 0.319 | 0.286 | 3533.2 | — |
| Inferência pura — CPU FP32 | 4.921 | 6.007 | 6.402 | 4.604 | 203.2 | CPU |
| Inferência pura — GPU FP32 | 0.624 | 0.648 | 0.675 | 0.625 | 1602.0 | 31.1 / 44.0 |
| Inferência pura — GPU AMP FP16 | 0.908 | 1.049 | 1.182 | 0.925 | 1101.8 | 27.7 / 46.0 |
| Transferência GPU→CPU (D2H) | 0.012 | 0.013 | 0.020 | 0.012 | 83980.7 | — |
| Ponta-a-ponta isolado (Prep + H2D + GPU FP32 + D2H) | 1.233 | 1.301 | 1.339 | 1.244 | 810.8 | — |
| Ponta-a-ponta isolado (Prep + H2D + GPU AMP FP16 + D2H) | 1.601 | 2.221 | 2.316 | 1.685 | 624.5 | — |
| Opcional: Cache de features visuais (GPU AMP FP16, equiv FP32=FAIL, max_diff=2.90e-05) | 0.979 | 1.021 | 1.139 | 0.966 | 1021.4 | — |

> **Ressalva metodológica:** A referencia de 20 Hz implica orcamento total de 50 ms por decisao. A latencia isolada do modelo nao comprova viabilidade em tempo real em loop fechado, pois o simulador, captura X11, redimensionamento, injecao uinput e jitter do sistema operacional tambem consomem parte desse orcamento.
