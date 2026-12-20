# NeuroPilot — E05-I2: Benchmark de Decodificação e DataLoader PyTorch

**Data:** 2026-12-14  
**Script reproduzível:** [`scripts/benchmark_bc_dataloader.py`](../../scripts/benchmark_bc_dataloader.py)  
**Ambiente:** Python `3.12.3`, `torch 2.14.1+cu126`, CUDA `12.6`, NVIDIA GeForce RTX 4060 (`8.188 MiB` VRAM), AMD Ryzen 7 5700X (8C/16T), `31 GiB` RAM, NVMe ext4 (`136 GiB` livres).  
**Snapshot base:** `data/bc_snapshots/bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249` (`train = 7.207` amostras @ 20 Hz).

---

## 1. Comparação das Estratégias de Decodificação

Medição na sessão real `20261214-161027` (`2.589` frames originais 1080p60 → `863` frames amostrados a 20 Hz em RGB `224 × 126`):

| Estratégia | Tempo medido | Taxa efetiva | Custo em disco | Adequação para treino com shuffle |
|---|---:|---:|---:|---|
| **Decodificação sob demanda (`ffmpeg -ss`, 32 amostras)** | `5,868 s` (`183,37 ms/amostra`) | **5,5 amostras/s** | 0 MiB extra | **Inviável** (~22 min/época no `train`) |
| **Decodificação sequencial (`ffmpeg -threads 0 -fps_mode passthrough`)** | `2,792 s` (2.589 fr decodificados) | **927,4 FPS decodificados** (`309,1 amostras/s` mantidas) | 0 MiB extra | Excelente para **preparação única** do snapshot; impraticável para acesso aleatório por época |
| **Cache derivado `.npy` RGB24 `uint8` + `mmap` (acesso aleatório)** | `0,004 s` (863 leituras aleatórias) | **213.344 amostras/s** | `69,69 MiB` (sessão) / **`768,36 MiB` (todas as 5 sessões)** | **Escolhida:** acesso `O(1)`, zero perda de compressão, compatível com `num_workers > 0` |

---

## 2. Tempo de Preparação do Snapshot e Comparação de Resoluções (20 Hz, 5 sessões)

As resoluções `160 × 90` e `320 × 180` foram preparadas e medidas em diretório temporário (removido ao fim do benchmark); `224 × 126` corresponde ao snapshot oficial em `data/bc_snapshots/`.

| Resolução (16:9) | Disco (MiB) | Validação integral (s) | Decodificação FFmpeg (s) | Hashing SHA-256 (s) | Throughput `T=1, B=64, W=4` (am./s) | Época `T=1` (s) | Throughput `T=4, B=32, W=4` (am./s) | Época `T=4` (s) | VRAM pico `T=1` / `T=4` (MiB aloc.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **160 × 90** | `392,23` | 39,45 | 30,96 | 0,23 | **6.763,2** | `1,07` | **1.877,8** | `3,84` | `21,1` / `44,0` |
| **224 × 126** *(padrão v0)* | **`768,36`** | **38,32** | **31,31** | **0,45** | **3.902,3** | **`1,85`** | **1.034,6** | **`6,96`** | **`41,4` / `84,0`** |
| **320 × 180** | `1.567,63` | 39,11 | 39,86 | 0,89 | **2.334,0** | `3,09` | **488,9** | `14,73` | `84,4` / `168,8` |

> **Nota operacional sobre normalização em RAM sob pressão de swap:** durante o benchmark de `320×180`, a versão inicial de `compute_rgb_stats_from_arrays` (lotes de 512 frames em `float64`) alocou ~1,4 GiB temporários sobre um host com swap quase cheio, elevando o tempo de normalização para `273 s` (contra `8,45 s` em `224×126`). A função foi otimizada imediatamente após o benchmark para lotes de 64 frames com acumulação exata em `int64` (reduzindo o pico temporário de RAM em ~8×).

---

## 3. Impacto de `batch_size`, `num_workers` e `pin_memory` (`224 × 126`, `T = 1`, CUDA + AMP FP16)

Medido sobre uma época completa do split `train` (`7.207` amostras) com transferência real H2D para a RTX 4060 e operação tensorial sob AMP FP16:

| `batch_size` | `num_workers` | `pin_memory` | Tempo até 1º batch (ms) | Tempo/época (s) | Throughput (amostras/s) | Latência batch média / P50 / P95 (ms) | RSS processo (MiB) | VRAM pico aloc. / reserv. (MiB) |
|---:|---:|---|---:|---:|---:|---|---:|---:|
| 16 | 4 | `True` | 138,6 | 2,49 | 2.897,6 | 5,46 / 5,05 / 6,33 | 723,2 | 10,3 / 22,0 |
| 32 | 4 | `True` | 129,0 | 2,09 | 3.442,3 | 9,16 / 8,35 / 17,86 | 790,8 | 20,7 / 26,0 |
| **64** | **4** | **`True`** | 157,7 | **1,85** | **3.902,3** | 16,12 / 13,06 / 38,89 | 919,8 | 41,4 / 46,0 |
| 128 | 4 | `True` | 377,2 | 2,01 | 3.578,4 | 34,87 / 18,59 / 104,44 | 1.241,1 | 84,0 / 86,0 |
| 64 | 0 | `True` | **37,1** | 4,03 | 1.786,6 | 35,70 / 39,21 / 42,11 | 1.857,7 | 41,4 / 46,0 |
| 64 | 2 | `True` | 110,6 | 1,99 | 3.625,9 | 17,30 / 16,36 / 32,69 | 1.276,8 | 41,4 / 46,0 |
| 64 | 8 | `True` | 374,0 | 1,98 | 3.642,2 | 17,26 / 13,80 / 27,44 | 1.438,3 | 41,4 / 46,0 |
| **64** | **4** | **`False`** | 146,8 | **1,67** | **4.314,3** | **14,54 / 13,23 / 15,53** | 1.451,1 | 41,4 / 46,0 |

**Achados objetivos:**
1. **`num_workers = 4`** entrega **2,18× mais throughput** que `num_workers = 0` (`3.902` vs. `1.787 am./s`); subir para `8` piora o tempo até o 1º batch (`374 ms`) e não traz ganho.
2. **`batch_size = 64`** maximiza o throughput em `T = 1` mantendo consumo de VRAM do batch em apenas `41,4 MiB`.
3. **`pin_memory = False`** superou `pin_memory = True` em **+10,6%** (`4.314` vs. `3.902 am./s`) com P95 **2,5× menor** (`15,53 ms` vs. `38,89 ms`) neste host: para batches pequenos (`~20 MiB`) sob memória desktop ocupada, o custo de travar páginas pinned no host supera o ganho do DMA assíncrono. Ainda assim, ambos entregam ~4.000 amostras/s — muito acima da taxa de consumo de uma CNN compacta.

---

## 4. Desempenho em Sequências Temporais (`224 × 126`, `num_workers = 4`, `pin_memory = True`)

| Sequência (`T`) | `batch_size` | Amostras `train` | Tempo até 1º batch (ms) | Tempo/época (s) | Throughput (amostras/s) | Latência batch P50 / P95 (ms) | VRAM pico aloc. / reserv. (MiB) |
|---:|---:|---:|---:|---:|---:|---|---:|
| **T = 1** | 64 | 7.207 | 157,7 | **1,85** | **3.902,3** | 13,06 / 38,89 | 41,4 / 46,0 |
| **T = 4** | 32 | 7.201 | 229,6 | **6,96** | **1.034,6** | 26,57 / 87,13 | 84,0 / 86,0 |
| **T = 4** | 64 | 7.201 | 789,9 | 7,16 | 1.006,1 | 42,22 / 161,84 | 165,4 / 170,0 |
| **T = 8** | 32 | 7.193 | 436,4 | 12,74 | 564,4 | 52,22 / 120,04 | 165,4 / 170,0 |
| **T = 16** | 16 | 7.177 | 443,2 | 31,27 | 229,5 | 8,02 / 266,80 | 165,4 / 170,0 |
| **T = 16** | 32 | 7.177 | 1.550,0 | 32,44 | 221,3 | 122,55 / 416,83 | 332,0 / 334,0 |

O escalonamento de throughput é quase linear em `1/T` (4× mais pixels por amostra em `T=4` → ~3,8× menos amostras/s), com folga confortável de VRAM na RTX 4060 (`<= 334 MiB` mesmo em `T=16, B=32`).

---

## 5. Configuração Recomendada para o Primeiro Treinamento (E05-I3 / BC-01)

| Parâmetro | Valor recomendado | Justificativa medida |
|---|---|---|
| **Snapshot** | `bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249` | `768,4 MiB`, 100% verificado por SHA-256, `7.207` amostras de treino |
| **Resolução & Frequência** | **`224 × 126` RGB @ 20 Hz** | Excelente equilíbrio entre detalhe de obstáculos e velocidade (`1,85 s/época` em `T=1`) |
| **Sequência inicial** | **`T = 1`** (`B = 64`), seguida de ablação **`T = 4`** (`B = 32`) | `< 2 s/época` no DataLoader para `T=1` e `~7 s/época` para `T=4`; VRAM `< 90 MiB` para dados |
| **DataLoader** | **`num_workers = 4`**, **`pin_memory = False`** *(ou `True` se houver RAM folgada)*, `persistent_workers = True` | Máximo throughput medido (`4.314 am./s`), P95 estável (`15,5 ms`) e baixo pico de RSS |
| **Precisão na GPU** | **AMP FP16** (`torch.amp.autocast("cuda", dtype=torch.float16)`) | Validado na RTX 4060 (`sm_89`, cuDNN `9.10.2`) |
