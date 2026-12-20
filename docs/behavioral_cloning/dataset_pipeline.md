# NeuroPilot — E05-I2: Pipeline de Dataset para Behavioral Cloning

**Data:** 2026-12-14  
**Etapa / Incremento:** E05-I2 (`Behavioral Cloning Dataset Pipeline` + Complemento Organizacional)  
**Escopo:** Infraestrutura reproduzível, segura e auditada de preparação e carregamento de dados PyTorch para treinamento supervisionado de Behavioral Cloning. Nenhuma rede neural foi implementada ou treinada; nenhum contrato do gravador, do validador ou do Dataset Explorer foi modificado.

---

## 1. Ambiente de Treinamento e Dependências Instaladas

As dependências de aprendizado foram instaladas **exclusivamente na `.venv` do NeuroPilot** (`Python 3.12.3`), separadas das dependências do gravador (`requirements.txt`) e do Explorer (`requirements-explorer.lock`), e registradas em [`requirements-bc.txt`](../../requirements-bc.txt). Drivers NVIDIA, CUDA Toolkit sistêmico e ambientes Conda não foram tocados.

### 1.1 Seleção de distribuição e compatibilidade CUDA

- **Hardware e driver auditados:** NVIDIA GeForce RTX 4060 (`sm_89`, `8.188 MiB` VRAM), Driver `580.196.07` (suporte máximo anunciado pelo driver: **CUDA 13.0**).
- **Achado crítico no `--dry-run`:** o índice padrão do PyPI resolvia `torch 2.15.0` vinculado a `cuda-toolkit==13.2.2`, incompatível com o driver `580.196.07` (CUDA 13.0). A seleção foi portanto fixada exclusivamente no índice oficial `--index-url https://download.pytorch.org/whl/cu126`, garantindo compatibilidade estrita com CUDA 12.6 (`<= 13.0`).

### 1.2 Pacotes principais e transitivos instalados

| Categoria | Pacotes e versões |
|---|---|
| **Autorizados (diretos)** | `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `numpy==2.5.4`, `Pillow==13.0.0` |
| **Runtime CUDA 12.6 (transitivos do PyTorch)** | `cuda-toolkit==12.6.3`, `cuda-bindings==12.9.7`, `cuda-pathfinder==1.6.0`, `nvidia-cuda-runtime-cu12==12.6.77`, `nvidia-cublas-cu12==12.6.4.1`, `nvidia-cudnn-cu12==9.10.2.21`, `nvidia-cufft-cu12==11.3.0.4`, `nvidia-cufile-cu12==1.11.1.6`, `nvidia-curand-cu12==10.3.7.77`, `nvidia-cusolver-cu12==11.7.1.2`, `nvidia-cusparse-cu12==12.5.4.2`, `nvidia-cusparselt-cu12==0.7.1`, `nvidia-cuda-cupti-cu12==12.6.80`, `nvidia-cuda-nvrtc-cu12==12.6.85`, `nvidia-nccl-cu12==2.29.3`, `nvidia-nvjitlink-cu12==12.9.86`, `nvidia-nvshmem-cu12==3.4.5`, `nvidia-nvtx-cu12==12.6.77`, `triton==3.8.0` |
| **Utilitários Python (transitivos do PyTorch)** | `filelock==4.2.4`, `fsspec==2026.9.0`, `jinja2==3.1.6`, `MarkupSafe==3.0.3`, `mpmath==1.3.0`, `networkx==3.7`, `setuptools==78.1.0`, `sympy==1.14.0` |
| **Dependências pré-existentes** | 100% preservadas sem downgrade ou alteração (`pyarrow==18.1.0`, `evdev==2.0.0`, `fastapi==0.168.0`, `typing_extensions==4.16.0`, etc.) |

### 1.3 Validação pós-instalação

- `.venv/bin/python -m pip check`: `No broken requirements found.`
- `torch.cuda.is_available()`: **`True`** (`NVIDIA GeForce RTX 4060`, compute capability `(8, 9)`, CUDA runtime `12.6`, cuDNN `9.10.2`).
- Multiplicação matricial real na GPU (`512×512`) aprovada em **FP32** e sob **`torch.amp.autocast("cuda", dtype=torch.float16)`** (`dtype=torch.float16`, 100% finito, `12,88 MiB` VRAM).

---

## 2. Organização Modular do Código e Experimentos

```text
NeuroPilot/
├── configs/bc/
│   ├── README.md
│   └── experiment_v0.json              # Configuração reproduzível inicial do BC-01
├── src/neuropilot/bc/
│   ├── __init__.py
│   ├── config.py                       # Contratos de configuração e validação estrita
│   ├── sampling.py                     # Amostragem temporal por capture_ns e janelas causais
│   ├── manifest.py                     # Proveniência criptográfica e guarda anti-vazamento
│   ├── snapshot.py                     # Snapshot imutável de treinamento (fail-closed)
│   ├── transforms.py                   # RGB uint8 -> Tensor float32 + normalização só do treino
│   ├── dataset.py                      # BCDataset (T=1, 4, 8, 16; mmap por worker)
│   ├── dataloader.py                   # DataLoader determinístico (shuffle exclusivo no treino)
│   ├── models/__init__.py              # Reservado para arquiteturas neurais (E05-I3+)
│   ├── training/__init__.py            # Reservado para loops de treinamento (E05-I3+)
│   └── evaluation/__init__.py          # Reservado para avaliação offline e baselines (E05-I3+)
├── scripts/
│   ├── prepare_bc_dataset.py           # CLI de preparação e verificação de snapshots
│   └── benchmark_bc_dataloader.py      # CLI de benchmark de decodificação e DataLoader
├── tests/bc/
│   └── test_bc_pipeline.py             # Suíte automatizada (13 testes)
├── models/
│   ├── README.md
│   ├── behavioral_cloning/README.md    # Pesos/checkpoints BC-00..BC-05 (ignorado pelo git)
│   └── reinforcement_learning/README.md
└── experiments/
    └── behavioral_cloning/README.md    # Manifestos, métricas e gráficos por experiment_id/run_id
```

Identificadores oficiais de experimentos: `BC-00` (baselines estatísticos), `BC-01` (CNN compacta), `BC-02` (ResNet), `BC-03` (MobileNet), `BC-04` (CNN+GRU), `BC-05` (CNN+LSTM). O [`.gitignore`](../../.gitignore) foi atualizado para ignorar pesos/checkpoints, `data/bc_snapshots/`, caches `.npy`/`.npz`/`.lmdb`, logs e predições individuais, permitindo versionamento seletivo de configurações, manifestos, métricas agregadas e gráficos revisados.

---

## 3. Manifesto Experimental e Divisão (`configs/bc/experiment_v0.json`)

Nenhuma sessão nova em `data/sessions/` entra automaticamente em experimentos existentes; toda sessão deve ser declarada explicitamente na configuração.

| Partição | Sessões declaradas | Mapa | Schema | Frames elegíveis (60 Hz) | Frames amostrados (20 Hz) | Proveniência verificada (`original_mp4_sha256` prefixo) |
|---|---|---|---:|---:|---:|---|
| **`train`** | `demo_002_freestyle` | Freestyle | 1.4 | 18.010 | 6.004 | `f6eb7b47…` (única) |
| **`train`** | `i5_d_freeflight` | Freestyle | 1.4 | 3.608 | 1.203 | `62a9d222…` (única) |
| **`val`** | `i5_c_controlled` | Freestyle | 1.4 | 1.804 | 602 | `16299d04…` (única) |
| **`test`** | `20261214-161027` | Freestyle | 1.5 | 2.589 | 863 | `7ec5e2c9…` (única, dia distinto) |
| **`ood`** | `20261213-162128` | Warehouse | 1.5 | 2.515 | 838 | `b62b90c2…` (única) |
| **`excluded`** | `i5_a_idle_r2`, `i5_b_axes`, `i5_b_axes_r2`, `i5_b_roll` | 3 WH / 1 FS | 1.4 | 3.330 *(não indexados)* | **0** | Registradas apenas como excluídas no manifesto; aprovações originais intocadas |

**Guarda anti-vazamento (`check_no_cross_split_provenance_leakage`):** bloqueia com `ProvenanceLeakageError` se quaisquer duas partições ativas compartilharem `session_id`, `original_session_id`, `original_mp4_sha256` (`capture_evidence.json`) ou o `SHA-256` atual do `session.mp4`.

---

## 4. Estratégia de Snapshot Seguro e Imutável

Implementado em [`src/neuropilot/bc/snapshot.py`](../../src/neuropilot/bc/snapshot.py) **diretamente sobre os contratos oficiais** (`eligible_frame_snapshot`, `segments.starts`, `session_guard`, `published_conflict`), sem alterar uma única linha do gravador ou do validador:

1. **Validação integral única na preparação:** cada sessão ativa entra em `with eligible_frame_snapshot(session_dir):`, adquirindo trava compartilhada `LOCK_SH`, executando `validate_session()` integral sob `validation_slot` e recusando (*fail-closed*) qualquer sessão inelegível, rejeitada ou com conflito de publicação.
2. **Proteção contra concorrência durante a leitura:** a leitura de `frames.parquet`, `dataset.parquet` e a decodificação FFmpeg ocorrem integralmente **dentro** da trava `LOCK_SH`, com conferência `guard.snapshot(session_dir)` antes e depois da decodificação. Qualquer edição/exclusão concorrente pelo Dataset Explorer é bloqueada com `Busy`/409 ou aborta o snapshot.
3. **Publicação atômica e limpeza garantida:** artefatos são montados em `data/bc_snapshots/.staging/<nome>_<pid>_<ts>/`, recebem `fsync` e só são promovidos via `os.rename()` após validação integral. Exceções ou cancelamentos encerram subprocessos FFmpeg, liberam `LOCK_SH` e apagam a pasta temporária em `.staging/`.
4. **Identidade, imutabilidade e política de invalidação no consumo:**
   - O snapshot oficial gerado para v0 é `data/bc_snapshots/bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249` (`768,36 MiB`, `manifest_digest = 3404fa0eac47…`).
   - Ao abrir o snapshot (`load_and_verify_snapshot`), o consumidor verifica o `manifest_digest`, o **`SHA-256` de 100% dos artefatos do snapshot** (`index.parquet` e todos `frames_*.npy`) e confere o estado atual das sessões-fonte em `data/sessions/` (elegibilidade publicada, `semantic.content_digest`, tamanhos e hashes dos artefatos leves, sem re-executar `ffprobe` a cada batch ou época).
   - Qualquer adulteração do cache dispara `SnapshotIntegrityError`; qualquer revogação de elegibilidade, edição ou corrupção na sessão-fonte dispara `SnapshotStaleOrRevokedError`, impossibilitando contornar a elegibilidade oficial.

---

## 5. Decodificação, Pré-processamento e Amostragem Temporal

### 5.1 Decodificação escolhida: cache derivado `.npy` RGB24 `uint8` com `mmap`

A comparação empírica em [`dataloader_benchmark.md`](dataloader_benchmark.md) comprovou que decodificação sob demanda via `ffmpeg -ss` atinge apenas `5,5 amostras/s` (`183 ms/amostra`), enquanto o cache derivado `.npy` RGB `uint8` gerado em um único passo sequencial com `-fps_mode passthrough` e lido via `np.load(..., mmap_mode="r")` atinge `213.344 amostras/s` em acesso aleatório, com `0` perda de compressão JPEG e ocupando apenas `768,36 MiB` em disco para `224×126 @ 20 Hz`.

**Nota técnica crítica confirmada durante o desenvolvimento:** o uso obrigatório de **`-fps_mode passthrough`** no FFmpeg evita que o muxer `rawvideo` duplique frames em intervalos ligeiramente acima de `16,667 ms` (como ocorreu em `demo_002_freestyle`, onde sem `passthrough` o FFmpeg gerou `18.011` frames para `18.010` esperados — falha capturada imediatamente pela guarda `decoded_count != expected_total_frames`). A correspondência exata pixel a pixel em RGB foi confirmada contra uma decodificação independente (`ffmpeg select -> PNG -> Pillow RGB`).

### 5.2 Normalização exclusiva no treino

Calculada em aritmética inteira exata (`int64` -> `float64`) **apenas** sobre os `7.207` frames do split `train` (`demo_002_freestyle` + `i5_d_freeflight`, `224×126` RGB em `[0, 1]`):

- **Mean RGB (`train`):** `[0.565069, 0.652071, 0.675048]`
- **Std RGB (`train`):** `[0.268657, 0.176919, 0.242664]`

### 5.3 Critério de amostragem temporal e janelas causais

- **Timestamps reais (`capture_ns`):** dentro de cada segmento contínuo (`iter_eligible_segments`), o frame 0 é mantido e cada frame subsequente `i` é selecionado deterministicamente quando `capture_ns[i] - capture_ns[ultimo_mantido] >= round(1e9 / target_hz) - round(1e9 / 120)` (para `60 Hz`, todos os frames do segmento são mantidos sem duplicação). A tolerância de meio período de 60 Hz (`8,333 ms`) impede que o jitter de `±0,03 ms` da captura a `59,999 Hz` descarte frames nominais em 30/20/15/10 Hz.
- **Sequências causais (`T ∈ {1, 4, 8, 16}`):** construídas por janela deslizante estritamente dentro de cada `(session_id, segment_id)`, usando apenas observações presentes e passadas (`capture_ns` estritamente crescente) com o alvo pertencente ao **último frame** da janela. Segmentos menores que `T` produzem 0 janelas (sem padding fictício).

### 5.4 Quantidade efetiva de amostras por partição, frequência e tamanho de sequência

| Partição | Frequência | `T = 1` | `T = 4` | `T = 8` | `T = 16` |
|---|---|---:|---:|---:|---:|
| **`train`** (`demo_002_freestyle` + `i5_d_freeflight`, 2 segs) | **60 Hz** | 21.618 | 21.612 | 21.604 | 21.588 |
| | **30 Hz** | 10.809 | 10.803 | 10.795 | 10.779 |
| | **20 Hz** *(padrão v0)* | **7.207** | **7.201** | **7.193** | **7.177** |
| | **15 Hz** | 5.405 | 5.399 | 5.391 | 5.375 |
| | **10 Hz** | 3.604 | 3.598 | 3.590 | 3.574 |
| **`val`** (`i5_c_controlled`, 1 seg) | **60 Hz** | 1.804 | 1.801 | 1.797 | 1.789 |
| | **30 Hz** | 902 | 899 | 895 | 887 |
| | **20 Hz** *(padrão v0)* | **602** | **599** | **595** | **587** |
| | **15 Hz** | 451 | 448 | 444 | 436 |
| | **10 Hz** | 301 | 298 | 294 | 286 |
| **`test`** (`20261214-161027`, 1 seg) | **60 Hz** | 2.589 | 2.586 | 2.582 | 2.574 |
| | **30 Hz** | 1.295 | 1.292 | 1.288 | 1.280 |
| | **20 Hz** *(padrão v0)* | **863** | **860** | **856** | **848** |
| | **15 Hz** | 648 | 645 | 641 | 633 |
| | **10 Hz** | 432 | 429 | 425 | 417 |
| **`ood`** (`20261213-162128` — Warehouse, 1 seg) | **60 Hz** | 2.515 | 2.512 | 2.508 | 2.500 |
| | **30 Hz** | 1.256 | 1.253 | 1.249 | 1.241 |
| | **20 Hz** *(padrão v0)* | **838** | **835** | **831** | **823** |
| | **15 Hz** | 629 | 626 | 622 | 614 |
| | **10 Hz** | 419 | 416 | 412 | 404 |
| **Total ativo (5 sessões, 5 segs)** | **20 Hz** *(padrão v0)* | **9.510** | **9.495** | **9.475** | **9.435** |

---

## 6. Contrato do Dataset e DataLoader PyTorch

- **Amostra (`BCDataset.__getitem__`):** dicionário contendo `"image"` (`[3, H, W]` para `T=1` ou `[T, 3, H, W]` para `T>1`, `float32`), `"target"` (`[4]` na ordem exata `[throttle, yaw, pitch, roll]`, `float32`, sem suavização, `throttle ∈ [0, 1]`, demais em `[-1, 1]`), escalares `"throttle"`, `"yaw"`, `"pitch"`, `"roll"`, e metadados `"session_id"`, `"frame_id"`, `"capture_ns"`, `"pts_ns"`, `"segment_id"`.
- **Reprodutibilidade:** `build_dataloader` usa `torch.Generator().manual_seed(seed)` e `worker_init_fn` determinístico; embaralhamento (`shuffle=True`) é permitido **apenas** em `train` e explicitamente recusado (`ValueError`) em `val`, `test` e `ood`.
- **Compatibilidade multi-worker:** handles `mmap` são abertos sob demanda em cada worker e limpos em `__getstate__`, evitando compartilhamento inseguro de descritores entre processos.

---

## 7. Testes Automatizados e Integridade dos Dados

Executado com `PYTHONPATH=src .venv/bin/python -B -W error::ResourceWarning -m unittest discover -s tests/bc -p 'test_*.py' -v`:

- **13/13 testes aprovados** (zero `ResourceWarning`), cobrindo: validação de config/splits/16:9/sem padding, amostragem por `capture_ns`, janelas causais intrassegmento (incluindo corte artificial entre 2 segmentos), guarda de vazamento de proveniência (`original_mp4_sha256`), exclusão das sessões diagnósticas E03, correspondência exata pixel a pixel contra decodificação independente FFmpeg→PNG→Pillow, normalização estritamente no treino, shapes/ranges/reprodutibilidade multi-worker, rejeição de snapshots corrompidos/adulterados, rejeição por revogação de elegibilidade na fonte, rejeição de sessão inelegível, conflito de lock exclusivo com limpeza de staging/liberação de locks, e consumo real de batches na RTX 4060 com AMP FP16.
- **Integridade do acervo real:** os **215 arquivos** em `data/sessions/` mantiveram `SHA-256` 100% idênticos antes e depois de todas as execuções (`added=0, removed=0, changed=0`).
