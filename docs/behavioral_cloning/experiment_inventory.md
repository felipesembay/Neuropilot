# Inventário Científico dos Experimentos — Etapa 05 (Behavioral Cloning)

Este inventário cataloga todas as execuções de treinamento e avaliação offline conduzidas durante a investigação experimental de Behavioral Cloning (Etapa 05), distinguindo explicitamente os artefatos **versionados no repositório Git** daqueles **mantidos exclusivamente em armazenamento local**.

> **Nota sobre reprodutibilidade científica:** a publicação do código-fonte, configurações, scripts, históricos compactos e relatórios consolidados garante transparência metodológica e auditabilidade completa da implementação, **mas por si só não permite reprodução bit-a-bit nem integral dos modelos treinados sem acesso aos datasets de voo originais (`data/sessions/`, `data/bc_snapshots/`) e aos pesos dos checkpoints (`models/behavioral_cloning/`) mantidos localmente**.

---

## 1. Snapshots Congelados (Mantidos Localmente)

Todos os snapshots respeitam split estrito por sessão (sem compartilhamento de origem de vídeo entre splits) e mantêm os holdouts `test` (`20261214-161027`) e `ood` (`20261213-162128`) bloqueados até `E05-I7`.

| Versão | Snapshot ID | Digest Canônico (`manifest_digest`) | Amostras `train` | Amostras `val` (`i5_c_controlled`) | Localização Local |
|---|---|---|---:|---:|---|
| **V0 / V1** | `bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249` | `3404fa0eac47d2c8...` | 7.207 | 602 | `data/bc_snapshots/bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249/` |
| **V2.1** | `bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f` | `15f1866ae3db43b9...` | 13.210 | 602 | `data/bc_snapshots/bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f/` |
| **V3** | `bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2` | `831423ba800279435d8a3ef1dec2aa1ad0662e6175199473308ab9bb8191767d` | 36.629 | 602 (`T=1`) / 595 (`T=8`) | `data/bc_snapshots/bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2/` |

Sessões complementares independentes (exclusivas de avaliação da V5, mantidas localmente em `data/sessions/`):
- `val_takeoff_landing_01`: `10.810` frames elegíveis @ `60 Hz` (`3.604` @ `20 Hz`), MP4 SHA-256 `aa8d4dcb56697a53d54e1e077cb7afeb5ba21b60e7cb7a3174a911e0762833d4`.
- `val_obstacles_01`: `10.808` frames elegíveis @ `60 Hz` (`3.603` @ `20 Hz`), MP4 SHA-256 `260b2f4ee97d6edcd8a4536f5ade9f331d2b15000ced91492c48ac6f060558d7`.

---

## 2. Catálogo Completo de Execuções (`BC-00` e 20 Execuções `BC-01..BC-05`)

Métricas principais abaixo correspondem à validação histórica (`i5_c_controlled`, `N = 602` para `T=1`; `N = 595` para `T=8`). Para métricas na população complementar independente (`N = 7.207`), ver [`bc01_v5_results.md`](bc01_v5_results.md).

| Exp | Run ID | Arquitetura (`T`) | Dataset | Digest (16 hex) | Seed | Config Relativa | Best Ep | `best_val_loss` | Macro MAE | Macro RMSE | Active-MAE | `best.pt` SHA-256 (16 hex) | Status | Limitações Principais |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `BC-00` | `baselines_v0..v3` | Estatísticos (`Neutral/Mean/Median/Persist`) | V0 / V2.1 / V3 | `3404..` / `15f1..` / `8314..` | — | `configs/bc/experiment_v*.json` | — | — | — | — | — | — | `completed` | Referência não visual; persistência exige `t-1` real |
| `BC-01` | `bc01_overfit_sanity_s42` | `CompactCNN` (`T=1`) | V0 | `3404fa0eac47d2c8` | 42 | `configs/bc/bc01_overfit_sanity.json` | 51 | 0.000743 | — | — | — | `bbab71937e3d943b` | `completed` (`promotable=false`) | Sanidade de memorização em subconjunto pequeno; não promovível |
| `BC-01` | `bc01_v1_full_seed42` | `CompactCNN` (`T=1`) | V0/V1 | `3404fa0eac47d2c8` | 42 | `configs/bc/bc01_v1_full_seed42.json` | 1 | 0.103575 | 0.1351 | 0.2321 | 0.3005 | `a5a7ea9b3112dae6` | `completed` | Dataset inicial pequeno (`7.2k`), forte colapso de amplitude |
| `BC-01` | `bc01_v1_full_seed123` | `CompactCNN` (`T=1`) | V0/V1 | `3404fa0eac47d2c8` | 123 | `configs/bc/bc01_v1_full_seed123.json` | 1 | 0.099765 | 0.1325 | 0.2320 | 0.2905 | `075755128af636f7` | `completed` | Dataset inicial pequeno (`7.2k`), forte colapso de amplitude |
| `BC-01` | `bc01_v1_full_seed2026` | `CompactCNN` (`T=1`) | V0/V1 | `3404fa0eac47d2c8` | 2026 | `configs/bc/bc01_v1_full_seed2026.json` | 1 | 0.103331 | 0.1365 | 0.2310 | 0.2933 | `0d21dd619d227d54` | `completed` | Dataset inicial pequeno (`7.2k`), forte colapso de amplitude |
| `BC-01` | `bc01_v1a_ablation_seed42` | `CompactCNN` (`T=1`) | V0/V1 | `3404fa0eac47d2c8` | 42 | `configs/bc/bc01_v1a_ablation_seed42.json` | 2 | 0.102712 | 0.1351 | 0.2316 | 0.3056 | `fbd4f02545de8010` | `completed` | Ablação `no_i5_d_freeflight`, semente única |
| `BC-01` | `bc01_v2_1_full_seed42` | `CompactCNN` (`T=1`) | V2.1 | `15f1866ae3db43b9` | 42 | `configs/bc/bc01_v2_1_full_seed42.json` | 1 | 0.107346 | 0.1377 | 0.2361 | 0.3107 | `cae21fce70d021f0` | `completed` | Resultado negativo de expansão pouco diversa (`13.2k`) |
| `BC-01` | `bc01_v2_1_full_seed123` | `CompactCNN` (`T=1`) | V2.1 | `15f1866ae3db43b9` | 123 | `configs/bc/bc01_v2_1_full_seed123.json` | 1 | 0.110430 | 0.1418 | 0.2406 | 0.3182 | `f593d878a53b4a52` | `completed` | Resultado negativo de expansão pouco diversa (`13.2k`) |
| `BC-01` | `bc01_v2_1_full_seed2026` | `CompactCNN` (`T=1`) | V2.1 | `15f1866ae3db43b9` | 2026 | `configs/bc/bc01_v2_1_full_seed2026.json` | 3 | 0.105887 | 0.1370 | 0.2391 | 0.3076 | `e5bdd81818bc2561` | `completed` | Resultado negativo de expansão pouco diversa (`13.2k`) |
| `BC-01` | `bc01_v3_full_seed42` | `CompactCNN` (`T=1`) | V3 | `831423ba80027943` | 42 | `configs/bc/bc01_v3_full_seed42.json` | 1 | 0.094295 | 0.1239 | 0.2309 | 0.2880 | `e8b6c0bc5e54cf2c` | `completed` | **Candidato prioritário (conservador)**; colapso `3/4` eixos, baixo `Event F1` |
| `BC-01` | `bc01_v3_full_seed123` | `CompactCNN` (`T=1`) | V3 | `831423ba80027943` | 123 | `configs/bc/bc01_v3_full_seed123.json` | 6 | 0.101423 | 0.1340 | 0.2371 | 0.2921 | `368801cbf7cb544e` | `completed` | Dispersão entre seeds (`best_epoch=6`), colapso `2/4` |
| `BC-01` | `bc01_v3_full_seed2026` | `CompactCNN` (`T=1`) | V3 | `831423ba80027943` | 2026 | `configs/bc/bc01_v3_full_seed2026.json` | 5 | 0.099278 | 0.1307 | 0.2346 | 0.2882 | `549c2b2f13da299a` | `completed` | Dispersão entre seeds (`best_epoch=5`), colapso `2/4` |
| `BC-01` | `bc01_v4a_activity_seed42` | `CompactCNN` (`T=1`) | V3 | `831423ba80027943` | 42 | `configs/bc/bc01_v4a_activity_seed42.json` | 2 | 0.099398 | 0.1308 | 0.2389 | 0.2685 | `7b00a0065a69aec3` | `completed` | Semente única; saturação de `throttle` e `FAR` elevados; overfitting revisado `v2.1` |
| `BC-01` | `bc01_v4b_axis_seed42` | `CompactCNN` (`T=1`) | V3 | `831423ba80027943` | 42 | `configs/bc/bc01_v4b_axis_seed42.json` | 1 | 0.096560 | 0.1270 | 0.2320 | 0.2917 | `fbf4550093f295b4` | `completed` | Semente única; efeito marginal; colapso `3/4`; overfitting revisado `v2.1` |
| `BC-01` | `bc01_v4c_combined_seed42` | `CompactCNN` (`T=1`) | V3 | `831423ba80027943` | 42 | `configs/bc/bc01_v4c_combined_seed42.json` | 2 | 0.100421 | 0.1337 | 0.2365 | 0.2616 | `01955a80f0a72026` | `completed` | **Candidato alternativo**; alta saturação `throttle` (`40.1%` obst.) e `FAR` (`0.514`); semente única |
| `BC-01` | `bc01_v5a_scale_seed42` | `CompactCNN` (`T=1`, norm. sigmoid) | V3 | `831423ba80027943` | 42 | `configs/bc/bc01_v5a_scale_seed42.json` | 1 | 0.094698 | 0.1241 | 0.2307 | 0.2929 | `ce5556316afdd8d0` | `completed` | **Candidato alternativo**; semente única; `beta_eff=0.05`; colapso `3/4` |
| `BC-01` | `bc01_v5b_tanh_seed42` | `CompactCNN` (`T=1`, norm. tanh) | V3 | `831423ba80027943` | 42 | `configs/bc/bc01_v5b_tanh_seed42.json` | 11 | 0.095333 | 0.1250 | 0.2335 | 0.2804 | `d4658a90b3069d02` | `completed` | **Candidato prioritário (expressivo/eventos)**; semente única; overfitting `v2.1` `2.05×` (`ep 11`); `yaw R²=-0.333` |
| `BC-02` | `bc02_resnet18_seed42` | `ResNet18BC` (`T=1`, GAP) | V3 | `831423ba80027943` | 42 | `configs/bc/bc02_resnet18_seed42.json` | 1 | 0.097753 | 0.1277 | 0.2344 | 0.3101 | `386750d54d8945fc` | `completed` | Resultado negativo; semente única; usa GAP (`MEDIUM-3`); sem benchmark de inferência (`MEDIUM-4`) |
| `BC-03` | `bc03_mobilenetv3_seed42` | `MobileNetV3SmallBC` (`T=1`, GAP) | V3 | `831423ba80027943` | 42 | `configs/bc/bc03_mobilenetv3_seed42.json` | 1 | 0.093017 | 0.1212 | 0.2285 | 0.2995 | `14ae00c8dd023089` | `completed` | **Candidato alternativo**; semente única; usa GAP (`MEDIUM-3`); sem benchmark de inferência (`MEDIUM-4`) |
| `BC-04` | `bc04_gru_t8_seed42` | `CompactCNNGRU` (`T=8`) | V3 | `831423ba80027943` | 42 | `configs/bc/bc04_gru_t8_seed42.json` | 2 | 0.100680 | 0.1325 | 0.2378 | 0.2923 | `45c57d6fd6296f6e` | `completed` | Resultado negativo; semente única; benchmark de inferência executado (`2.22 ms` E2E P95) |
| `BC-05` | `bc05_lstm_t8_seed42` | `CompactCNNLSTM` (`T=8`) | V3 | `831423ba80027943` | 42 | `configs/bc/bc05_lstm_t8_seed42.json` | 1 | 0.102268 | 0.1339 | 0.2406 | 0.2997 | `539238b1ce2100d4` | `completed` | Resultado negativo; semente única; sem benchmark de inferência (`MEDIUM-4`) |

### Hashes SHA-256 Integrais dos Checkpoints `best.pt` (20 execuções)

<details>
<summary>Expandir tabela completa de SHA-256 (64 hex) para rastreabilidade local</summary>

| Run ID | `best.pt` SHA-256 (64 hex) |
|---|---|
| `bc01_overfit_sanity_s42` | `bbab71937e3d943b480831b1a3468b642ea98587fe90e346370845843a7843c7` |
| `bc01_v1_full_seed42` | `a5a7ea9b3112dae64455b18b63c55e5dcff324ed11a604db3eafb7ebdc4d8d02` |
| `bc01_v1_full_seed123` | `075755128af636f73e573d8de04ae0484617bbc3c2dc5142e43b7cb4c4929fd3` |
| `bc01_v1_full_seed2026` | `0d21dd619d227d5490f5b9a8b412b043b68b3e9cdce43964f6ca741108efab84` |
| `bc01_v1a_ablation_seed42` | `fbd4f02545de80104e72a561221d63b8f899894d16396eb856ea184a7ca3d94c` |
| `bc01_v2_1_full_seed42` | `cae21fce70d021f0f20db005b188d73c33d3b0c34ebee3a146bd462aa47dc60e` |
| `bc01_v2_1_full_seed123` | `f593d878a53b4a523f14e5d58984cc3611d083372d62290b317e134279123def` |
| `bc01_v2_1_full_seed2026` | `e5bdd81818bc2561012d630689bd8e3f34d8783021fcfe7ea1c71240ee0f512f` |
| `bc01_v3_full_seed42` | `e8b6c0bc5e54cf2c082813d928fc55bed85b16343e578c8c596af4e0ae5cbc70` |
| `bc01_v3_full_seed123` | `368801cbf7cb544e8638ee835b59d7ab388f9a255a9770f7bab17e65d3bd29fe` |
| `bc01_v3_full_seed2026` | `549c2b2f13da299adeb2935a211f3c80dae0ccb7ed77e98965f878b79e73e04f` |
| `bc01_v4a_activity_seed42` | `7b00a0065a69aec36d81edc25e6421cea654a8c2e67949f2e76d719a828ac8b6` |
| `bc01_v4b_axis_seed42` | `fbf4550093f295b4e4ca66411f8b5c95a3d975fdbcd6c63ee01e6f3de5a98761` |
| `bc01_v4c_combined_seed42` | `01955a80f0a720262f4ada5812b83f1370ef01e6544ae086dc1013a18057bc80` |
| `bc01_v5a_scale_seed42` | `ce5556316afdd8d06de7dc371232b21666be3a7b6bce217b215c1da2a4db8b83` |
| `bc01_v5b_tanh_seed42` | `d4658a90b3069d02860499df6e4a3a3ec179165f4ec3ae02656b6868475e84e1` |
| `bc02_resnet18_seed42` | `386750d54d8945fc276a05d0da768f385a37b4a082de5ef581ffb5a06a0eda08` |
| `bc03_mobilenetv3_seed42` | `14ae00c8dd023089bba7efbfd2f8bfd25fd0061191b04304ffe926310bc22757` |
| `bc04_gru_t8_seed42` | `45c57d6fd6296f6e9ee4afe6a9a1577387b6232b0c2a4b5c907fb1033e70f396` |
| `bc05_lstm_t8_seed42` | `539238b1ce2100d43b21ed9eccd82b706831b5f92c03678a96c816b58e2baf1e` |

</details>

---

## 3. Separação entre Artefatos Publicados no Git vs Mantidos Localmente

### 3.1 Publicados no Repositório Git (Versionamento Seletivo)
- **Código-fonte, scripts, testes e dependências:** `src/neuropilot/bc/`, `scripts/*bc*`, `tests/bc/`, `configs/bc/`, `requirements-bc.txt`.
- **Arquivos operacionais sanitizados:** `gravar.txt`, `training.txt`.
- **Documentação e protocolos científicos:** `docs/behavioral_cloning/*.md`, `ROADMAP.md`, `README.md`, `experiments/behavioral_cloning/README.md`.
- **Evidências científicas consolidadas e compactas:**
  - `experiments/behavioral_cloning/BC-00/` (baselines estatísticos consolidados);
  - `experiments/behavioral_cloning/BC-01/consolidated*/`, `comparison_v1_vs_v2_1/`, `comparison_v1_v2_1_v3/`, `comparison_v3_vs_v4/`, `comparison_v3_vs_v5/` (relatórios `.md`, tabelas `.csv`, gráficos agregados selecionados `.svg` e manifestos compactos);
  - `experiments/behavioral_cloning/BC-01/v2_1_dataset_analysis/` e `v3_dataset_analysis/`;
  - `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/` (reprocessamento metodológico `v2.1` + 12 SVGs com escalas separadas);
  - `experiments/behavioral_cloning/architecture_comparison_metrics_v2/` (comparativo multi-arquitetura consolidado);
  - `experiments/behavioral_cloning/BC-*/bc*/training_history.csv` (20 históricos compactos de treinamento por época, ~2–4 KiB cada, sem caminhos absolutos).

### 3.2 Mantidos Exclusivamente Localmente (Ignorados via `.gitignore`, Nunca Excluídos)
- **Datasets e vídeos:** `data/sessions/`, `data/bc_snapshots/` (~GBs de MP4, Parquets e frames JPEG).
- **Pesos e checkpoints:** `models/behavioral_cloning/` (46 arquivos `.pt` incluindo `best.pt`, `last.pt` e checkpoints diagnósticos, além de `model_config.json`, `metrics.json` e `run_state.json` por execução).
- **Artefatos brutos por execução:** `experiments/behavioral_cloning/BC-*/bc*/` (`predictions.parquet`, `evaluation.json`, `train.log`, `loss_contributions.json`, `worst_val_errors_grid.png`, gráficos individuais por seed/segmento).
- **Artefatos volumosos ou redundantes de comparação:** `comparison.json` (~1,7 MiB), `v3_vs_v4_comparison.json`, `architecture_comparison.json`, gráficos granulares `*_seg*.svg` / `*_distribution.svg`, relatórios `.txt` duplicados de `.md`, logs de regressão (`*.log`), e diretório histórico preliminar `architecture_comparison_v3/`.

---

## 4. Dívidas Técnicas Conhecidas (Registradas na Auditoria)

1. **`DeprecationWarning` de `os.fork()` em processos multithread (Python 3.12):** observado durante execução de `DataLoader` com `num_workers > 0` em `tests/bc/test_bc_pipeline.py` (`multiprocessing/popen_fork.py`) e em testes de falha do Explorer (`tests/explorer/test_edit*.py`). Registrado como dívida técnica — migração para `multiprocessing_context="spawn"` requer validação dedicada de serialização e desempenho em workers e não foi aplicada nesta entrega para evitar regressões fora de escopo.
2. **Benchmarks de inferência ausentes (`MEDIUM-4`):** medidos apenas para `BC-01` (`1.98 ms` E2E P95) e `BC-04` (`2.22 ms` E2E P95); ausentes para `BC-02`, `BC-03` e `BC-05`.
3. **Avaliação final protegida (`E05-I7`) pendente:** os splits `test` (`20261214-161027`) e `ood` (`20261213-162128`) permanecem intactos e não acessados até autorização explícita para `E05-I7`.
