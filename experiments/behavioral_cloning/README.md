# Experimentos — Behavioral Cloning (`experiments/behavioral_cloning/`)

Armazena registros reproduzíveis, históricos compactos de treinamento, tabelas agregadas, relatórios consolidados e gráficos científicos revisados dos experimentos de Behavioral Cloning (Etapa 05).

## Responsabilidades

1. **Separar artefatos de avaliação de código e pesos:** arquiteturas vivem em `src/neuropilot/bc/models/`, configurações-base em `configs/bc/` e pesos (`.pt`) em `models/behavioral_cloning/` (mantidos localmente, ignorados pelo Git).
2. **Múltiplas execuções sem sobrescrita:** cada execução cria um subdiretório único `<run_id>` diretamente sob `<experiment_id>/`.
3. **Versionamento seletivo:** relatórios consolidados (`.md`), tabelas compactas (`.csv`), manifestos sanitizados, gráficos científicos agregados (`.svg`), a revisão metodológica `overfitting_revision_v2_1/` e os históricos compactos `training_history.csv` são versionados no Git; predições individuais (`predictions.parquet`), JSONs volumosos, logs brutos (`*.log`), grades PNG e gráficos granulares por segmento permanecem apenas na máquina local.

## Layout real dos diretórios

```text
experiments/behavioral_cloning/
├── README.md
├── BC-00/                                  # Baselines estatísticos consolidados (versionado)
├── BC-01/                                  # CompactCNN (V1, V2.1, V3, V4-A/B/C, V5-A/B)
│   ├── <run_id>/                           # ex.: bc01_v3_full_seed42
│   │   ├── training_history.csv            # histórico compacto por época (versionado)
│   │   ├── run_state.json                  # local (ignorado)
│   │   ├── evaluation.json                 # local (ignorado)
│   │   ├── predictions.parquet             # local (ignorado)
│   │   ├── train.log                       # local (ignorado)
│   │   └── plots/                          # local (ignorado)
│   ├── consolidated/                       # consolidação V1 (versionado seletivamente)
│   ├── consolidated_v2_1/                  # consolidação V2.1 (versionado seletivamente)
│   ├── consolidated_v3/                    # consolidação V3 (versionado seletivamente)
│   ├── comparison_v1_vs_v2_1/              # comparativo V1 vs V2.1 (versionado seletivamente)
│   ├── comparison_v1_v2_1_v3/              # comparativo V1/V2.1/V3 (versionado seletivamente)
│   ├── comparison_v3_vs_v4/                # comparativo V3 vs V4 (versionado seletivamente)
│   ├── comparison_v3_vs_v5/                # comparativo V3/V4/V5 (versionado seletivamente)
│   ├── overfitting_revision_v2_1/          # diagnósticos/plots Rev. v2.1 (versionado)
│   ├── v2_1_dataset_analysis/              # análise de expansão V2.1 (versionado)
│   └── v3_dataset_analysis/                # análise de expansão V3 (versionado)
├── BC-02/<run_id>/                         # ResNet18BC (`training_history.csv` versionado)
├── BC-03/<run_id>/                         # MobileNetV3SmallBC (`training_history.csv` versionado)
├── BC-04/<run_id>/                         # CompactCNNGRU T=8 (`training_history.csv` versionado)
├── BC-05/<run_id>/                         # CompactCNNLSTM T=8 (`training_history.csv` versionado)
└── architecture_comparison_metrics_v2/     # comparativo multi-arquitetura consolidado (versionado seletivamente)
```

## Identificadores de experimentos

- `BC-00`: Baselines estatísticos (Neutro, Média, Mediana e Persistência).
- `BC-01`: `CompactCNN` treinada do zero (`V1`, `V2.1`, `V3`, `V4-A/B/C`, `V5-A/B`).
- `BC-02`: `ResNet18BC` (fine-tuning parcial com `avgpool`/GAP).
- `BC-03`: `MobileNetV3SmallBC` (fine-tuning parcial com `avgpool`/GAP).
- `BC-04`: `CompactCNNGRU` (`T=8`, temporal causal).
- `BC-05`: `CompactCNNLSTM` (`T=8`, temporal causal).

Para o catálogo completo das execuções, hashes SHA-256 e limitações científicas, consulte [`docs/behavioral_cloning/experiment_inventory.md`](../../docs/behavioral_cloning/experiment_inventory.md).
