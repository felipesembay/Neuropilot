# Relatório Científico — `E05-I7` Avaliação Final Protegida

Este diretório contém os artefatos completos da avaliação final protegida (`E05-I7`). O relatório científico integral está versionado em [`docs/behavioral_cloning/final_evaluation_e05_i7.md`](../../../docs/behavioral_cloning/final_evaluation_e05_i7.md).

## Conteúdo deste Diretório
- `protocol_frozen.json` / `protocol_frozen.md`: protocolo congelado antes de qualquer acesso aos holdouts `test` e `ood`.
- `evaluation_manifest.json`: manifesto completo de proveniência, hashes SHA-256 dos checkpoints, contratos de inferência, normalizações RGB e SHA-256 das predições locais.
- `metrics_consolidated.json`: métricas auditadas `v2.0` completas por partição (`test`, `ood`), modelo e eixo.
- `summary_by_model.csv`: tabela macro consolidada por partição e modelo (distinguindo `BC-00D Persistence` como referência diagnóstica).
- `metrics_by_axis.csv`: métricas completas por partição, modelo e eixo (`throttle`, `yaw`, `pitch`, `roll`).
- `throttle_analysis.csv`: análise dedicada de faixa intermediária (`[0.25, 0.75]`), saturação baixa/alta, quantis e transições de `throttle`.
- `plots/`: 18 gráficos comparativos SVG (`test`, `ood`, distribuições de `throttle` e evolução entre populações).
- `predictions/`: 10 arquivos `*.parquet` com predições individuais mantidos exclusivamente em armazenamento local (ignorados pelo `.gitignore`).
