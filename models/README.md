# NeuroPilot — Pesos e Checkpoints de Modelos

Este diretório armazena exclusivamente **artefatos binários de modelos treinados** (pesos, checkpoints e exportações para inferência), separados do código-fonte (`src/neuropilot/bc/models/`) e das métricas/relatórios (`experiments/`).

## Estrutura

- [`behavioral_cloning/`](behavioral_cloning/README.md): checkpoints de políticas supervisionadas (`BC-00` a `BC-05`), organizados por `<experiment_id>/<run_id>/`.
- [`reinforcement_learning/`](reinforcement_learning/README.md): reservado para etapas futuras (E08+), após aprovação dos gates anteriores.

## Política de versionamento

Pesos e checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.onnx`) são **ignorados pelo Git** (`.gitignore`). Somente este `README.md` e os `README.md` das subpastas são versionados.
