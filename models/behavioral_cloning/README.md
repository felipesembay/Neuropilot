# Modelos — Behavioral Cloning (`models/behavioral_cloning/`)

Armazena exclusivamente pesos e checkpoints gerados por execuções reais de Behavioral Cloning (a partir da etapa E05-I3).

## Convenção de diretórios por execução

```text
models/behavioral_cloning/
└── <experiment_id>/          # BC-00, BC-01, BC-02, BC-03, BC-04, BC-05
    └── <run_id>/             # ex.: 20261215-143000_seed42
        ├── best.pt
        ├── last.pt
        └── model_metadata.json
```

## Identificadores oficiais de experimentos

| ID | Família |
|---|---|
| `BC-00` | Baselines estatísticos (média / mediana) |
| `BC-01` | CNN compacta treinada do zero |
| `BC-02` | ResNet |
| `BC-03` | MobileNet |
| `BC-04` | CNN + GRU |
| `BC-05` | CNN + LSTM |

Cada `run_id` é imutável e nunca deve sobrescrever execuções anteriores. Pesos são ignorados pelo `.gitignore`.
