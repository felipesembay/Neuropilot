# Contrato Oficial de Inferência — Behavioral Cloning (`MEDIUM-1`)

Este documento formaliza o contrato inequívoco entre treinamento, serialização de checkpoints, avaliação offline e o futuro runtime de inferência da **Etapa 06 — Autonomous Pilot**.

> **Regra de Ouro (Obrigatória):** Após carregar qualquer checkpoint oficial via `load_model_from_checkpoint()`, a chamada pública `model(x)` **SEMPRE retorna comandos na escala FÍSICA calibrada** (`[throttle, yaw, pitch, roll]`, com `throttle ∈ [0, 1]` e `yaw, pitch, roll ∈ [-1, 1]`). **É estritamente proibida qualquer decodificação ou reescala adicional de `throttle` fora de `model(x)`.**

---

## 1. Mecanismo Oficial de Carregamento e Inspeção

Todo consumidor de modelos treinados (avaliação offline, benchmarks e futuro runtime da Etapa 06) **deve** utilizar exclusivamente as APIs oficiais em [`src/neuropilot/bc/training/trainer.py`](../../src/neuropilot/bc/training/trainer.py):

```python
from pathlib import Path
import torch
from neuropilot.bc.training.trainer import (
    get_checkpoint_inference_contract,
    load_model_from_checkpoint,
)
from neuropilot.bc.transforms import RGBNormalizer

model, ckpt = load_model_from_checkpoint(Path("models/behavioral_cloning/.../best.pt"), device="cuda")
contract = get_checkpoint_inference_contract(ckpt)
normalizer = RGBNormalizer.from_dict(ckpt["normalization"])

assert contract["public_output_space"] == "physical"
assert contract["forward_returns_physical"] is True
assert contract["apply_external_throttle_decode"] is False

# `x` já normalizado com `normalizer`, shape (1, 3, 126, 224) para T=1 ou (1, 8, 3, 126, 224) para T=8
with torch.no_grad():
    cmd_phys = model(x)  # shape (1, 4): [throttle in [0,1], yaw/pitch/roll in [-1,1]]
```

---

## 2. Separação entre Representação Interna de Otimização e Saída Pública

As variantes **V5-A** e **V5-B** otimizam a loss com `throttle` codificado em `[-1, 1]` (`u = 2t - 1`), mas **encapsulam a transformação inversa dentro de `CompactCNN.forward()`**. A tabela abaixo distingue explicitamente os dois espaços:

| Família / Variante | `internal_representation` | Espaço Interno (`forward_represented(x)`) | Ativação Interna (`throttle` / demais) | Transformação Inversa Interna (`CompactCNN.forward`) | Saída Pública (`model(x)`) | Decodificação Externa Permitida? |
|---|---|---|---|---|---|---|
| **BC-01 V1 / V2.1 / V3 / V4-A/B/C** | `physical_sigmoid` | `throttle ∈ (0, 1)`, demais `∈ (-1, 1)` | `sigmoid` / `tanh` | Identidade (`decode` = no-op) | **Física:** `T ∈ [0,1]`, `Y/P/R ∈ [-1,1]` | **PROIBIDA** (`False`) |
| **BC-02 ResNet18 / BC-03 MobileNetV3 / BC-04 GRU / BC-05 LSTM** | `physical_sigmoid` | `throttle ∈ (0, 1)`, demais `∈ (-1, 1)` | `sigmoid` / `tanh` | Direta em `forward()` | **Física:** `T ∈ [0,1]`, `Y/P/R ∈ [-1,1]` | **PROIBIDA** (`False`) |
| **BC-01 V5-A** (`bc01_v5a_scale_seed42`) | `normalized_sigmoid` | `throttle ∈ (-1, 1)`, demais `∈ (-1, 1)` | `2*sigmoid(z)-1` / `tanh` | `(u + 1) / 2` executada dentro de `CompactCNN.forward()` | **Física:** `T ∈ [0,1]`, `Y/P/R ∈ [-1,1]` | **PROIBIDA** (`False`) |
| **BC-01 V5-B** (`bc01_v5b_tanh_seed42`) | `normalized_tanh` | `throttle ∈ (-1, 1)`, demais `∈ (-1, 1)` | `tanh(z)` / `tanh` | `(u + 1) / 2` executada dentro de `CompactCNN.forward()` | **Física:** `T ∈ [0,1]`, `Y/P/R ∈ [-1,1]` | **PROIBIDA** (`False`) |

### Por que a dupla conversão é crítica e estritamente proibida
Se um consumidor futuro lesse `output_activations["throttle"] == "tanh"` em um checkpoint `V5-B` e aplicasse erroneamente `(pred[:, 0] + 1) / 2` sobre a saída de `model(x)`:
- um comando físico real de corte de motor `throttle = 0.0` seria corrompido para **`0.50`** (meia potência permanente);
- um comando físico de hover baixo `throttle = 0.2` seria corrompido para **`0.60`**;
- a faixa útil `[0, 1]` ficaria confinada a `[0.5, 1.0]`, impossibilitando pouso ou redução de potência.

Por esse motivo:
1. `CompactCNN.forward(x)` **sempre** retorna `action_representation.decode(self.forward_represented(x))` em escala física.
2. `CompactCNN.forward_represented(x)` é reservado **exclusivamente** ao loop de treinamento e diagnósticos na escala de otimização.
3. Novos checkpoints gravam explicitamente em `inference_config` e `model_config`:
   - `"public_output_space": "physical"`
   - `"forward_returns_physical": true`
   - `"apply_external_throttle_decode": false`
   - `"internal_output_activations": {...}` (distinto da saída pública)
4. `output_activations` é preservado apenas por compatibilidade retroativa com checkpoints legados e reflete a ativação da cabeça interna, **não** exigindo pós-processamento externo.

---

## 3. Compatibilidade com Checkpoints Legados (Sem Alterar Arquivos Existentes)

Os 46 checkpoints `.pt` já produzidos durante a Etapa 05 **não foram modificados** (todos preservam seus SHA-256 originais). Para garantir compatibilidade total:
- `load_checkpoint()` e `load_model_from_checkpoint()` aceitam checkpoints legados (`V1`–`V5`, `BC-02`–`BC-05`) e validam a consistência entre `model_config["action_representation"]` e `action_contract`.
- `get_checkpoint_inference_contract(ckpt)` normaliza metadados tanto de checkpoints legados (`legacy_checkpoint_metadata: true`) quanto de novos checkpoints (`legacy_checkpoint_metadata: false`), retornando sempre o mesmo esquema contratual inequívoco com `public_output_space="physical"`, `forward_returns_physical=True` e `apply_external_throttle_decode=False`.

---

## 4. Contrato de Entrada Visual e Ordem dos Eixos

| Item | Contrato Obrigatório |
|---|---|
| **Ordem dos eixos de saída** | `["throttle", "yaw", "pitch", "roll"]` (índices `0, 1, 2, 3`) |
| **Faixas físicas válidas** | `throttle ∈ [0.0, 1.0]`; `yaw, pitch, roll ∈ [-1.0, 1.0]` |
| **Resolução e aspecto** | `224 × 126` RGB (16:9 exato, sem distorção nem padding; `uint8` convertido para `[0, 1]` float) |
| **Normalização RGB** | Obrigatório ler `ckpt["normalization"]` via `RGBNormalizer.from_dict(...)` (específico de cada snapshot/arquitetura; ex.: ImageNet para `BC-02`/`BC-03`, estatísticas `train`-only do snapshot para `BC-01`/`BC-04`/`BC-05`) |
| **Shape do tensor de entrada** | `T = 1` (`BC-01`, `BC-02`, `BC-03`): `(B, 3, 126, 224)`; `T = 8` (`BC-04`, `BC-05`): `(B, 8, 3, 126, 224)` em ordem estritamente causal `[t-7, ..., t]` @ `20 Hz` |
| **Verificação de finitude** | O runtime da Etapa 06 deverá rejeitar qualquer saída com `NaN`/`Inf` e acionar fallback seguro / devolução de controle humano |

---

## 5. Cobertura de Testes Automatizados

O contrato acima é verificado continuamente em [`tests/bc/test_bc_audit_fixes.py`](../../tests/bc/test_bc_audit_fixes.py) (`TestInferenceContractAndLegacyCheckpoints`) e [`tests/bc/test_bc01_v5.py`](../../tests/bc/test_bc01_v5.py):
- recarga via `load_model_from_checkpoint()` de checkpoints legados intactos (`V3`, `V4-C`, `V5-A`, `V5-B`, `BC-02`–`BC-05`);
- verificação de `get_checkpoint_inference_contract()` (`public_output_space="physical"`, `forward_returns_physical=True`, `apply_external_throttle_decode=False`);
- verificação dos limites físicos `[0, 1]` e `[-1, 1]` e ausência de `NaN`/`Inf`;
- prova de equivalência `model(x) == rep.decode(model.forward_represented(x))` e prova de que uma segunda chamada a `rep.decode(model(x))` corrompe o `throttle`.
