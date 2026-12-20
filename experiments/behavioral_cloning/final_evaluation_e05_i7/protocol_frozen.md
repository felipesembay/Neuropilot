# Protocolo Congelado — `E05-I7` Avaliação Final Protegida

**Congelado em (UTC):** `2026-12-20T19:48:00Z` (**estritamente antes de qualquer acesso às amostras de `test` ou `ood`**)  
**Commits de referência:** `fd6a793`, `603d27e`  
**Snapshot congelado:** `bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2` (`manifest_digest = 831423ba800279435d8a3ef1dec2aa1ad0662e6175199473308ab9bb8191767d`)

---

## 1. Candidatos Congelados (`seed 42`, exclusivamente `best.pt` pré-selecionados)

| Candidato | Tier Pré-Registrado | Run ID | Arquitetura (`T`) | Melhor Época | `best_val_loss` | Normalização RGB | Rep. Interna | `best.pt` SHA-256 (16 hex) | Config SHA-256 (16 hex) |
|---|---|---|---|---:|---:|---|---|---|---|
| **BC-01 V3** | Prioritário (conservador) | `bc01_v3_full_seed42` | `CompactCNN` (`T=1`) | 1 | 0.094295 | `snapshot_v3_train` | `physical_sigmoid` | `e8b6c0bc5e54cf2c` | `08c10697b1360f7c` |
| **BC-01 V5-B** | Prioritário (eventos) | `bc01_v5b_tanh_seed42` | `CompactCNN` (`T=1`) | 11 | 0.095333 | `snapshot_v3_train` | `normalized_tanh` | `d4658a90b3069d02` | `210db34a29a8eb17` |
| **BC-01 V5-A** | Alternativo | `bc01_v5a_scale_seed42` | `CompactCNN` (`T=1`) | 1 | 0.094698 | `snapshot_v3_train` | `normalized_sigmoid` | `ce5556316afdd8d0` | `73ee44168966689a` |
| **BC-01 V4-C** | Alternativo | `bc01_v4c_combined_seed42` | `CompactCNN` (`T=1`) | 2 | 0.100421 | `snapshot_v3_train` | `physical_sigmoid` | `01955a80f0a72026` | `77d829c75c30ff74` |
| **BC-03 MobileNetV3** | Alternativo | `bc03_mobilenetv3_seed42` | `MobileNetV3SmallBC` (`T=1`) | 1 | 0.093017 | `imagenet_official` | `physical_sigmoid` | `14ae00c8dd023089` | `bc7b51ac97881e77` |

### Baselines `BC-00` Incluídos
- **`BC-00A Neutral`**, **`BC-00B Mean`** e **`BC-00C Median`**: ajustados exclusivamente sobre o split `train` do snapshot `V3`.
- **`BC-00D Persistence` (referência diagnóstica temporal):** ação humana em `t-1` intrassegmento; **não** é um modelo visual operacional equivalente e será explicitamente separado nas tabelas e interpretações.

---

## 2. Populações Protegidas Avaliadas Separadamente

1. **`test` (in-domain protegido):** sessão `20261214-161027`, mapa `Freestyle`, `N = 863` amostras @ `20 Hz`.
2. **`ood` (fora do domínio protegido):** sessão `20261213-162128`, mapa `Warehouse`, `N = 838` amostras @ `20 Hz`.

Os mecanismos padrão de proteção dos holdouts (`enforce_split_access(split, allow_holdout_eval=False)`) permanecem **intactos e inalterados** no código-fonte; a execução única de `E05-I7` utiliza explicitamente a autorização pontual `allow_holdout_eval=True`.

---

## 3. Contrato de Inferência e Métricas Congeladas

- **Carregamento oficial obrigatório:** `load_model_from_checkpoint()` com `get_checkpoint_inference_contract()` validando `public_output_space == "physical"`, `forward_returns_physical == True` e `apply_external_throttle_decode == False`.
- **Proibição de dupla conversão:** nenhuma transformação inversa externa de `throttle` será aplicada após `model(x)`.
- **Pré-processamento:** `RGBNormalizer.from_dict(ckpt["normalization"])` específico de cada checkpoint (incluindo `imagenet_official` para `BC-03 MobileNetV3` e estatísticas `train`-only da `V3` para os quatro modelos `BC-01`).
- **Métricas auditadas (`v2.0`):** `MAE`, `RMSE`, `Bias`, `R²`, `Pearson r`, `Active-MAE`, `Neutral-MAE`, `Active Precision`, `Active Recall`, `Active F1`, `Event F1` (`±150 ms`), `Direction Accuracy` (ativos reais), `False Activation Rate`, `Std Ratio`, `Action Onset Delay`, saturação baixa/alta, distribuição dos comandos (quantis) e análise separada da faixa intermediária de `throttle` (`[0.25, 0.75]`) e transições subida/descida.
- **Limiares congelados:** atividade `|ação - centro| > 0,05` (`throttle` centro `0,5`; `yaw/pitch/roll` centro `0,0`), tolerância primária de eventos `±150 ms`, colapso `Std Ratio < 0,25`.

---

## 4. Regras de Interpretação e Limitações Pré-Registradas

1. Reconhece-se que houve exposição exploratória prévia às características agregadas de `20261214-161027` e `20261213-162128` na `E05-I1` (`dataset_assessment.md`), porém nenhuma dessas sessões foi usada em treinamento, cálculo de normalização, ajuste de hiperparâmetros ou seleção de checkpoints.
2. Nenhum checkpoint será selecionado, ajustado ou descartado retrospectivamente com base nos resultados protegidos.
3. Frames a `20 Hz` são fortemente autocorrelacionados e **não** serão tratados como observações estatisticamente independentes; não serão feitas afirmações de superioridade estatística sem suporte metodológico adequado.
4. Semente única (`42`) e uma única sessão por partição protegida limitam a generalização estatística.
5. Desempenho offline em malha aberta **não comprova capacidade de pilotagem autônoma em malha fechada**.
