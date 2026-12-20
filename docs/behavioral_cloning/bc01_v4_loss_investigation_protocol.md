# NeuroPilot — E05-I6.1 | Protocolo Científico: Auditoria de Métricas (v2.0) e Activity/Axis-Weighted Behavioral Cloning (`BC-01 V4`)

**Versão:** 1.0  
**Status:** Auditoria de métricas concluída (v2.0), perdas ponderadas `V4-A/B/C` implementadas e testadas; pronto para execução manual dos treinamentos (nenhum treinamento completo executado nesta etapa).  
**Snapshot oficial congelado:** `data/bc_snapshots/bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2`  
**Manifest Digest (SHA-256):** `831423ba800279435d8a3ef1dec2aa1ad0662e6175199473308ab9bb8191767d`

---

## 1. Contexto Experimental e Hipótese Científica

Na investigação de arquiteturas (E05-I5/I6, [`architecture_comparison_v3_metrics_v2.md`](architecture_comparison_v3_metrics_v2.md)), cinco famílias foram avaliadas sobre os mesmos `595` targets alinhados da validação `i5_c_controlled`:

| Arquitetura | Seeds | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Active F1 (v2, 4/4) | Pitch+Roll Act F1 | Macro Event F1 ±150ms (4/4) | Colapso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC-01 CompactCNN` | 3 | 0,1303±0,0053 | 0,2351±0,0033 | 0,2892±0,0024 | 0,320±0,075 | 0,069±0,063 | 0,145±0,084 | 7/12 |
| `BC-01 CompactCNN` (s42) | 1 | 0,1244 | 0,2316 | 0,2876 | 0,234 | 0,000 | 0,067 | 3/4 |
| `BC-02 ResNet18` (s42) | 1 | 0,1284 | 0,2352 | 0,3099 | 0,259 | 0,000 | 0,086 | 2/4 |
| `BC-03 MobileNetV3-Small` (s42) | 1 | 0,1218 | 0,2291 | 0,2992 | 0,241 | 0,000 | 0,093 | 2/4 |
| `BC-04 CompactCNN+GRU` (s42) | 1 | 0,1325 | 0,2378 | 0,2923 | 0,334 | 0,016 | 0,132 | 2/4 |
| `BC-05 CompactCNN+LSTM` (s42) | 1 | 0,1339 | 0,2406 | 0,2997 | 0,323 | 0,099 | 0,060 | 2/4 |

- **Observação empírica:** todas as cinco arquiteturas mantêm baixa variabilidade e alto erro ativo em `pitch` e `roll`, apesar de grandes diferenças de capacidade visual (`ResNet18`, `MobileNetV3`) e contexto temporal (`GRU`, `LSTM`, `T=8`).
- **Hipótese científica investigada (ainda NÃO comprovada):** sob a função de perda convencional `SmoothL1` não ponderada com pesos iguais `[1,1,1,1]`, a predominância natural de momentos neutros em `pitch` (`81,1%` neutros) e `roll` (`85,3%` neutros) no treino V3 incentiva previsões conservadoras próximas de zero (colapso de variabilidade).
- **Variável experimental isolada na E05-I6.1:** exclusivamente a **função de perda** sobre a mesma `BC-01 CompactCNN` original (`879.844` parâmetros, `T=1`, `224×126`, `20 Hz`, `seed=42`, inicialização do zero, snapshot V3 intacto).

---

## 2. Preservação da Pilotagem Natural (Diretriz Obrigatória)

As demonstrações humanas refletem pilotagem real de voo FPV: `throttle` atua continuamente (`63,1%` fora da faixa estatística `0,5 ± 0,05`), `yaw` em `47,8%`, enquanto `pitch` (`18,9%`) e `roll` (`14,7%`) ocorrem em momentos específicos conforme intenção e dinâmica.

- **Proibições preservadas:** nenhum *oversampling*, *undersampling*, geração sintética, remoção automática de trechos estáveis ou alteração dos targets humanos.
- **Objetivo real:** melhorar detecção temporal, direção, intensidade e duração dos comandos ativos **sem** destruir os períodos naturalmente neutros nem inflar falsas ativações (`FAR`). A ponderação atua exclusivamente no gradiente da função de perda, preservando intacta a distribuição empírica do dataset.

---

## 3. Auditoria de Métricas (Fase A — v1.0 → v2.0)

Foram corrigidas três inconsistências reais identificadas na auditoria de `architecture_comparison_v3.md`:

1. **`Active F1` ([`activity_metrics.py`](../../src/neuropilot/bc/evaluation/activity_metrics.py)):**
   - *Causa na v1.0:* quando um modelo colapsava prevendo zero frames ativos (`TP=0, FP=0, FN>0`), `precision` era `None` e a fórmula `2*P*R/(P+R)` propagava `None` (`N/A`) para `Active F1`. O macro descartava eixos `None`, inflando artificialmente o `Macro Active F1` de modelos colapsados (ex.: `BC-02` aparecia com `0,519` em 2 eixos em vez de `0,259` em 4 eixos; `BC-00C` aparecia com `0,840` em vez de `0,210`).
   - *Correção v2.0:* fórmula direta `F1 = 2*TP / (2*TP + FP + FN)`. `F1 = 0.0` sempre que `TP = 0` e `(FN > 0 ou FP > 0)`; `F1 = None` somente quando `TP = FP = FN = 0`. `Precision` permanece `None` quando `TP+FP=0` e `Recall` quando `TP+FN=0`, sem contaminar `F1`. Macros reportam `n_axes`, `axes_included`, `axes_excluded` e política de indefinição.
2. **`Event F1` ([`event_metrics.py`](../../src/neuropilot/bc/evaluation/event_metrics.py)):**
   - *Causa na v1.0:* mesma propagação de `precision = None` quando `n_pred = 0` e `n_true > 0`.
   - *Correção v2.0:* `Event F1 = 2*matched / (2*matched + spurious + missed)`, mantendo associação 1-para-1 intrassegmento sem cruzar sessões, cortes ou lacunas.
3. **`Action Onset Delay` ([`event_metrics.py`](../../src/neuropilot/bc/evaluation/event_metrics.py)):**
   - *Causa na v1.0:* a associação usava sobreposição de intervalos inteiros (`p.start <= g.end + 150ms` e `p.end >= g.start - 150ms`) sob o rótulo `±150 ms`, permitindo parear episódios longos (especialmente `throttle`) com atrasos reais de início de `-600 ms`, `-621,4 ms` e `+230 ms`.
   - *Correção v2.0:* modo primário `onset_tolerance` exige estritamente `|p.start_ns - g.start_ns| <= 150 ms` (mesma direção e segmento), garantindo matematicamente sem clipping artificial que todo par associado respeite `[-150, +150] ms`. O pareamento por sobreposição foi isolado em bloco diagnóstico separado (`interval_overlap_diagnostic`).

O relatório histórico recalculado sem retreinamento encontra-se em [`architecture_comparison_v3_metrics_v2.md`](architecture_comparison_v3_metrics_v2.md), preservando intacto [`architecture_comparison_v3.md`](architecture_comparison_v3.md).

---

## 4. Formulação Matemática da Loss Ponderada (Fase B)

Para cada amostra `i` e eixo `j ∈ {throttle, yaw, pitch, roll}`, utilizando `SmoothL1(ŷ_ij, y_ij; β = 0,10)` com `reduction="none"`:

$$\mathcal{L}_{\text{weighted}} = \frac{\sum_{i,j} w_j \, a_{ij} \, \text{SmoothL1}(\hat{y}_{ij}, y_{ij};\, \beta=0{,}10)}{\sum_{i,j} w_j \, a_{ij}}$$

- `w_j > 0`: peso fixo do eixo `j`;
- `a_ij > 0`: multiplicador determinado **exclusivamente pelo target humano `y_ij`** (nunca pela previsão `ŷ_ij`):
  - `a_ij = active_weight` se `|y_ij - c_j| > 0,05`;
  - `a_ij = neutral_weight` caso contrário;
  - `c = [0,5, 0,0, 0,0, 0,0]`, onde `0,5` para `throttle` é uma convenção estatística de referência e **não** representa hover nem ausência física de potência.
- **Propriedades garantidas e testadas:**
  - Pesos negativos, nulos, `NaN`, `Inf` ou booleanos são rejeitados em validação;
  - Batches 100% neutros mantêm denominador estritamente positivo (`sum(W) > 0`);
  - Diferenciável em relação a `ŷ_ij` e compatível com `AMP FP16`;
  - Com `w_j = 1,0` e `active_weight = neutral_weight = 1,0`, reproduz exatamente a `SmoothL1` original (`|Δ| < 1e-6` em FP32, valores e gradientes idênticos).

---

## 5. Configurações Experimentais (`BC-01 V4-A / V4-B / V4-C`) e Participação Efetiva dos Pesos

Todas preservam integralmente `CompactCNN` (`879.844` params), snapshot V3 (`36.629` treino / `602` val), `seed=42`, `batch_size=64`, `AdamW(lr=3e-4, wd=1e-4)`, `SmoothL1(beta=0,10)`, `ReduceLROnPlateau(0,5, patience=5)`, `epochs=100`, `early_stopping=15`, `AMP FP16` e inicialização do zero.

**Participação analítica exata dos pesos no treino V3 real (`N = 36.629`):**

| Variante | Config JSON | Pesos `(T,Y,P,R)` | Mult. Act/Neut | Peso Médio | Ativo / Neutro (%) | Share Throttle | Share Yaw | Share Pitch | Share Roll |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `V3` (controle) | `bc01_v3_full_seed42.json` | `[1,1,1,1]` | `1,0 / 1,0` | 1,000 | 36,1% / 63,9% | 25,00% | 25,00% | 25,00% | 25,00% |
| `V4-A` (Activity) | `bc01_v4a_activity_seed42.json` | `[1,1,1,1]` | `3,0 / 1,0` | 1,722 | 62,9% / 37,1% | 32,83% | 28,38% | 20,00% | 18,78% |
| `V4-B` (Axis) | `bc01_v4b_axis_seed42.json` | `[1,1,2,2]` | `1,0 / 1,0` | 1,500 | 29,7% / 70,3% | 16,67% | 16,67% | 33,33% | 33,33% |
| `V4-C` (Combined) | `bc01_v4c_combined_seed42.json` | `[1,1,2,2]` | `3,0 / 1,0` | 2,390 | 55,9% / 44,1% | 23,66% | 20,45% | 28,83% | 27,07% |

> **Análise crítica (participação dos pesos vs erro realizado):** Na `V4-A`, como `throttle` (`63,1%`) e `yaw` (`47,8%`) são ativos com muito mais frequência do que `pitch` (`18,9%`) e `roll` (`14,7%`), multiplicar ativos por `3×` com pesos de eixo iguais **reduz** a fração total de peso de `pitch` (`20,00%`) e `roll` (`18,78%`), embora dobre sua participação interna de frames ativos (`41,1%` e `34,1%`). Na `V4-B`, `pitch` e `roll` sobem para `33,33%` cada, mas `85,3%` do peso de `roll` continua em frames neutros. A `V4-C` combina ambos, equilibrando a participação entre os quatro eixos (`23,7% / 20,5% / 28,8% / 27,1%`) e elevando o peso total em frames ativos para `55,9%`. Durante o treino, `loss_contributions.json` registra separadamente a participação realizada no erro por eixo e grupo ativo/neutro.

---

## 6. Política de Seleção de Checkpoints e Possível Conflito Otimização vs Seleção

- **Otimização (`backward`):** utiliza exclusivamente `train_weighted_loss`.
- **Seleção oficial (`best.pt`), `ReduceLROnPlateau` e `early_stopping`:** utilizam estritamente **`val_unweighted_loss`** (idêntica à `val_loss` da V3), garantindo comparabilidade direta com `BC-01 V3`.
- **Checkpoints diagnósticos adicionais (explicitamente marcados `diagnostic_only=True, auto_selected=False`):**
  - `diagnostic_best_weighted_loss.pt`: menor `val_weighted_loss`;
  - `diagnostic_best_active_mae.pt`: menor `val_active_mae`.
- **Conflito metodológico documentado:** uma política que melhora fortemente `Active-MAE`, `Active F1` e `Event F1` em `pitch`/`roll` sob loss ponderada pode apresentar leve aumento de erro em frames neutros, fazendo `val_unweighted_loss` estacionar ou subir antes que a melhora em movimentos ativos atinja o ótimo. Os checkpoints diagnósticos permitem auditar esse fenômeno posteriormente sem alterar silenciosamente o critério histórico de `best.pt`.
- **Proibição de comparação direta de losses ponderadas:** nunca comparar valores numéricos de `weighted_loss` entre `V3`, `V4-A`, `V4-B` e `V4-C`, pois cada variante possui denominador e ponderação distintos; toda comparação usa exclusivamente métricas **não ponderadas** (v2.0).

---

## 7. Critérios de Avaliação, Limitações e Fatores de Confusão

- **Critérios de sucesso combinado:** redução de `Active-MAE` em `pitch` e `roll`, melhora de `Active F1`, `Event F1 (±150 ms)` e `Direction Accuracy`, redução do colapso (`Std Ratio`), preservação de `throttle`/`yaw` e controle de ativações espúrias (`FAR`) em trechos neutros.
- **Resultado insuficiente:** aumento de variabilidade ou frequência de atividade sem ganho em direção, intensidade e timing será classificado como insuficiente.
- **Limitações e fatores de confusão:**
  - Experimento piloto com `seed=42` única antes de eventual replicação multi-semente;
  - Validação histórica `i5_c_controlled` curta (`N=602` / `N=595`), autocorrelacionada a `20 Hz` (impede testes estatísticos assumindo independência);
  - Diferença entre objetivo otimizado (ponderado) e critério de early stopping/seleção (não ponderado);
  - Pesos nominais (`3,0` e `2,0`) são hipóteses iniciais não otimizadas;
  - Métricas offline não comprovam pilotagem autônoma em loop fechado no simulador FPV.

---

## 8. Resultados dos Smoke Tests Reais (RTX 4060, AMP FP16, Poucos Batches)

| Variante | Status | Train Weighted | Train Unweighted | Val Unweighted (`best.pt`) | Val Weighted (diag.) | Val Active-MAE | Val Neutral-MAE | VRAM Aloc./Res. (MiB) | RAM RSS (MiB) | Participação Real no Erro (`T/Y/P/R`, 4 batches) | Erro em Ativos (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `V4-A` | `completed` | 0,2257 | 0,1373 | 0,1088 | 0,1942 | 0,3620 | 0,0121 | 230,4 / 376,0 | 1.973,8 | 38,0% / 31,4% / 15,2% / 15,4% | 94,9% |
| `V4-B` | `completed` | 0,1253 | 0,1394 | 0,1090 | 0,1015 | 0,3626 | 0,0106 | 229,7 / 368,0 | 1.983,5 | 25,8% / 22,5% / 23,7% / 28,0% | 82,3% |
| `V4-C` | `completed` | 0,2137 | 0,1391 | 0,1088 | 0,1903 | 0,3618 | 0,0119 | 229,7 / 368,0 | 1.991,1 | 29,1% / 23,9% / 23,3% / 23,6% | 92,9% |

*(Executados sobre o snapshot V3 real com `batch_size=64`, `AMP FP16`, 4 batches de treino + 2 de validação em diretório temporário descartado; nenhum checkpoint experimental gravado em `models/behavioral_cloning/BC-01/`.)*

---

## 9. Comandos Manuais de Treinamento e Avaliação

Todos os comandos completos encontram-se na **Seção K** de [`training.txt`](../../training.txt) (utilizando exclusivamente `.venv/bin/python`).

---

## 10. Trabalhos Futuros (Registrados, Não Implementados Agora)

- Aplicação da loss ponderada à `MobileNetV3-Small` (`BC-03`);
- Aplicação da loss ponderada à `CompactCNN+LSTM` (`BC-05`) / `CompactCNN+GRU` (`BC-04`);
- Multi-Task Learning (cabeças separadas para ativação, direção e intensidade);
- Modelos condicionados ao histórico de ações anteriores;
- Human-in-the-loop / DAgger (Etapa 07, somente após teste em loop fechado);
- Reinforcement Learning (Etapa 08, somente após comprovação de observação, ação, recompensa, término e reset confiáveis no simulador).
