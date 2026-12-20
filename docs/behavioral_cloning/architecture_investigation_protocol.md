# NeuroPilot — E05-I5/I6 | Protocolo Científico de Investigação de Arquiteturas Visuais e Temporais para Behavioral Cloning

**Versão:** 1.0  
**Status:** Protocolo implementado e pronto para execução manual dos treinamentos pelo pesquisador responsável (nenhum treinamento completo executado nesta entrega).  
**Snapshot oficial congelado:** `data/bc_snapshots/bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2`  
**Manifest Digest (SHA-256):** `831423ba800279435d8a3ef1dec2aa1ad0662e6175199473308ab9bb8191767d`

---

## 1. Contexto Científico e Referências Históricas Verificadas

A infraestrutura de Behavioral Cloning do NeuroPilot (E05-I1 a E05-I4.2) produziu três regimes experimentais da arquitetura baseline **`BC-01 CompactCNN`** (`879.844` parâmetros, entrada RGB `224×126` @ `20 Hz`, `T=1`, saída `[throttle, yaw, pitch, roll]`), avaliados com as sementes `42`, `123` e `2026` sobre a validação histórica `i5_c_controlled` (`N = 602` frames @ `20 Hz`).

Os valores abaixo foram verificados diretamente em [`docs/behavioral_cloning/bc01_v3_results.md`](bc01_v3_results.md):

| Indicador (Média 3 sementes, Val `i5_c_controlled`, `N=602`) | V1 | V2.1 | V3 |
|---|---:|---:|---:|
| Amostras de treinamento (`T=1`) | 7.207 | 13.209 | 36.629 |
| Macro MAE | 0,1347 | 0,1388 | 0,1295 |
| Macro RMSE | 0,2317 | 0,2386 | 0,2342 |
| Active-MAE | 0,2947 | 0,3122 | 0,2895 |
| Active-RMSE | 0,3791 | 0,3978 | 0,3837 |
| Colapso seed × eixo (`Std Ratio < 0,25`) | 11/12 | 8/12 | 7/12 |

**Std Ratio médio (pred / real) verificado por eixo:**

| Eixo | V1 | V2.1 | V3 |
|---|---:|---:|---:|
| `throttle` | 0,264 | 0,532 | 0,694 |
| `yaw` | 0,233 | 0,228 | 0,435 |
| `pitch` | 0,065 | 0,045 | 0,066 |
| `roll` | 0,087 | 0,070 | 0,097 |

### Distinção Epistemológica Obrigatória

- **Observação empírica (já verificada):** expandir o dataset de 7.207 para 36.629 amostras na `CompactCNN` (`T=1`) reduziu o colapso em `throttle` e `yaw` (`Std Ratio` subiu de `0,264 → 0,694` em `throttle` e `0,233 → 0,435` em `yaw`), mas `pitch` (`0,066`) e `roll` (`0,097`) permaneceram colapsados nas três sementes.
- **Hipótese física/computacional (ainda NÃO comprovada):** uma única imagem estática (`T=1`) contém informação insuficiente sobre velocidade angular, fluxo óptico e evolução recente da trajetória para inferir corretamente comandos de inclinação longitudinal (`pitch`) e lateral (`roll`), ou uma CNN pequena treinada do zero extrai representações visuais insuficientes do ambiente.
- **Conclusão experimental (pendente):** somente será formulada após a execução controlada dos treinamentos manuais das arquiteturas `BC-02`, `BC-03`, `BC-04` e `BC-05` e avaliação comparativa alinhada.

---

## 2. Diretriz Científica Obrigatória: Preservação da Pilotagem Natural

### 2.1 Observações do Piloto Humano

O pesquisador responsável atua também como piloto humano na coleta das demonstrações no simulador FPV. A experiência prática de voo demonstra que os quatro comandos desempenham papéis físicos distintos e apresentam frequências de utilização **naturalmente assimétricas**:

- **Throttle (`[0, 1]`):** decolagem, sustentação do voo, controle de altitude, compensação durante manobras e estabilização contínua. **A posição central `0,5` é uma convenção estatística de referência, não ausência física de potência.**
- **Yaw (`[-1, 1]`):** mudança de orientação, rotação e correções frequentes de direção.
- **Pitch (`[-1, 1]`):** inclinação longitudinal, avanço, recuo e estabilização longitudinal.
- **Roll (`[-1, 1]`):** inclinação lateral, desvios, manobras laterais e correções próximas de obstáculos.

### 2.2 Distribuição Empírica no Dataset V3

No snapshot V3 (`36.629` amostras @ `20 Hz`, 10 sessões Freestyle, `30,52` min), sob o critério estatístico vigente (`|ação - centro| > 0,05`):

- `throttle`: `63,1%` ativo (em relação à referência estatística `0,5`);
- `yaw`: `47,8%` ativo;
- `pitch`: `18,9%` ativo;
- `roll`: `14,7%` ativo.

A menor frequência relativa de `pitch` e `roll` pode constituir uma **propriedade natural da pilotagem estável**, e não necessariamente um defeito do dataset.

### 2.3 Regra de Preservação dos Dados

> **O objetivo do modelo não é acionar os quatro comandos com frequências iguais. O objetivo é executar cada comando corretamente, na direção adequada, com intensidade apropriada e no momento necessário — preservando períodos naturalmente neutros sem gerar ativações espúrias.**

Fica estritamente **proibido** nesta etapa:

- Balancear artificialmente a frequência dos quatro comandos;
- Remover demonstrações naturais ou excluir automaticamente períodos estáveis/neutros;
- Aplicar *oversampling* ou *undersampling* de frames;
- Gerar movimentos sintéticos ou forçar maior uso de `roll`/`pitch`;
- Alterar comandos humanos registrados.

---

## 3. Hipóteses Investigadas (Não Assumidas Antecipadamente)

- **H1 — Contexto temporal:** uma sequência causal de imagens (`T=8`, 350 ms @ 20 Hz) permite aprender melhor a dinâmica do voo do que uma imagem isolada (`T=1`).
- **H2 — Representação visual:** backbones visuais pré-treinados em ImageNet (`ResNet18`, `MobileNetV3-Small`) podem extrair características espaciais/semânticas mais relevantes do ambiente FPV do que uma CNN treinada do zero.
- **H3 — Ativação contextual:** o modelo pode aprender a identificar os momentos reais de ativação de comandos raros (`pitch`, `roll`) sem aumentar artificialmente sua frequência durante trechos neutros.
- **H4 — Eficiência computacional:** arquiteturas mais sofisticadas (temporais e pré-treinadas) podem permanecer compatíveis com o orçamento operacional de referência de `50 ms` por decisão (`20 Hz`), lembrando que a latência isolada da rede não comprova viabilidade em loop fechado.

---

## 4. Dataset Experimental e Integridade Temporal

- **Snapshot exclusivo:** `data/bc_snapshots/bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2` (verificado por SHA-256 e elegibilidade das sessões-fonte; snapshots `V1`, `V2.1`, `V3`, checkpoints e sessões originais permanecem intactos).
- **Contagens reais verificadas de janelas elegíveis no snapshot V3 (`20 Hz`, sem padding artificial, sem cruzar sessões ou segmentos):**

| Split | `T=1` | `T=4` (150 ms) | `T=8` (350 ms) | `T=16` (750 ms) |
|---|---:|---:|---:|---:|
| `train` (10 sessões Freestyle) | 36.629 | 36.599 | 36.559 | 36.479 |
| `val` (`i5_c_controlled`) | 602 | 599 | 595 | 587 |

- **Holdouts protegidos:** `test` (`20261214-161027`) e `ood` (`20261213-162128`) permanecem bloqueados pelo `enforce_split_access()` durante todo desenvolvimento, treinamento, seleção de checkpoints e avaliação intermediária.
- **Validações complementares (`val_takeoff_landing_01`, `val_obstacles_01`):** inspecionadas em `data/sessions/`; encontram-se **ausentes** até o momento. Essa limitação fica registrada e a investigação prossegue com a validação histórica `i5_c_controlled` sem aprovação automática de nenhuma sessão.
- **Integridade temporal:** entrada 100% visual (sem ações anteriores como entrada), estritamente causal (apenas frames presentes e passados), sem atravessar limites de sessão, cortes físicos, segmentos descontínuos ou lacunas inválidas, com target associado ao último frame da janela.

---

## 5. Arquiteturas Implementadas

Todas as arquiteturas compartilham o mesmo registro (`src/neuropilot/bc/models/registry.py`), o mesmo motor de treinamento (`trainer.py`), o mesmo formato de checkpoint v1.1 (retrocompatível com v1.0), o mesmo avaliador (`bc01_eval.py`) e o mesmo benchmark de inferência (`benchmark.py`), com saída estritamente limitada `[sigmoid(throttle), tanh(yaw), tanh(pitch), tanh(roll)]`.

| ID | Arquitetura | T | Pré-treinamento | Política de Congelamento | Normalização | Params Total | Params Treináveis | MMACs / inf. | Pesos FP32 |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| `BC-01` | `CompactCNN` (ref. V3) | 1 | Não (do zero) | N/A | V3 train-only | 879.844 | 879.844 | 83,282 | 3,356 MiB |
| `BC-04` | `CompactCNNGRU` (prioritária) | 8 (suporta 4, 8, 16) | Não (do zero) | N/A | V3 train-only | 1.027.556 | 1.027.556 | 667,431 | 3,920 MiB |
| `BC-05` | `CompactCNNLSTM` | 8 (suporta 4, 8, 16) | Não (do zero) | N/A | V3 train-only | 1.076.964 | 1.076.964 | 667,825 | 4,108 MiB |
| `BC-02` | `ResNet18BC` | 1 | `IMAGENET1K_V1` | `partial_finetune` (`conv1,bn1,layer1,layer2` congelados; `layer3,layer4,head` treináveis) | ImageNet oficial | 11.308.868 | 10.625.796 | 1.035,399 | 43,140 MiB |
| `BC-03` | `MobileNetV3SmallBC` | 1 | `IMAGENET1K_V1` | `partial_finetune` (`features.0..8` congelados; `features.9..12,head` treináveis) | ImageNet oficial | 1.075.748 | 885.228 | 31,666 | 4,104 MiB |

### Detalhes Arquiteturais Relevantes

1. **`BC-04` vs `BC-05` (GRU vs LSTM):** compartilham exatamente o mesmo `CompactVisualEncoder` (`878.816` parâmetros: 5 blocos conv stride-2 + projeção espacial `1×1` preservando grade `4×7` + projeção linear para embedding `256`-d com SiLU), `hidden_size=128`, `num_layers=1`, **estritamente unidirecional** (bidirecional é rejeitado em validação), cabeça idêntica (`Dropout(0,1) → Linear(128→4)`, `516` params) e reinicialização explícita do estado oculto a cada sequência independente. A única diferença arquitetural é o bloco recorrente (`GRU`: `148.224` params vs `LSTM`: `197.632` params, `+49.408` parâmetros, `+0,394` MMACs, `+0,188` MiB FP32 e estado de célula adicional `c_t`).
2. **`BC-02` (`ResNet18BC`) e `BC-03` (`MobileNetV3SmallBC`):** utilizam pesos oficiais do `torchvision` (`IMAGENET1K_V1`), com preservação da proporção `16:9` (`224×126`, sem crop/resize destrutivo), camadas `BatchNorm2d` congeladas mantidas em modo `.eval()` durante o treinamento para impedir deriva estatística, falha explícita caso os pesos pré-treinados não possam ser carregados (nunca substitui silenciosamente por inicialização aleatória) e registro completo de URL, caminho local e SHA-256 dos pesos:
   - `resnet18-f37072fd.pth`: SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` (`46.830.571` bytes);
   - `mobilenet_v3_small-047dcff4.pth`: SHA-256 `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f` (`10.306.551` bytes).

---

## 6. Protocolo Experimental e Fatores de Confusão Documentados

### Hiperparâmetros de Referência Preservados

- **Sementes:** `42`, `123` e `2026`;
- **Função de perda:** `SmoothL1Loss(beta=0,10)`, pesos iguais `(1, 1, 1, 1)` entre os quatro eixos (preservada sem ponderação nesta etapa);
- **Otimizador:** `AdamW`, `weight_decay=1e-4`, `lr` de referência `3e-4`;
- **Agendamento:** `ReduceLROnPlateau(factor=0,5, patience=5, min_lr=1e-6)`;
- **Treinamento:** máximo `100` épocas, early stopping com paciência `15`, `AMP FP16` em CUDA, seleção histórica de `best.pt` pela menor `val_loss` não ponderada, sem augmentation e sem busca automática de hiperparâmetros.

### Diferenças Experimentais / Fatores de Confusão Registrados Explicitamente

Não afirmaremos que os experimentos isolam exclusivamente a arquitetura, pois há fatores controlados documentados que diferem da `BC-01 CompactCNN V3`:

| Fator | `BC-01` (V3) | `BC-04` / `BC-05` (T=8) | `BC-02` / `BC-03` (Pretrained) |
|---|---|---|---|
| Amostras treino / val | `36.629` / `602` | `36.559` / `595` | `36.629` / `602` |
| Normalização RGB | Snapshot V3 train-only | Snapshot V3 train-only | ImageNet oficial (`[0.485,0.456,0.406]`, `[0.229,0.224,0.225]`) |
| Batch físico × acumulação | `64 × 1` (eff `64`) | `32 × 2` (eff `64`, `num_workers=2`) | `64 × 1` (eff `64`) |
| Updates otimizador / época | `573` | `572` | `573` |
| Learning rate | `3e-4` uniforme | `3e-4` uniforme | Diferencial: `backbone_lr=1e-4`, `head_lr=3e-4` |
| Gradient clipping | `None` | `grad_clip_norm=1,0` (estabilidade RNN) | `None` |
| Pré-treinamento / congelamento | Nenhum | Nenhum | `IMAGENET1K_V1` + `partial_finetune` |

---

## 7. Métricas de Avaliação e Comparabilidade

### 7.1 Dois Regimes Obrigatórios de Comparação

- **Regime A — Validação Completa:** cada arquitetura avaliada sobre todas as suas amostras elegíveis (`N=602` para `T=1`; `N=595` para `T=8`). Nunca misturar populações diferentes sem declarar `N`.
- **Regime B — Validação Alinhada (`T=8` comum):** todas as arquiteturas (`BC-01`, `BC-02`, `BC-03`, `BC-04`, `BC-05`) e baselines estatísticos recalculados (`BC-00A..D`) avaliados exatamente sobre os mesmos `N=595` targets (`session_id`, `segment_id`, `frame_id`, `capture_ns` idênticos).

### 7.2 Famílias de Métricas

1. **Regressão e colapso (históricas preservadas):** `MAE`, `MSE`, `RMSE`, `Bias`, `R²`, `Pearson r`, `Active-MAE`, `Active-RMSE`, `Neutral-MAE`, `NMAE`, `NRMSE`, `Std Ratio`, `Active Amplitude Ratio`, `Direction Agreement`, flag de colapso (`Std Ratio < 0,25`) por seed × eixo.
2. **Ativação contextual (`activity_metrics.py`):** `TP/FP/FN/TN`, `Active Precision`, `Active Recall`, `Active F1`, `False Activation Rate (FPR)`, `False Negative Rate (FNR)` com `|ação - centro| > 0,05`, denominadores explícitos e casos indefinidos como `null`; análise separada de faixas de potência e transições de `throttle`.
3. **Direção e intensidade (`activity_metrics.py`):** acurácia direcional em ativos reais e em ativos simultâneos (`TP`), erro de intensidade, erro em movimentos extremos (`|ação - centro| >= 50%` da meia-escala) e ativações espúrias em períodos neutros.
4. **Episódios temporais (`event_metrics.py`):** extração intrassegmento de episódios contíguos direcionais, associação **estritamente um-para-um** dentro de `±150 ms` (com varredura de sensibilidade em `50, 100, 150, 250, 350 ms`, exclusivamente para avaliação sem deslocar targets de treino), reportando `Event Precision`, `Event Recall`, `Event F1`, `Action Onset Delay` (separando atraso `>0`, antecipação `<0`, exato `=0` e ausência de detecção), erro de duração, erro de intensidade máxima, episódios perdidos e espúrios.
5. **Preservação da pilotagem natural (`activity_metrics.py`):** comparação das taxas de atividade, distribuições de amplitude, direção, duração de episódios e intervalos neutros, matrizes de transição de estados `3×3`, correlações cruzadas `4×4` entre os quatro comandos, autocorrelação (`lag 1, 2, 5`) e variabilidade temporal intrassegmento.
6. **Eficiência computacional (`benchmark.py`, `batch_size=1`):** pré-processamento CPU, H2D, CPU FP32, GPU FP32, GPU AMP FP16, D2H, ponta-a-ponta isolado, P50/P95/P99, RAM RSS, VRAM alocada/reservada, parâmetros, tamanho de checkpoints e benchmark opcional de cache de features visuais (com prova de equivalência numérica FP32 para `BC-04`/`BC-05`).

---

## 8. Critérios Multicritério de Interpretação e Seleção Futura

Uma arquitetura será considerada promissora apenas com evidência combinada de:

- Redução de erro em movimentos ativos (`Active-MAE`, `Active-RMSE`, erro em movimentos extremos);
- Melhora na detecção contextual de ativações e episódios (`Active F1`, `Event F1`, `Onset Delay` controlado);
- Melhora na direção dos comandos ativos;
- Redução consistente do colapso entre as sementes `42`, `123` e `2026`;
- Preservação de períodos naturalmente neutros sem elevação excessiva de falsos positivos (`FAR` / episódios espúrios);
- Latência isolada compatível com a referência de `50 ms` (`20 Hz`), deixando margem real para simulador, captura X11, controle virtual e SO.

**Proibições metodológicas:**
- Não selecionar modelo apenas por menor MAE global, menor `val_loss`, maior `Std Ratio`, maior frequência de atividade ou maior contagem de parâmetros;
- Não tratar frames sequenciais a `20 Hz` como observações independentes para testes estatísticos clássicos;
- Não declarar que um modelo aprendeu a pilotar com base exclusiva em métricas offline — a autonomia só será comprovada posteriormente em loop fechado no simulador FPV (Etapa 06).

---

## 9. Próximas Etapas e Trabalhos Futuros (Não Implementados Agora)

### Próxima ação imediata (execução manual pelo pesquisador)
1. Executar o Bloco 2 de [`training.txt`](../../training.txt): treinar apenas `BC-04 CompactCNN+GRU` (`seed 42`), avaliar e rodar o benchmark de inferência.
2. Analisar os resultados da `BC-04 seed 42` antes de decidir pela execução dos Blocos 3 a 6 (`BC-04` demais seeds, `BC-05`, `BC-02`, `BC-03`).
3. Consolidar todas as arquiteturas concluídas via `scripts/compare_bc_architectures.py` (Bloco 8).

### Trabalhos futuros registrados (estritamente fora do escopo atual)
- Activity-Weighted Behavioral Cloning;
- Axis-Weighted Behavioral Cloning;
- Multi-Task Learning para atividade, direção e intensidade;
- `CNN + TCN` (Temporal Convolutional Networks);
- Arquiteturas com atenção temporal (Transformers causais);
- Human-in-the-loop / DAgger (Etapa 07, somente após primeiro teste autônomo em loop fechado);
- Refinamento por Reinforcement Learning (Etapa 08, somente mediante comprovação de observação, ação, recompensa, término e reset confiáveis no simulador alvo).

---

## 10. Adendo Metodológico pós-Auditoria (`MEDIUM-3` e `MEDIUM-4`)

1. **Uso de Global Average Pooling (`avgpool`) em `BC-02 ResNet18BC` e `BC-03 MobileNetV3SmallBC` (`MEDIUM-3`):** ambas as arquiteturas pré-treinadas preservam a camada padrão `AdaptiveAvgPool2d((1, 1))` do backbone `torchvision` antes da cabeça MLP, divergindo da recomendação espacial inicial de `experimental_protocol.md` (que evita GAP em `BC-01 CompactCNN`, `BC-04` e `BC-05` por meio de projeção `1×1 + Flatten`). Embora o GAP reduza a resolução espacial explícita (o que *pode* dificultar a localização esquerda/direita ou superior/inferior de obstáculos em FPV), **não existe evidência causal nos experimentos atuais de que o GAP seja o fator responsável pelos resultados negativos** da `BC-02` ou pelas limitações da `BC-03` (inclusive, a `BC-03` obteve o menor MAE global na validação histórica, e ablações espaciais controladas não foram executadas).
2. **Cobertura assimétrica de sementes (`MEDIUM-4`):** `BC-01 V3` possui 3 sementes (`42`, `123`, `2026`), enquanto `BC-02`, `BC-03`, `BC-04` e `BC-05` foram executadas apenas na `seed 42` por decisão de encerramento da exploração experimental. Qualquer comparação entre arquiteturas deve considerar a ausência de estimativa de variância inter-sementes em `BC-02..BC-05`.
3. **Benchmarks de inferência ausentes (`MEDIUM-4`):** a latência `batch_size=1` foi medida apenas para `BC-01` (`1,98 ms` E2E AMP P95) e `BC-04` (`2,22 ms` E2E AMP P95), permanecendo ausente para `BC-02`, `BC-03` e `BC-05`. Caso `BC-03` seja promovida à Etapa 06, um benchmark dedicado será obrigatório antes da execução em malha fechada.
