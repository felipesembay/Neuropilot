# BC-01 V5 · Protocolo de normalização das ações

## Pergunta e contrastes definidos antes dos treinamentos completos

Felipe Sembay formulou duas hipóteses. H8a prevê que representar o throttle em [-1, 1] favoreça a otimização. H8b prevê que usar tanh nas quatro saídas melhore a reprodução dos comandos humanos. O controle é o best.pt existente da V3, seed 42. V5-A versus V3 testa a mudança da escala do erro com a mesma parametrização física. V5-B versus V5-A testa a parametrização da saída com a mesma escala de erro. V4-A/B/C entram como referências descritivas de ponderação. As conclusões sobre V5 dependem dos treinamentos manuais.

## Equações e contrato

Sejam t o throttle calibrado, z seu logit e u = 2t − 1. Yaw, pitch e roll usam tanh e conservam alvos e unidades. Para um resíduo e, a SmoothL1 vale e²/(2β) quando |e| < β e |e| − β/2 fora desse intervalo. A redução é a média sobre as amostras e os quatro eixos.

| Variante | Saída de throttle na loss | Alvo na loss | Saída física na inferência |
|---|---|---|---|
| V3 | σ(z) | t | σ(z) |
| V5-A | 2σ(z) − 1 | u | (2σ(z) − 1 + 1)/2 |
| V5-B | tanh(z) | u | (tanh(z) + 1)/2 |

O dataset fornece sempre comandos físicos. O treinador transforma o alvo uma vez, no cálculo da loss. A chamada pública do modelo devolve a representação física, inclusive após recarga. O checkpoint identifica representação, ativação e transformações. A validação histórica registra val_normalized_loss separadamente. O mínimo de val_loss física, não ponderada e com β=0,1, determina best.pt, scheduler e early stopping. As losses de treino de V3 e V5 têm unidades distintas.

Nas duas V5, β=0,1 equivale a um erro físico de throttle de 0,05 na mudança de regime, contra 0,1 na V3. A derivada da loss em relação ao erro físico também muda. Além disso, 2σ(z)−1 = tanh(z/2), logo V5-B altera o ganho local e a saturação para o mesmo logit inicial. Os contrastes não identificam um efeito exclusivo da amplitude numérica.

## Controles e população

CompactCNN, 879.844 parâmetros, T=1, RGB 224×126 a 20 Hz. V5 inicia do zero nas duas variantes, com seed 42, AdamW, LR inicial 0,0003, weight decay 0,0001, batch 64, pesos unitários, AMP FP16 e até 100 épocas. ReduceLROnPlateau usa fator 0,5, patience 5 e LR mínimo 0,000001. Early stopping usa patience 15. A ordem do DataLoader e as estatísticas RGB vêm do protocolo V3.

O snapshot bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2 tem digest 831423ba800279435d8a3ef1dec2aa1ad0662e6175199473308ab9bb8191767d. Há 36.629 exemplos de treino e 602 de validação histórica em i5_c_controlled. Os 595 alvos alinhados por sessão, segmento, frame e instante com janelas causais T=8 formam uma segunda população de comparação. A entrada da CNN continua sendo um frame. Test e OOD permanecem bloqueados para avaliação.

| Sessão complementar | Duração MP4 (s) | Frames elegíveis antes da amostragem | Artefatos com SHA-256 e tamanho conferidos |
|---|---:|---:|---:|
| val_takeoff_landing_01 | 180,170 | 10.810 | 9/9 |
| val_obstacles_01 | 180,137 | 10.808 | 9/9 |

A identidade foi confirmada pela validação oficial sob trava de leitura. A inspeção dos MP4 usou ffprobe. O snapshot passou por recomputação do digest canônico, hashes dos 14 artefatos e verificação de proveniência com hash integral dos vídeos. As sessões complementares entram apenas na avaliação do best.pt, com normalização RGB lida de cada checkpoint.

## Avaliação e interpretação

Usar as métricas auditadas v2.0 na escala física. Comparar MAE, RMSE e suas versões divididas pela amplitude do eixo, Active-MAE, Neutral-MAE, bias, Pearson e R². Examinar Precision, Recall, Active F1, falsas ativações, acerto de direção, Std Ratio, colapso, Event F1 e atraso de início. Preservar os casos indefinidos como ausentes. Manter a tolerância primária de eventos em ±150 ms e a atividade em |ação − centro| > 0,05. O centro estatístico do throttle é 0,5. Throttle normalizado zero não estabelece sustentação física.

Para H8a, confrontar a curva física de validação e seu mínimo com V3, a época selecionada e a evolução da loss de treino dentro de cada variante. Para H8b, examinar erro físico e eventos primeiro no throttle, depois nos outros três eixos. Conferir aumentos e reduções, saturação, distribuições, séries por segmento e MAE de comandos intermediários (throttle humano entre 0,25 e 0,75 inclusive). Em cada época, medir a norma L2 do gradiente dos pesos da camada de saída por eixo no primeiro passo com gradientes finitos após unscale. É uma amostra local da otimização.

Reportar a validação histórica completa, o subconjunto alinhado e cada sessão independente separadamente. Procurar sobreajuste quando a loss de treino segue caindo e a validação física se deteriora. Examinar se os efeitos conservam direção entre decolagem/pouso e obstáculos. Documentar ganhos e regressões simultâneos por eixo, quantidade de eventos e suporte de cada métrica. Uma seed, duas sessões complementares e frames autocorrelacionados limitam a generalização. As métricas offline medem imitação. A pilotagem no jogo requer validação própria na Etapa 06.

O pesquisador observou que o som dos motores pode informar a pilotagem humana. Essa pista está ausente das observações exclusivamente visuais. Sua contribuição permanece uma hipótese.

## Reprodução e custo

O bloco L de training.txt traz os comandos de treino sequencial, reavaliação e consolidação. O comparador exige os seis best.pt para a análise final. A opção --allow-pending-v5 permite gerar a referência antes dos treinamentos. O relatório Markdown resume as populações, o CSV detalha os eixos e o JSON preserva as métricas por sessão, os diagnósticos e a identidade dos checkpoints. Os gráficos ficam em plots/.

São 573 batches por época e por variante, até 114.600 atualizações nas duas execuções completas. Na V3 seed 42 as duas primeiras épocas duraram aproximadamente 17 s cada, uma referência de cerca de 28 min por variante para 100 épocas, além de verificação de integridade, checkpoints e avaliação. Early stopping, carga da máquina e I/O alteram o tempo efetivo.

A V6 requer nova autorização. Se essas sessões entrarem no treino, perderão a independência. A comparação futura precisará de novas sessões de avaliação e do mesmo dataset expandido para a escala original e a configuração escolhida da V5.

## Evidências de implementação

Os smoke tests usaram um batch de treino e um de validação de quatro amostras por época, em raízes temporárias. Cada variante executou uma época, recarregou o checkpoint e retomou para uma segunda época com os estados do treinador. O teste verificou independentemente a SmoothL1 física do primeiro batch usando o modelo recarregado, a loss normalizada, os limites das saídas e o MAE calculado a partir das predições físicas exportadas. A RTX 4060 executou forward e backward com autocast FP16. Esses valores de smoke servem apenas para verificar o caminho de execução.

O comparador avaliou os quatro best.pt existentes em CPU FP32 nas sessões independentes. A validação histórica usa as predições exportadas da avaliação do best.pt correspondente. A proveniência inclui o SHA-256 do checkpoint, as estatísticas RGB e a identidade da gravação. O conjunto complementar soma 7.207 amostras a 20 Hz. Seu resultado global usa as amostras das duas sessões, mantendo as fronteiras nos cálculos temporais. A população histórica alinhada se sobrepõe à histórica completa e permanece separada.

Nas referências, a V3 obteve o menor MAE macro nas duas sessões (0,1044 e 0,1392, respectivamente, em decolagem/pouso e obstáculos). A V4-C obteve o maior Event F1 macro (0,1208 e 0,1676). Em obstáculos, a V4-C previu throttle ≥0,95 em 40,1% das amostras, contra 15,3% da V3. Na faixa intermediária, o MAE de throttle foi 0,349 na V4-C e 0,212 na V3. Esse resultado justifica examinar separadamente a detecção de eventos e a reprodução da magnitude quando os checkpoints V5 estiverem disponíveis.

### Arquivos da entrega

| Área | Criados ou modificados |
|---|---|
| Governança e reprodução | ROADMAP.md, training.txt e este protocolo |
| Configurações oficiais novas | configs/bc/bc01_v5a_scale_seed42.json e configs/bc/bc01_v5b_tanh_seed42.json |
| Modelo e treino | src/neuropilot/bc/action_representation.py (novo), models/cnn.py, training/config.py, training/losses.py e training/trainer.py sob src/neuropilot/bc/ |
| Avaliação | scripts/compare_bc01_v5.py (novo), evaluation/complementary_eval.py e evaluation/compare_bc01_v4.py sob src/neuropilot/bc/ |
| Regressão | tests/bc/test_bc01_v5.py (novo) e tests/bc/test_bc01_v3_expansion.py (fixture temporária de sessão ausente) |
| Avaliação de referência | comparison.md, comparison.json, metrics_by_axis.csv e plots/ em experiments/behavioral_cloning/BC-01/comparison_v3_vs_v5/ |

Os SHA-256 de best.pt, last.pt e dos checkpoints diagnósticos existentes coincidiram com os registros das quatro execuções de referência (14/14). Os experimentos V5 completos e a decisão sobre H8a/H8b ficam pendentes dos treinamentos manuais.

A regressão final passou nos 65 testes (61 anteriores e quatro da V5), incluindo o comparador com checkpoints V5 temporários. A execução usou `OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONPATH="$PWD/src" .venv/bin/python -m unittest discover -s tests/bc -v`. O log integral está em `experiments/behavioral_cloning/BC-01/comparison_v3_vs_v5/regression.log`. A primeira execução revelou uma fixture antiga que pressupunha a ausência de uma das novas sessões no acervo. A fixture corrigida simula a ausência e o caminho de holdout em diretório temporário. O comparativo de referência produziu 80 linhas por combinação de população, variante e eixo no total e 68 gráficos SVG verificados.

## Nota Pós-Execução e Auditoria

Os treinamentos manuais de `V5-A` e `V5-B` (`seed 42`) e a avaliação comparativa completa foram concluídos e auditados independentemente. Os resultados científicos consolidados (incluindo achados positivos, negativos, diagnóstico de overfitting corrigido `v2.1` e limitações) encontram-se em [`bc01_v5_results.md`](bc01_v5_results.md). O contrato formal de inferência física está documentado em [`inference_contract.md`](inference_contract.md) e o inventário completo das execuções em [`experiment_inventory.md`](experiment_inventory.md).
