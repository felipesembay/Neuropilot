# NeuroPilot — Protocolo Operacional do Shadow Mode (E06-I2)

> **Modo exclusivo:** `SHADOW MODE — NO AUTONOMOUS CONTROL`
>
> O pesquisador pilota o drone normalmente no simulador FPV. O modelo recebe imagens e registra previsões em tempo real sem enviar qualquer comando ao jogo.

---

## 1. Modelos suportados e priorização

Os modelos oficiais abaixo utilizam exclusivamente os checkpoints `best.pt` (`seed 42`) validados na E05-I7, selecionáveis pela interface web ou pela CLI sem alteração de código-fonte:

| Prioridade | Modelo | Checkpoint ID | Papel operacional no Shadow Mode |
|---|---|---|---|
| **Prioritário** | BC-01 V3 | `bc01_v3_full_seed42` | Menor MAE visual no Test Freestyle (`0.1585`); comportamento conservador. |
| **Prioritário** | BC-01 V5-B | `bc01_v5b_tanh_seed42` | Maior Event F1 (±150 ms) no Test Freestyle (`0.1869`) e OOD (`0.1910`); referência inicial nos testes interativos. |
| **Alternativo** | BC-01 V5-A | `bc01_v5a_scale_seed42` | Menor False Activation Rate (`0.2400` no Test Freestyle) com throttle normalizado sigmoid. |
| **Alternativo** | BC-01 V4-C | `bc01_v4c_combined_seed42` | Menor Active-MAE (`0.3509`) e maior Active F1 (`0.4737`), com maior saturação de throttle (`45.8%`). |
| **Alternativo** | BC-03 MobileNetV3 | `bc03_mobilenetv3_seed42` | Menor MAE na faixa intermediária do throttle no Test Freestyle (`0.1860`). |

---

## 2. Escopo geográfico e orientações científicas pós-E05-I7

1. **Mapa inicial obrigatório:** todos os primeiros testes interativos de Shadow Mode devem ocorrer exclusivamente no mapa **Freestyle**, pois os cinco modelos falharam na generalização fora do domínio (Warehouse OOD).
2. **Não presumir capacidade de voo autônomo:** na E05-I7, nenhum modelo superou o baseline `Mean` em RMSE, nenhum previu `throttle <= 0.05` nos holdouts e todos mantiveram colapso de amplitude em `pitch` e `roll`.
3. **Uso das sessões Shadow Mode:** sessões gravadas em `data/shadow_sessions/` servem para diagnóstico operacional e **não** são incorporadas automaticamente ao dataset de treinamento.

---

## 3. Dupla sincronização temporal (Causal vs. Operacional)

Cada previsão registra separadamente:
- `capture_timestamp_ns`: instante monotônico de captura do frame.
- `frame_available_ns`: instante de disponibilização do frame na fila.
- `inference_start_ns` / `inference_end_ns`: início e fim da inferência.
- `prediction_available_ns`: instante em que o comando físico ficou pronto.

A partir desses timestamps, `quality_report.json` calcula dois blocos distintos de métricas comportamentais v2.0 (sem misturar atraso de inferência com erro de sincronização):

1. **Análise Causal (`causal_capture_aligned`):** compara a previsão gerada a partir do frame `t` contra a ação humana mais recente com `human_action_ts <= capture_timestamp_ns`. Jamais utiliza comandos humanos futuros.
2. **Análise Operacional (`operational_prediction_available`):** compara a previsão contra a ação humana disponível no instante `prediction_available_ns`, refletindo a divergência observável no momento em que o comando estaria pronto para uso.

---

## 4. Fenômenos operacionais monitorados

Durante e após cada sessão de Shadow Mode, a interface e o relatório destacam:

- Ausência de redução do throttle (`pred_throttle <= 0.05`).
- Saturação alta do throttle (`pred_throttle >= 0.95`).
- Colapso de amplitude em `pitch` e `roll` (`pred_to_true_std_ratio`).
- Ativações indevidas (`False Activation Rate`).
- Oscilações dos comandos (`pred_mean_abs_step`).
- Atraso de início de ação (`Action Onset Delay`, ±150 ms).
- Divergências entre comandos humanos e previsões (`pred - human` por eixo).

---

## 5. Taxonomia de anotações manuais de comportamento

As 16 categorias abaixo são **anotações humanas** adicionadas na revisão das sessões (nunca inferências automáticas de telemetria):

1. `Decolagem`
2. `Sustentação`
3. `Subida`
4. `Descida`
5. `Deslocamento frontal`
6. `Curva`
7. `Correção de pitch`
8. `Correção de roll`
9. `Correção de yaw`
10. `Aproximação de obstáculo`
11. `Travessia de obstáculo`
12. `Recuperação`
13. `Pouso`
14. `Colisão observada`
15. `Divergência relevante entre humano e modelo`
16. `Outros`

---

## 6. Protocolo de testes interativos com o simulador (a executar pelo pesquisador)

### Teste C — Simulador aberto (60 s)
- **Pré-requisitos:** FPV Drone Simulator aberto no mapa **Freestyle**, controle físico ThrustMaster conectado, janela visível no monitor selecionado.
- **Modelo inicial:** `BC-01 V5-B` (`bc01_v5b_tanh_seed42`).
- **Execução:** pela interface web (`#pilot` -> duração `60 s`) ou pelo comando em `shadow.txt`.
- **Verificações:** captura contínua estável, inferência ~20 Hz, latência E2E observável P95 ≤ 50 ms, preview responsivo, resposta dos joysticks virtuais comparativos e confirmação de 0 comandos enviados ao simulador.

### Teste D — Pilotagem humana completa no Freestyle (180 s)
- **Modelo:** `BC-01 V5-B` (e opcionalmente repetição comparativa com `BC-01 V3`).
- **Roteiro de manobras humanas:** decolagem, sustentação, deslocamento frontal, curvas (yaw/roll), aproximação e travessia de obstáculos, correção/recuperação controlada e redução de throttle para aproximação e pouso.
- **Pós-sessão:** abrir a aba **Histórico, Replay & Anotações** no Explorer, revisar divergências no vídeo sincronizado e adicionar anotações manuais nas manobras críticas.

### Teste F — Sessão prolongada de estabilidade (600 s / 10 min)
- **Objetivo:** verificar estabilidade sustentada de frequência efetiva, latência E2E P95/P99, crescimento de RAM/VRAM, ausência de crescimento de filas, integridade de todos os arquivos Parquet/JSON/MP4 e encerramento limpo.
