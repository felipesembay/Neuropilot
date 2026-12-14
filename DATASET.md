# NeuroPilot — Contrato do dataset híbrido

Versão 1.5 (1.1 a 1.4 aditivas; 1.4 revisada no I4-R1; 1.5 autoriza edição física destrutiva, seção 12). Parâmetros abaixo são valores iniciais a validar no hardware e no jogo.

## 1. Sessão
Cada gravação humana recebe um identificador único. Estrutura proposta:

```text
data/sessions/<session_id>/
  session.mp4
  frames.parquet
  actions.parquet
  dataset.parquet
  metadata.json
```

Vídeo original: 1920×1080, 60 FPS, H.264 NVENC, se sustentável durante o jogo. Controle: eventos nativos e snapshots de estado a 120 Hz como referência. Não reduzir qualidade ou frequência silenciosamente; registrar valores efetivos.

## 2. Relógio e sincronização
Usar uma base monotônica comum em nanossegundos (`time.monotonic_ns()` ou relógio equivalente comprovadamente compatível). Registrar timestamps na aquisição, não apenas na escrita em disco. Para vídeo externo, comprovar a relação entre timestamps de captura e PTS do arquivo; não atribuir timestamps fictícios pela taxa nominal de FPS. Se necessário, registrar origem e conversão dos relógios. Detectar frames perdidos, duplicados e filas atrasadas. Nunca assumir correspondência pelo índice entre vídeo e controle.

## 3. Tabelas
### frames.parquet
| Campo | Tipo | Descrição |
|---|---|---|
| session_id | string | Sessão |
| frame_id | int64 | Índice do frame decodificável |
| capture_ns | int64 | Instante de aquisição |
| pts_ns | int64 | PTS convertido em ns |
| valid | bool | Frame utilizável |

### actions.parquet
| Campo | Tipo | Descrição |
|---|---|---|
| session_id | string | Sessão |
| action_id | int64 | Índice do registro |
| timestamp_ns | int64 | Instante do evento/snapshot |
| record_type | string | event ou snapshot |
| event_code | int32 nullable | Código do evento bruto |
| event_value | int32 nullable | Valor bruto |
| throttle_raw, yaw_raw, pitch_raw, roll_raw | int32 | Estado bruto dos eixos mapeados |
| throttle, yaw, pitch, roll | float32 | Estado normalizado |

Preservar eventos de botões e demais eixos nos registros brutos. Registrar mapeamento, inversões, deadzones e limites de calibração. Não presumir mapeamento físico universal.

### dataset.parquet
| Campo | Tipo | Descrição |
|---|---|---|
| session_id | string | Sessão |
| frame_id | int64 | Referência ao vídeo |
| capture_ns | int64 | Tempo da observação |
| action_id | int64 | Referência à ação |
| action_ns | int64 | Tempo da ação associada |
| delta_ns | int64 | action_ns - capture_ns |
| throttle, yaw, pitch, roll | float32 | Alvos supervisionados |
| valid | bool | Amostra aprovada |

A associação inicial usa o último estado conhecido do controle no instante do frame, sem atravessar sessões. Definir tolerância máxima de idade da ação com base na medição real; marcar amostras inválidas quando excedida. Defasagens de reação humana podem ser avaliadas posteriormente como configuração experimental, sem usar imagens futuras como entrada.

## 4. Metadados
Registrar versão do schema, identificador da sessão, jogo/mapa/modo, resolução, FPS nominal e efetivo, codec, relógio, calibração, dispositivos, configuração, início/fim, perdas, motivo de encerramento e versão do código. Não inventar informações indisponíveis: usar null e explicar.

## 5. Validação
- Vídeo reproduzível e correspondência entre índices, PTS e frames.
- Timestamps ordenados e rastreáveis; nenhuma associação entre sessões.
- Eixos dentro dos limites após calibração; movimentos humanos visíveis coerentes com os registros.
- Relatório de perdas, intervalos e distribuição de delta_ns.
- Reprodução de uma sessão com visualização dos quatro eixos sincronizados.
- Gravação inicial curta de 1–2 minutos; aumentar coleta somente após aprovação.

## 6. Uso no treinamento
Manter arquivos brutos imutáveis, salvo a edição física confirmada pelo responsável (seção 12). Gerar dataset derivado de modo reproduzível. Não armazenar pixels diretamente no DataFrame; carregar frames do vídeo ou cache derivado. Separar sessões completas em treino, validação e teste antes de criar sequências. Não atravessar fronteiras de sessões, resets ou lacunas inválidas. Excluir menus e trechos não pilotáveis mediante regra documentada.

## 7. Extensão 1.1 (aditiva)

`schema_version = "1.1"`. Tudo nas seções 1–6 continua válido; em caso de diferença sobre nulidade ou elegibilidade, vale esta seção.

### 7.1 Artefatos adicionais da sessão

A sessão contém `session.mp4`, `frames.parquet`, `actions.parquet`, `dataset.parquet`, `metadata.json` e:

| Arquivo | Conteúdo |
|---|---|
| clock_samples.jsonl | Amostras originais de relógio. Permanente; nunca descartar após o processamento |
| quality_report.json | Relatório de qualidade da sessão |
| recorder.log | Log da captura |

Cada linha de `clock_samples.jsonl` é um objeto JSON com `mono_before_ns`, `real_ns` e `mono_after_ns` (inteiros, ns): CLOCK_REALTIME cercado por duas leituras de CLOCK_MONOTONIC. Amostrar a 1 Hz ou mais, incluindo início e fim. Arquivos temporários não fazem parte do contrato.

### 7.2 Conversão temporal

- Interpolação somente entre amostras separadas por no máximo 5 s (configurável); extrapolação de no máximo 5 s.
- Conversão com incerteza final acima de 2 ms não é confiável; o frame fica inválido.
- Os máximos de 2 ms (incerteza) e 5 s (extrapolação) são contratuais: configurações podem restringi-los, nunca ampliá-los. O intervalo de interpolação é configurável (padrão 5 s).
- `max_gradual_drift_ppm` é inteiro entre 0 e 100; `unmodeled_slew_ppm` é inteiro não negativo, sem teto. Booleanos, floats e strings são rejeitados.
- Conversão confiável tem incerteza inteira, não negativa e dentro do limite configurado. Resultado inválido ou fora de int64 não é confiável (`clock_arithmetic_invalid`, incerteza saturada em 2^63−1).
- Campos inteiros de `clock_samples.jsonl` são int64 JSON; float, booleano e string são rejeitados.
- `pts_ns` deriva do PTS real do arquivo de vídeo, nunca da taxa nominal de FPS.
- Correspondência showinfo ↔ ffprobe: tolerância inicial de 10 µs no PTS relativo. É critério de consistência, não prova de identidade dos frames (ver validação por referência visual no I4-B).

### 7.3 Colunas aditivas

Os campos das seções 3 (1.0) são preservados. Salvo `nullable`, o campo é obrigatório. Informação ausente é null, nunca valor sentinela.

#### frames.parquet

| Campo | Tipo |
|---|---|
| source_pts_raw | int64 |
| source_time_base_num | int32 |
| source_time_base_den | int32 |
| source_clock | string |
| source_timestamp_ns | int64 |
| pts_raw | int64 nullable |
| pts_time_base_num | int32 |
| pts_time_base_den | int32 |
| conversion_uncertainty_ns | int64 |
| clock_reliable | bool |
| frame_interval_ns | int64 nullable |
| duplicate_frame | bool |
| gap_detected | bool |
| timestamp_regression | bool |
| raw_checksum | string nullable |
| invalid_reason | string nullable |
| clock_reason | string nullable |

`invalid_reason` diz por que o frame é inutilizável (ex.: `source_frame_invalid`, `clock_unreliable`). `clock_reason` diagnostica apenas a conversão de relógio (ex.: `clock_interpolation_gap_exceeded`) e é null quando ela é confiável.

#### actions.parquet

| Campo | Tipo |
|---|---|
| record_subtype | string |
| state_valid | bool |
| invalid_reason | string nullable |
| event_type | int32 nullable |
| kernel_timestamp_ns | int64 nullable |
| received_ns | int64 |
| snapshot_timestamp_ns | int64 nullable |
| syn_group_id | int64 |
| syn_group_end | bool nullable |
| syn_report_timestamp_ns | int64 nullable |
| acquisition_span_ns | int64 |
| throttle_updated_ns | int64 |
| yaw_updated_ns | int64 |
| pitch_updated_ns | int64 |
| roll_updated_ns | int64 |

Em `actions.parquet`, `throttle_raw`, `yaw_raw`, `pitch_raw`, `roll_raw`, `throttle`, `yaw`, `pitch`, `roll` e os quatro `*_updated_ns` são **nullable**, prevalecendo sobre a seção 3: ficam null quando o eixo nunca foi observado (ex.: marcador anterior ao estado inicial). É proibido usar zero, o instante corrente ou outro sentinela, e normalizar valor ausente. Linhas com `state_valid=True` exigem os doze campos preenchidos.

Eventos nativos e snapshots são preservados. Em marcadores, `event_value` tem significado próprio: em `queue_overflow` é a quantidade descartada; em `disconnect`, o errno.

#### dataset.parquet

| Campo | Tipo |
|---|---|
| pts_ns | int64 |
| elapsed_ms | float64 nullable |
| throttle_raw | int32 nullable |
| yaw_raw | int32 nullable |
| pitch_raw | int32 nullable |
| roll_raw | int32 nullable |
| control_age_ms | float64 nullable |
| last_physical_event_ns | int64 nullable |
| last_physical_event_age_ms | float64 nullable |
| action_record_type | string nullable |
| action_record_subtype | string nullable |
| action_available_ns | int64 nullable |
| event_received_after_frame | bool |
| frame_interval_ms | float64 nullable |
| duplicate_frame | bool |
| gap_detected | bool |
| clock_reliable | bool |
| conversion_uncertainty_ns | int64 |
| invalid_reason | string nullable |
| invalidation_action_id | int64 nullable |

### 7.4 Semântica de validade

- Em `dataset.parquet`, `throttle`, `yaw`, `pitch` e `roll` são obrigatoriamente null quando `valid=False`.
- `action_id`, `action_ns` e `delta_ns` são nullable: null quando não há estado de controle utilizável. Referências confiáveis a uma ação antiga (ex.: idade excedida) podem ser preservadas para diagnóstico mesmo com os quatro alvos null.
- Identificadores, timestamps e valores brutos confiáveis podem ser preservados para auditoria. Alvo ausente não significa diagnóstico ausente.
- Em `actions.parquet`, linhas com `state_valid=False` podem repetir o último estado conhecido; não usar seus valores como alvo.

### 7.5 Elegibilidade da sessão

- `SYN_DROPPED`, falha de encerramento dos produtores, término de qualquer produtor por exceção inesperada, desconexão do controle, overflow de fila, saturação do canal crítico, lacuna de `action_id` ou invalidação além do horizonte de reordenação tornam a sessão inteira inelegível para treinamento, mesmo que o controle se recupere. Registros e ressincronização são preservados para diagnóstico. Falha de produtor é terminal: depois dela o estado não volta a ser válido nem se emite `resync_snapshot`.
- Sessão rejeitada permanece inelegível, mesmo que contenha linhas com `valid=True`.
- Sessão só é elegível após consumo integral da sincronização, com evidência da captura e da sincronização. Sessão interrompida, incompleta ou sem evidência é inelegível.

### 7.6 Metadados

Campos adicionais obrigatórios de `metadata.json`:

| Campo | Tipo | Conteúdo |
|---|---|---|
| schema_version | string | `"1.3"` (revisão atual; ver seções 8 e 9) |
| session_status | string | `recording`, `processing`, `validating`, `completed`, `rejected`, `interrupted` ou `failed` |
| eligible_for_training | bool | `false` até a validação aprovar |
| rejection_reasons | lista de string | Vazia somente se elegível |

`session_status` indica a conclusão operacional; `eligible_for_training`, o uso em treinamento. Registrar também perdas totais, perdas por tipo, evidências iniciais, indicador de truncamento e resumo da conversão de relógios.

### 7.7 Armazenamento

Padrões configuráveis: mínimo de 10 GiB livres para iniciar; interrupção segura abaixo de 5 GiB. Estimativa por duração é orientativa, não garantia.

## 8. Extensão 1.2 (aditiva): Force Feedback

`schema_version = "1.2"`. As seções 1–7 continuam válidas sem alteração.

### 8.1 feedback.parquet

| Campo | Tipo |
|---|---|
| session_id | string |
| feedback_id | int64 |
| feedback_timestamp_ns | int64 |
| received_ns | int64 |
| event_type | int32 |
| event_code | int32 |
| event_value | int32 |
| effect_id | int32 nullable |

Um registro por evento `EV_FF` ou `EV_FF_STATUS` recebido pelo produtor do controle, com os valores originais. `effect_id` repete `event_code` quando este identifica um efeito (`EV_FF` abaixo de `FF_GAIN`, ou `EV_FF_STATUS`); caso contrário é null. `feedback_id` é próprio deste fluxo, independente de `action_id`.

Não interpretar `event_value=1` como vibração ativa. Não derivar intensidade, duração, contagem de colisões ou gravidade. Feedback não é ação humana, não é alvo de Behavioral Cloning e não participa da sincronização causal.

### 8.2 Disponibilidade e elegibilidade

`metadata.json` e `quality_report.json` registram um bloco `force_feedback`: `status` (`unavailable`, `available_no_events` ou `captured_events`), `device_capabilities`, `events_observed` (null se indisponível), `events_lost`, `failures` e `limitations`. Ausência de eventos não comprova ausência de vibração ou colisão.

Indisponibilidade ou perda isolada deste fluxo não torna a sessão inelegível. Falhas que afetem ações ou a integridade geral seguem a seção 7.5.

## 9. Extensão 1.3 (aditiva): diário de ações

`schema_version = "1.3"`. As seções 1–8 continuam válidas.

### 9.1 actions.jsonl

Cópia incremental dos registros de ações, um objeto JSON por linha com os mesmos campos de `actions.parquet` (inteiros exatos; ausentes como `null`; `throttle`, `yaw`, `pitch`, `roll` em precisão dupla, antes da redução a float32). `actions.parquet` continua sendo o artefato oficial; o diário serve só para diagnóstico.

Cada lote (um ciclo de drenagem, 50 ms por padrão) sofre `flush`; `fsync` a cada 1 s. Janela de perda: na queda do processo, o que ainda não foi drenado (cerca de um ciclo); em queda de energia ou do sistema, cerca de 1 s mais um ciclo, sem garantia. A última linha pode ficar truncada. Não há recuperação automática, e sessão interrompida continua inelegível. Falha de escrita do diário reprova a sessão. `feedback.parquet` não tem diário.

### 9.2 Force Feedback

`force_feedback.status` passa a aceitar `compromised` (houve perda ou falha no fluxo, inclusive `SYN_DROPPED`), além de `unavailable`, `available_no_events` e `captured_events`.

### 9.3 Elegibilidade até o I4-D

O recorder grava sempre `eligible_for_training=false`, com o motivo `awaiting_i4d_validation`. `session_status=completed` indica apenas conclusão operacional. `quality_report.json` é marcado `provisional=true`.

## 10. Extensão 1.4 (aditiva): validação definitiva e exclusão semântica

`schema_version = "1.4"`. As seções 1–9 continuam válidas; o que segue substitui a 9.3. Sessões 1.3 continuam legíveis.

### 10.1 Artefatos

| Arquivo | Conteúdo |
|---|---|
| capture_evidence.json | Evidência de encerramento e captura, limites usados e tamanho e SHA-256 de cada artefato. Gravado pelo recorder; não editar |
| annotations.jsonl | Opcional. Exclusões semânticas e estado da revisão |
| quality_report.json | Relatório definitivo (`provisional=false`) |

### 10.2 Três resultados independentes

- **`technical_status`** (`approved` ou `rejected`): estrutura, integridade e qualidade temporal.
- **`semantic_review`** (`pending`, `approved` ou `invalid_annotations`).
- **`eligible_for_training`**: verdadeiro somente com técnico aprovado, revisão aprovada, nenhum intervalo `candidate`, ao menos um frame candidato a treinamento e sessão que não seja legada.

`session_status` continua operacional. Inconsistência entre artefatos torna a sessão `rejected`; limite de qualidade não muda o estado, só a elegibilidade. Sessão `failed`, `interrupted` ou `rejected` nunca é promovida por nova validação.

### 10.3 Verificação estrutural

Artefatos presentes e com SHA-256 igual ao registrado; schemas exatos; identificadores; `action_id` contíguo desde zero; contagens iguais às da captura; `frames.parquet` reproduzido a partir do vídeo, do showinfo e dos relógios; `dataset.parquet` reproduzido pela ressincronização de frames e ações; `actions.jsonl` igual a `actions.parquet`; produtores encerrados, vídeo encerrado por `q` e sincronização consumida por inteiro. Evidência ausente ou contraditória reprova. Force Feedback ausente ou comprometido não reprova.

### 10.4 Limites preliminares de qualidade (alvo de 60 FPS)

São critérios operacionais, não conclusões sobre a frequência ideal de treinamento. Ficam registrados na evidência da sessão; revalidar usa os mesmos.

| Critério | Limite |
|---|---|
| FPS efetivo | >= 57 |
| Intervalo entre frames P95 / P99 / máximo | <= 20 / 25 / 100 ms |
| Intervalos zero e regressões temporais | 0 |
| FPS em qualquer janela deslizante de 1 s | >= 54 |
| Frequência dos snapshots | >= 118 Hz |
| Jitter absoluto P95 / P99 | <= 2 / 5 ms |
| Deadlines perdidos | <= 1% |
| Latência kernel→recorder P95 / P99 | <= 5 / 10 ms |
| Frames temporalmente inválidos | <= 1% |
| `delta_ns` em amostra válida | nunca positivo |
| Relógio | confiável, sem lacuna de amostragem acima de 5 s |

Janela local: avaliada a cada frame somente depois de decorrido 1 s desde o primeiro; a primeira janela completa cobre o início. Sessão sem janela completa ou sem eventos para medir latência reprova. Conteúdo visual repetido (`duplicate_frame`) é informativo e não reprova.

Percentis usam histograma com resolução de 1 µs até 100 ms (100 µs até 10 s), sempre pela borda superior do balde: nunca ficam abaixo do exato, e a decisão é exata para limites múltiplos de 1 µs.

### 10.5 annotations.jsonl

Um objeto JSON por linha, sem campos extras:

```json
{"type": "exclusion", "session_id": "...", "start_ns": 0, "end_ns": 1, "reason": "...", "origin": "...", "status": "candidate|confirmed|rejected"}
{"type": "review", "session_id": "...", "status": "pending|approved", "origin": "..."}
```

Tempos em CLOCK_MONOTONIC, início inclusivo e fim exclusivo, comparados com `capture_ns`. Intervalos não `rejected` não podem se sobrepor nem sair da sessão (do primeiro `capture_ns` ao último mais um intervalo nominal). No máximo um registro de revisão. Arquivo inválido bloqueia a elegibilidade. `confirmed` exclui frames; `candidate` bloqueia até ser resolvido. Anotações não alteram vídeo, tabelas, `valid` nem o resultado técnico.

O acionamento do botão de reinício (`BTN_WEST`) aparece no relatório como marcador candidato. Não cria intervalo: não indica início nem fim do trecho inadequado.

### 10.6 Sessões legadas (1.3)

Usam o relatório provisório como evidência, sem somas de verificação. Podem ser tecnicamente aprovadas, mas nunca são elegíveis (`legacy_session_without_checksums`), e a validação não escreve nelas.

## 11. Revisão I4-R1 da extensão 1.4 (aditiva)

`schema_version` continua `"1.4"`: não há sessão real 1.4 anterior a esta revisão. Onde divergir da seção 10, vale esta.

### 11.1 Aprovação semântica vinculada ao conteúdo

O registro `review` com `status: approved` precisa de `content_digest` igual ao `semantic.content_digest` do relatório. Canonicalização `neuropilot-semantic-v1`: SHA-256 do JSON UTF-8, chaves ordenadas, separadores `,` e `:`, sem escape ASCII, de:

```json
{"artifacts": {"frames.parquet": "<sha256>", "session.mp4": "<sha256>"}, "canonicalization": "neuropilot-semantic-v1", "exclusions": [[start_ns, end_ns, "status", "reason", "origin"]], "session_id": "..."}
```

`exclusions` inclui todos os intervalos (também `candidate` e `rejected`), em ordem crescente. O registro de revisão e o digest ficam de fora. Digest ausente ou diferente deixa a revisão `pending` (`semantic_review_stale`). A validação nunca cria nem atualiza aprovação.

### 11.2 Rejeição estrutural terminal

Recorder e `validate` publicam pela mesma função. Rejeição estrutural confirmada é gravada em `rejection.json` e em `terminal_rejection` (metadata e relatório), mesmo com `--output-dir` ou `--annotations`; qualquer uma das três cópias mantém a sessão inelegível. `session_status` `completed` passa a `rejected`; `failed`, `interrupted` e `rejected` são preservados. A decisão local é gravada antes de qualquer acesso ao `--output-dir`; falha de exportação é reportada com saída 1 e não a reverte. Na rejeição terminal os três registros são gravados, `rejection.json` primeiro, e a falha de um não impede os demais. `report` recusa relatório inconsistente com o marcador ou com o metadata. Reprovação só por qualidade, revisão pendente e anotação inválida não são terminais. Falha de execução do validador (E/S, memória, processo) aparece em `execution_errors`, bloqueia aquela execução e não é terminal; nela, só artefato ausente ou SHA-256 divergente é persistido.

### 11.3 Evidência obrigatória

Todos os campos de `capture_evidence.json`, todos os campos de `validation_config`, os indicadores de encerramento e desconexão e os SHA-256 de todos os artefatos, inclusive `_showinfo_frames.jsonl` e `recorder.log` (fechado antes do hash). Nenhum campo ausente recebe padrão. `disconnected=false` com `disconnect_ns` preenchido é contradição. `feedback.parquet` continua isolado.

### 11.4 Cobertura de relógio

Pelo menos duas amostras, estritamente crescentes; a primeira em ou antes do primeiro `capture_ns` e a última em ou depois do último; intervalo entre amostras de no máximo 1,5 s (1 Hz nominal com 0,5 s de folga de agendamento). Os limites de 5 s e 2 ms do ClockMapper não mudam e não substituem a cobertura.

### 11.5 Grupo de eventos incompleto

Eventos sem `SYN_REPORT` no encerramento geram a perda `incomplete_syn_group` (até 32 eventos originais retidos na evidência). Não viram estado nem ação, e a sessão é rejeitada.

### 11.6 Limites numéricos

Decisão em ns e contagens, nunca nos valores arredondados. A evidência passa a ter `snapshot_abs_jitter_ns`. Valores não finitos, booleanos, negativos ou de tipo errado reprovam. Os valores da seção 10.4 são o máximo de folga: a configuração pode endurecer, nunca afrouxar; `target_fps=60` e janela de 1 s são fixos; `max_invalid_ratio` em [0, 0,01].

### 11.7 Compatibilidade

Sessão que declare 1.3 (metadata ou evidência) nunca é elegível. Só sessões 1.4 são escritas pela validação; 1.3 pura e versões desconhecidas ficam intactas. Sessões 1.3 sem `capture_evidence.json` usam o relatório provisório; o jitter em ms é tratado pelo limite superior (+0,5 µs). Sessão 1.4 sem os campos desta revisão é rejeitada.

### 11.8 Force Feedback

Arquivo esperado ausente, hash ou schema incompatível, contagem ou identificadores divergentes resultam em `status: compromised`, com o motivo, `events_observed: null` e `events_declared` preservado. Não bloqueia o Behavioral Cloning.

## 12. Extensão 1.5: edição física destrutiva (E4-I4)

### 12.1 Substituição de requisito

Registro formal, autorizado pelo responsável em 14/12/2026. **Substitui**, somente para sessões editadas por confirmação humana, a imutabilidade dos brutos (seções 6 e 11) e a regra de que a exclusão semântica não altera vídeo nem tabelas (10.5). **Justificativa:** a curadoria por máscara, rejeitada na validação humana, mantinha no disco e nos artefatos o conteúdo que o responsável mandou remover e não liberava espaço.

Antes da confirmação nada é apagado. Depois da publicação não existe cópia do que foi removido: a exclusão é definitiva. `annotations.jsonl` continua aceito para marcações e revisão.

### 12.2 Sessão editada

`metadata.json` e o relatório passam a `schema_version = "1.5"`. `capture_evidence.json` permanece o da captura (1.4), com as contagens e os SHA-256 originais; seus hashes não guardam conteúdo. Os schemas Parquet não mudam. `clock_samples.jsonl` é mantido inteiro. Os demais artefatos são reescritos só com o que foi mantido; `recorder.log` perde as linhas `showinfo` dos frames removidos; `feedback.parquet` e `actions.jsonl` são filtrados.

`edit_manifest.json` descreve a sessão: `segments` (`first`, `count`, `source_first`, `start_ns`, `end_ns`, `source_pts_ns`, `pts_ns`, `context_action_ids`), `counts`, `original` (contagens, bytes e hashes), `operations` (método, configuração, PSNR, contagens removidas; sem dados descartados) e `checksums` dos artefatos.

| Valor | Na sessão editada |
|---|---|
| `frame_id` | Renumerado, contíguo desde 0; o original sai de `source_first` |
| `capture_ns`, timestamps de origem e de controle | Originais, sem alteração |
| `pts_ns` | Tempo de reprodução editado: a lacuna do corte vira um intervalo nominal |
| `action_id` | Original; passa a ter lacunas |
| `feedback_id` | Renumerado |

### 12.3 Segmentos

Cada trecho contínuo é um segmento. Fronteira de edição não é falha de captura nem transição do ambiente: janelas temporais, médias ponderadas por tempo, variação de comandos e traçados não a atravessam (`iter_eligible_segments`). Consumidor de treinamento deve criar sequências por segmento.

Os critérios da seção 10.4 não mudam. Cadência, janela local, frequência de snapshots e proporção de frames inválidos valem em cada segmento; latência kernel→recorder continua medida sobre a sessão. Consequência: segmento menor que cerca de 1 s não tem cadência local e a edição é recusada sem alterar nada. Jitter e deadlines perdidos vêm da evidência original da captura inteira e não são recalculados por segmento.

### 12.4 Estado de fronteira

Para reconstruir os comandos no início de um segmento, `actions.parquet` mantém o menor conjunto de registros anteriores (grupos `SYN_REPORT` inteiros), além dos botões ainda pressionados e últimos valores de outros eixos, que reproduz exatamente as amostras originais. Esses registros são listados em `context_action_ids`: são contexto de sincronização, não amostras, e nenhum frame descartado é associado a eles. Eixos e botões no primeiro frame valem o que valiam na gravação. Eventos ocorridos dentro dos trechos removidos são apagados; só o estado que persiste deles pode aparecer como contexto.

### 12.5 Vídeo

Corte exato por frame, sem mover limites para keyframes, sem mudar resolução nem FPS. Stream copy só ao remover o final de uma sessão nunca editada e sem B-frames, com `framemd5` idêntico. Nos demais casos o trecho mantido é recodificado com encoder e parâmetros da própria gravação (`metadata.video_config`), o que causa uma geração de perda (PSNR registrado; abaixo de 30 dB em qualquer frame a edição é recusada, como prova de correspondência, não como critério científico) e usa a GPU. Recodificações sucessivas acumulam perda. O processo confere PTS e número de pacotes, para que edit list não esconda frames.

### 12.6 Publicação

A versão nova é montada fora da sessão, validada por inteiro pelo validador oficial e trocada atomicamente com a antiga (`renameat2`), que então é apagada. Só é publicada se resultar elegível; confirmação humana não torna sessão alguma elegível. Sessão reprovada apenas por qualidade localizada pode ser aparada; rejeição estrutural, falhas de integridade, perdas ou interrupções continuam não editáveis. Após queda, o que sobrar na área temporária é apagado na partida do Explorer. A garantia cobre os arquivos da sessão, não o apagamento seguro dos blocos no disco nem cópias feitas fora dela.
