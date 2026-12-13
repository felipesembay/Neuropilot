# Plano de implementação do I4

Referência para transições entre agentes. Consolida somente decisões já aprovadas.

## Baseline

I1, I2 e I3 aprovados com ressalvas; I3-R1 concluído e reauditado. I4-A autorizado; I4-B aprovado somente em condições controladas (2026-12-12); I4-C aprovado (2026-12-12); I4-D implementado (2026-12-12); auditoria do Codex apontou 1 P0, 5 P1 e 1 P2; I4-R1 reauditado (restou o P1-01); I4-R2 aprovado; **I4 aprovado oficialmente (2026-12-12)**. I5 aprovado e **Etapa 03 concluída** (2026-12-12), com ressalvas e pendências registradas em data_recorder_validation.md. Etapa 04 não iniciada.

## Arquitetura aprovada

Duas fases:

- **Fase A, tempo real:** captura de vídeo, eventos e snapshots do controle e amostras de relógio. Sem sincronização nem decisão de elegibilidade durante a captura.
- **Fase B, offline:** correspondência de frames, conversão de relógios, sincronização causal, escrita das tabelas e decisão de elegibilidade.

## Componentes reutilizáveis e responsabilidades

Todos em `src/neuropilot/recorder/`.

| Módulo | Responsabilidade |
|---|---|
| `config.py` | Calibração; `VideoConfig` (perfil do I1), `ControllerConfig`, `ClockSamplingConfig`, `StorageConfig`, `SessionPaths`, `SessionState`, `RecorderConfig` |
| `controller.py` | `PhysicalControllerRecorder`: captura, canal crítico limitado, indicador persistente |
| `sync.py` | `ClockMapper`, `build_frame_records`, `synchronize_stream`, `SyncMetrics` |
| `integrity.py` | `IntegrityLedger`: perdas limitadas em memória, sem ocultar falha |
| `contracts.py` | Serialização de `clock_samples.jsonl`, regra de elegibilidade, interfaces `ActionSource`, `ClockSampleSink`, `FrameSource`, `DatasetSink` |

## Decisões técnicas aprovadas

- DATASET.md 1.1, extensão aditiva (seção 7 do contrato).
- `SYN_DROPPED` rejeita a sessão inteira; ressincronização é só diagnóstica.
- Alvos null quando `valid=False`; sessão rejeitada fica inelegível.
- Tolerância inicial showinfo ↔ ffprobe: 10 µs no PTS relativo.
- Relógios a 1 Hz ou mais; interpolação máxima de 5 s (configurável); amostras originais permanentes em `clock_samples.jsonl`.
- Armazenamento: 10 GiB para iniciar, interrupção segura abaixo de 5 GiB; estimativa por duração sem valor de garantia.
- Incerteza máxima de conversão: 2 ms.
- Desconexão do controle torna a sessão inelegível.

## Pendências da reauditoria I3-R1

| # | Requisito | Situação |
|---|---|---|
| 1 | Consumir somente com `drain_records()` | Interface definida (`ActionSource`); integração pendente |
| 2 | Drenagem final após `stop()` | Integração pendente |
| 3 | Instanciar `SyncMetrics` | Exigido pela regra de elegibilidade; integração pendente |
| 4 | Consumir `synchronize_stream()` por inteiro | Idem |
| 5 | Verificar `session_valid` após o consumo | Idem |
| 6 | Sem publicação prematura de sessão elegível | Interface `DatasetSink.publish`; integração pendente |
| 7 | Amostrar relógios a 1 Hz ou mais | `ClockSamplingConfig` valida; amostrador pendente |
| 8 | Interpolação máxima de 5 s | Feito (I4-A) |
| 9 | `action_id` começando em zero | Feito no `sync.py` (padrão); não desativar na integração |
| 10 | Preservar PTS real do vídeo | Interface `FrameSource`; integração pendente. `build_frame_records` ainda aceita `pts_raw=None` |
| 11 | Rejeição integral por `SYN_DROPPED` | Feito (I4-A) |
| 12 | Limites de memória e indicadores persistentes | Feito (I4-A) para `integrity_loss_events` e `_critical_records` |

## Subincrementos

Ordem: I4-A, I4-B, I4-C, I4-D. Cada um exige autorização própria.

## I4-A — Pendências e contrato

ClockMapper (teto de interpolação e incerteza final), limites de memória, indicador persistente, política de `SYN_DROPPED`, DATASET.md 1.1, interfaces e testes.

**Aceite:** casos de 60, 600 e 3600 s rejeitados; limites exatos testados; saturação visível e limitada; rejeição irreversível; testes anteriores preservados. **I4-A aprovado pelo responsável em 2026-12-12**, após I4-A-R1 (inclusive A1-B, R1-01 e R1-02) e verificação independente final do Codex: 93/93 testes. I4-B autorizado em 2026-12-12.

## I4-B — Vídeo e persistência

**Objetivos:** captura de vídeo, descoberta da região, amostragem dos relógios, correspondência temporal dos frames e persistência incremental.

**Componentes:** `recorder/window.py`, `recorder/video.py`, `recorder/storage.py` e configurações aditivas.

### Captura de vídeo
Reutilizar a configuração do I1. Comando exato: seção 8 de `docs/data_recorder_validation.md`; referência de experimentos: `scripts/diagnose_video_timing.py`.

- FFmpeg `x11grab`, H.264 NVENC, resolução original configurável, alvo de 60 FPS.
- `preset p2`, `tune ll`, `bf 0`, `g 60`, `thread_queue_size 64`, `rc vbr`, `cq 21`.
- `fps_mode passthrough`, `enc_time_base -1`, `video_track_timescale 1000000`, MP4 fragmentado.
- Descoberta dinâmica da janela/região do simulador, com sobrescrita explícita por região ou `window-id`. O comando validado usa região; captura por `window-id` com este perfil não foi validada.
- Drenar `stderr` continuamente; persistir registros `showinfo` incrementalmente; preservar timestamps e timebases originais.
- Encerrar por `q`, com escalonamento SIGINT, SIGTERM, SIGKILL. Sem promessa de integridade após SIGKILL.
- Proibido: timestamps por `frame_id`/FPS, chegada ao `stderr` como instante de aquisição, CFR forçado.

### Correspondência dos frames
PTS reais via `ffprobe`; verificação individual `showinfo` ↔ `ffprobe`. Contagem igual e PTS relativos dentro de 10 µs são necessários, mas não provam identidade visual. Validar com referência visual controlada (barcode do I1). Testes reais de vídeo são propostos separadamente antes de executar.

### Relógios
`ClockSampler` com `sample_clock_pair()`, a 1 Hz ou mais, com amostras antes do início e após o encerramento. `clock_samples.jsonl` é permanente. Reutilizar `ClockMapper`.

### Persistência
PyArrow com schemas explícitos. Instalar `pyarrow==18.1.0` só no `.venv`, no início do I4-B, após confirmar wheel compatível; fixar em `requirements.txt` e executar `pip check`. Escrita incremental por lotes e leitura streaming, sem sessão inteira em memória; timestamps int64; ausentes como null.

### Critérios de aceite
- [x] Dependência instalada corretamente.
- [x] Schemas compatíveis com DATASET.md 1.2 (inclui `feedback.parquet`).
- [x] Round-trip Parquet aprovado.
- [x] Precisão int64 preservada.
- [x] Escrita e leitura incrementais funcionais.
- [x] `ClockSampler` funcional.
- [x] Correspondência individual dos frames: barcode em captura X11/NVENC aprovado em 2026-12-12 **somente em condições controladas** (simulador fechado). Sob carga: ver I5.
- [x] Falhas de FFmpeg e de escrita tratadas.
- [x] Testes anteriores preservados.

## I4-C — Orquestração e CLI

**Objetivo:** integrar os componentes anteriores em um recorder funcional e passivo.

**Componentes:** `recorder/session.py`, `recorder/cli.py`, `scripts/record_session.py`, `configs/recorder_default.json`.

### Fase A — tempo real
Capturar vídeo, eventos nativos do controle físico, snapshots a 120 Hz e relógios; persistir originais incrementalmente; monitorar filas, desconexões, subprocessos e disco. Controle exclusivamente passivo: não instanciar controle virtual nem enviar comandos ao simulador.

### Fase B — offline
Verificar o vídeo, extrair PTS reais, associar timestamps de origem, converter referências temporais, sincronizar, construir `dataset.parquet` e encaminhar para validação.

### Requisitos da reauditoria
- Consumir só com `drain_records()` e drenar novamente após `stop()`.
- Instanciar `SyncMetrics`; consumir `synchronize_stream()` até o fim, inclusive registros após o último frame.
- Manter a verificação de `action_id` iniciando em zero.
- Avaliar `session_valid` só após o consumo integral.
- Propagar os indicadores persistentes de perda.
- Impedir publicação prematura de sessão elegível.

### Sessões e encerramento
Estados: `recording`, `processing`, `validating`, `completed`, `rejected`, `interrupted`, `failed`. Conclusão operacional é distinta de elegibilidade. Arquivos temporários e publicação segura; preservar brutos de sessões rejeitadas.

Tratar duração configurada, SIGINT, SIGTERM, falha do FFmpeg, desconexão, overflow, falha de escrita, espaço insuficiente e exceções. Encerrar threads e subprocessos, fazer a drenagem final e fechar arquivos. Desconexão torna a sessão inelegível, mesmo fora do indicador de integridade.

### CLI
Subcomandos `devices`, `check`, `record`, `validate`, `report`. Duração, nome e região configuráveis; contagem regressiva em terminal interativo. Interações físicas: fornecer o comando para o responsável executar.

### Critérios de aceite
- [x] Pipeline integrado com fontes simuladas.
- [x] Estados e transições coerentes.
- [x] CLI funcional.
- [x] Encerramento seguro demonstrado.
- [x] Overflow no último registro detectado.
- [x] Falhas posteriores ao último frame detectadas.
- [x] Desconexões tratadas (sessão inelegível).
- [x] Sem threads ou subprocessos residuais.
- [x] Nenhuma sessão elegível publicada prematuramente.

## I4-D — Validação integrada

**Objetivo:** validar de forma independente os artefatos e consolidar a elegibilidade.

**Componentes:** `recorder/validator.py`, testes de integração, documentação de uso.

### quality_report.json
Quando aplicável: duração; frames capturados e decodificados; FPS efetivo; intervalos entre frames; regressões, lacunas e duplicações; correspondência `showinfo` ↔ PTS; frequência do controle; jitter dos snapshots; deadlines perdidos; latência kernel → usuário; eventos nativos; overflows; `SYN_DROPPED`; desconexões; confiabilidade da conversão temporal; distribuição de `delta_ns` e `control_age_ms`; frames válidos e inválidos e causas; resultado da sincronização; elegibilidade e motivos de rejeição. Distinguir métricas medidas, estimadas e indisponíveis.

### Memória
Eliminar o crescimento sem limite das listas de distribuição de `SyncMetrics` antes de concluir o I4 (cálculo incremental, memória limitada ou processamento offline). Documentar método e precisão de percentis aproximados. Sem dependências novas sem autorização.

### Validação e publicação
Aplicar `evaluate_session_eligibility()` ou equivalente aprovado. Sessão interrompida, incompleta ou rejeitada não é elegível. Definir critérios explícitos para lacunas de amostragem de relógio e proporção de frames inválidos. Não declarar precisão física comprovada.

### Critérios de aceite
- [x] Validador funcional.
- [x] `quality_report.json` completo.
- [x] Rejeição global garantida.
- [x] Nenhuma publicação prematura.
- [x] Persistência e integridade verificadas.
- [x] Consumo de memória controlado.
- [x] Integração ponta a ponta com fontes simuladas aprovada.
- [x] Todos os testes anteriores e novos aprovados.
- [x] CLI documentada.
- [x] Recorder pronto para validação experimental no I5.

Implementação: `recorder/validator.py`, `recorder/annotations.py`, `recorder/stats.py`, `tests/test_i4d.py`; contrato 1.4 (DATASET.md seção 10). Resultados em `docs/data_recorder_validation.md`. A marcação acima é da implementação; a aprovação depende da auditoria.

## Limitações transferidas

- Saltos pequenos de relógio podem ser indistinguíveis de deriva gradual.
- `acquisition_span_ns` mede, mas não elimina, a incerteza das consultas `absinfo`.
- Sincronização física ponta a ponta: não medida no I5; permanece como limitação conhecida.
- Desempenho e jitter medidos no I5; carga gráfica elevada com movimento ainda pouco validada.
- A elegibilidade depende da aplicação das regras no recorder integrado.

## Decisões sobre as divergências do I4-A

| # | Decisão | Situação |
|---|---|---|
| D1 | `action_id`, `action_ns`, `delta_ns` nullable | Aprovada; no contrato |
| D2 | Coluna `clock_reason: string nullable` | Aprovada; no contrato |
| D3 | Estado nunca observado é null, sem sentinela | Aprovada; corrigida no I4-A-R1 |
| D4 | Desconexão rejeita a sessão inteira | Implementada no I4-C (inclusive após o último frame) |

## I4-A-R1 — Obrigações para o I4-C

- `stop()` lança `ControllerShutdownError` se restar produtor ativo. Tratar como sessão `failed`, drenar para diagnóstico e tentar `stop()`/`close()` de novo; nunca publicar como elegível.
- Ler `stats()["integrity"]` somente após `stop()` retornar; `producers_stopped=False` reprova.
- Produtor morto por exceção é registrado desde o A1-B e reprova a sessão. `stop()` retorna normalmente nesse caso: consultar `termination_status` e `producer_failures`; `stop_requested` sem pedido do orquestrador indica encerramento iniciado pelo recorder (falha ou desconexão). Gravar `session_status=failed`.

## Restrições

- Somente o subincremento autorizado; parar e aguardar aprovação.
- Não modificar `tf_env`, CUDA, drivers, controle virtual nem documentos oficiais sem autorização.
- Sem commit, push ou force push sem autorização.
- Sem refatoração fora das pendências.

## Dependências

| Dependência | Momento | Situação |
|---|---|---|
| `pyarrow==18.1.0` | Início do I4-B, após confirmar wheel | Instalada no `.venv` (wheel `cp312-manylinux_2_28`); em `requirements.txt` |

Nenhuma outra (inclusive Pandas, NumPy, OpenCV) sem autorização.

---

## Possibilidade futura: Force Feedback (sem implementação)

Declarar suporte a Force Feedback no controle virtual para obter sinais auxiliares de recompensa no Reinforcement Learning. Hipótese não verificada: depende de a Steam encaminhar o rumble ao controle virtual e exige responder aos pedidos de upload do `uinput`. Requer autorização própria.

## Pendências do I4-B para o I4-C

- Encaminhar `EV_FF`/`EV_FF_STATUS` do produtor existente do controle para `feedback_record_from_event()` (sem segunda leitura do dispositivo), com fila limitada e contagem de perdas próprias; capturar as capacidades para `feedback_summary()`.
- Reprovar ou marcar a sessão com `VideoResult.ok=False`, `ClockSampler.stop()=False`, `FrameCorrespondenceError` ou `StorageError`.
- Monitorar `has_free_space()` e `VideoCapture.running` durante a gravação.
- Gravar `actions.parquet` durante a Fase A: o arquivo só fica legível após `close()`; queda abrupta perde o Parquet (decidir se um diário JSONL é necessário).
- `DatasetSink.publish`, `metadata.json` e a transição de estados.

## Validação real do I4-B (2026-12-12)

Duas execuções (ver `docs/data_recorder_validation.md`): a primeira, com o simulador aberto, falhou (27,98 FPS, 1 violação em `shift=0`); a repetição ociosa passou. **I4-B aprovado exclusivamente quanto ao pipeline em condições controladas.**

### Obrigações para I4-C/I4-D
- Monitorar o FPS efetivo.
- Definir critérios explícitos de elegibilidade por qualidade temporal. O limiar de lacuna de 100 ms, isoladamente, é insuficiente (28 FPS passou sem lacunas).
- Avaliar diário incremental `actions.jsonl` para eventos brutos (decisão preliminar).

### Transferido obrigatoriamente para I5

Resultado (2026-12-12): itens executados no I5, exceto o atraso entre timestamp de captura e conteúdo visual, que não foi medido.

- Validar a captura durante execução real do simulador.
- Medir simultaneamente GPU, NVENC, CPU e memória.
- Verificar a cadência efetiva durante a pilotagem.
- Avaliar o atraso entre timestamp de captura e conteúdo visual sob carga.
- Investigar eventuais limitações de desempenho.

## I4-C — Implementação (2026-12-12)

`recorder/session.py`, `recorder/cli.py`, `scripts/record_session.py`, `configs/recorder_default.json`, `tests/test_i4c.py`. Adições: fila de `EV_FF` no produtor do controle, `ActionJournal`, schema 1.3.

### Pendências para o I4-D
- `validator.py` e `quality_report.json` definitivo; `validate`/`report` deixam de ser provisórios.
- Critérios de elegibilidade temporal (FPS efetivo, P95/P99, intervalos acima de 1,5× o nominal) e de proporção de frames inválidos e lacunas de relógio; remover `awaiting_i4d_validation` só então.
- Limitar a memória das listas de `SyncMetrics` e das estatísticas do controlador (latência, jitter e intervalos de snapshot).
- Verificar coerência entre artefatos (contagens, ids, `actions.jsonl` × `actions.parquet`).

### Ainda não exercitado com hardware
Sessão completa com controle físico e x11grab/NVENC juntos; título real da janela do simulador no `window_name`.

