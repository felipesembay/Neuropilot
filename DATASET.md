# NeuroPilot — Contrato do dataset híbrido

Versão 1.0. Parâmetros abaixo são valores iniciais a validar no hardware e no jogo.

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
Manter arquivos brutos imutáveis. Gerar dataset derivado de modo reproduzível. Não armazenar pixels diretamente no DataFrame; carregar frames do vídeo ou cache derivado. Separar sessões completas em treino, validação e teste antes de criar sequências. Não atravessar fronteiras de sessões, resets ou lacunas inválidas. Excluir menus e trechos não pilotáveis mediante regra documentada.
