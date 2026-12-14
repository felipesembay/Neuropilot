# E4-I4 — Proposta de edição física de sessões

Estado: **proposta, aguardando autorização**. Nada foi implementado.
Sessão de referência: `20261213-162128` (lida sem alteração; cortes testados apenas em cópias temporárias, já apagadas).

## 1. Diagnóstico da implementação atual

| Pergunta | Resposta | Evidência |
|---|---|---|
| Frames excluídos saem do MP4? | Não | 3.611 frames decodificáveis; `curation_store.persist` só grava `annotations.jsonl` |
| Registros saem dos Parquet? | Não | `frames` 3.611, `dataset` 3.611, `actions` 15.832 linhas |
| O que a curadoria altera? | `annotations.jsonl`, `metadata.json`, `quality_report.json`, marcador temporário e `.sessions-explorer/audit.jsonl` | `curation_store.transact`, `publish_verdict` |
| Físicos x elegíveis | 3.611 x 2.515 (1.096 mascarados) | Intervalo confirmado `[4235169137090, 4253424082742)` |
| Espaço recuperado | **0 bytes** | Nenhum artefato encolhe |
| Sincronização | Cada frame recebe o último estado de controle conhecido (`capture_ns`, relógio monotônico). `pts_ns` liga o frame ao vídeo | `sync.synchronize_stream`; o validador reconstrói `frames.parquet` e `dataset.parquet` e exige igualdade |

**Consumidores de IDs, tempos, hashes e manifestos:** validador (`check_*`), `iter_eligible_frames` e `eligible_frame_snapshot` (usados só por testes; não há carregador de treinamento), catálogo, Analytics, Timeline, Replay (índice `frame_id` = posição no vídeo), curadoria (`Document` exige `frame_id` contíguo e tempos crescentes), CLI, `content_digest` e os SHA-256 de `capture_evidence.json`.

## 2. Inventário (sessão de referência, 210.603.439 bytes)

| Artefato | Bytes | Conteúdo do trecho descartado | Ação proposta |
|---|---:|---|---|
| `session.mp4` | 196.071.440 | imagem | cortar |
| `actions.jsonl` | 12.336.801 | comandos | filtrar por tempo |
| `actions.parquet` | 758.973 | comandos, botões | filtrar por tempo |
| `recorder.log` | 430.973 | uma linha `showinfo` por frame | filtrar as linhas por frame |
| `_showinfo_frames.jsonl` | 385.267 | PTS e checksum por frame | filtrar e renumerar |
| `dataset.parquet` | 384.983 | alvos | reconstruir por segmento |
| `frames.parquet` | 205.924 | índice | filtrar, renumerar |
| `feedback.parquet` | 2.508 | eventos FF | filtrar |
| `quality_report.json`, `metadata.json` | 15.243 | contagens, FPS, perdas | regenerar |
| `clock_samples.jsonl` | 6.076 | só pares de relógio | manter inteiro (cobertura exigida) |
| `capture_evidence.json` | 4.881 | contagens e hashes, sem dados | manter como registro da gravação original |
| `annotations.jsonl` | 370 | intervalos | remover após aplicar |

Fora da sessão: a lixeira ocupa cerca de 3,1 GB. Mover para a lixeira não libera espaço; só a exclusão definitiva libera. Caches em memória (frames, índice) precisam ser invalidados.

## 3. Arquitetura da edição física

### 3.1 Vídeo (medido)

O vídeo não tem B-frames e tem um keyframe a cada 60 frames.

| Teste | Resultado |
|---|---|
| Stream copy removendo o final (0–2514) | 2.515 frames; pixels e PTS **idênticos**; 185.663.977 bytes |
| Stream copy começando fora de keyframe | **100 pacotes no arquivo, 70 exibidos.** Os 30 "cortados" continuam gravados. Inaceitável |
| Recodificação com o perfil do recorder (NVENC p2, `ll`, CQ 21), removendo 600–1199 | 142.669.452 bytes; PSNR médio 49,8 dB, mínimo 45,9 dB |

Regra proposta:

1. Se todo segmento mantido **começa em keyframe**, usar stream copy (sem perda). O fim pode ser qualquer frame.
2. Caso contrário, recodificar o vídeo inteiro uma vez com o perfil do recorder (`h264_nvenc`; `libx264` como alternativa explícita, nunca automática).

Depois do corte, conferir: número de pacotes igual ao de frames decodificados, igual ao esperado; PTS; e comparação visual por frame com o original antes de apagá-lo.

Não recomendo recodificar só o GOP da fronteira e concatenar: parâmetros diferentes no mesmo fluxo são frágeis. A concatenação por stream copy de vários segmentos alinhados ainda não foi testada.

**Economia esperada é modesta em cortes como o A:** remover 30% dos frames libera 10,4 MB (5,3%), porque a área de trabalho é quase estática.

### 3.2 Tabelas e comandos

- Seleção por frames; limites convertidos para `capture_ns` `[início, fim)`, como hoje.
- `frame_id` é renumerado (0..N−1) e `source_frame_id` guarda o original. `capture_ns` **nunca** é reescrito.
- `actions`: manter as linhas com `timestamp_ns` dentro dos segmentos, sem partir grupos `SYN_REPORT`. Manter `action_id` original (contíguo dentro do segmento).
- **Fronteira:** o estado dos eixos no primeiro frame de um segmento vem de uma linha anterior ao corte. Guardar somente essa última linha de estado, e o último evento de cada botão, marcados `carried_over=true`. São registros originais, nada é inventado. É a única informação do trecho descartado que permanece.
- `dataset.parquet` é reconstruído por segmento. Teste obrigatório: os quatro eixos, `action_ns` e `delta_ns` de cada frame mantido iguais aos originais.

### 3.3 Contrato (schema 1.5)

Novo `edit_manifest.json`, sem dados descartados: segmentos (frames originais, `capture_ns`, PTS novo e original), contagens originais e finais, hashes dos artefatos originais e novos, método de corte, parecer técnico do original e data.

`capture_evidence.json` não é editado. Para sessões 1.5, o validador confere os artefatos contra o manifesto e avalia **os mesmos limites** por segmento. Sem isso, a lacuna do corte reprovaria FPS, intervalo máximo e frequência de snapshots.

Como o original deixa de existir, só se edita sessão com parecer técnico **aprovado**, obtido por validação completa imediatamente antes.

## 4. Publicação recuperável

1. Travar: gravação inativa, trava exclusiva da sessão, vaga de validação.
2. Validar o original.
3. Montar a sessão nova em `data/.sessions-explorer/staging/<id>/` (mesmo sistema de arquivos).
4. Validar a sessão nova por inteiro, inclusive contra o original. `fsync` de arquivos e diretórios.
5. Trocar os dois diretórios com `renameat2(RENAME_EXCHANGE)`: uma única operação atômica (testada neste ext4).
6. Apagar o diretório antigo, agora em `staging`, e gravar o registro leve de auditoria.

Na inicialização: se `staging/<id>` contém a versão nova não publicada, descartá-la; se contém a antiga já substituída, apagá-la. Falha antes do passo 5 preserva a sessão anterior; depois dele, a nova está completa. Espaço temporário: até o tamanho da sessão (há 141 GB livres).

A remoção libera os blocos, mas não é apagamento forense em SSD.

## 5. Descontinuidades

- `segment_id` em `frames` e `dataset`; lista de segmentos no manifesto.
- O vídeo recebe PTS contínuo e reproduz sem pausa. `capture_ns` mantém o salto real.
- O acesso oficial passa a entregar **sequências por segmento**, de modo que uma janela temporal não possa atravessar um corte.
- A Timeline marca as fronteiras; a variação e a cadência não são calculadas através delas.
- Editar novamente preserva os cortes anteriores e acrescenta os novos.

## 6. Impactos

| Componente | Mudança |
|---|---|
| Validador | caminho 1.5, por segmento (**alteração autorizada necessária**) |
| Schemas | `segment_id`, `source_frame_id`, `carried_over`, manifesto |
| `iter_*` | entregar segmentos; recusar manifesto inconsistente |
| Curadoria | editor passa a publicar arquivos; desaparecem os modos Original/Curado e as máscaras |
| Replay, Timeline, Analytics | ler `segment_id`; invalidar caches |
| Sessões 1.4 | continuam legíveis; são convertidas só quando editadas |
| Intervalos `candidate` e `rejected` | existem só durante a edição |

Interface: selecionar por arraste, **Excluir** ou **Manter só a seleção**, prévia imediata, desfazer e restaurar locais. Ao salvar: frames e duração removidos, registros afetados, bytes estimados, se haverá recodificação, e confirmação explícita de que é irreversível. "Excluir sessão" definitiva = lixeira seguida de exclusão, em um só diálogo.

## 7. Plano de testes (somente cópias temporárias)

| Cenário | Critério |
|---|---|
| A, excluir 2515–3610 | MP4 com 2.515 pacotes e 2.515 frames decodificados |
| B, manter 0–2514 | mesmos hashes de dados que A |
| C, corte no meio | eixos por frame iguais ao original; 2 segmentos; nenhuma janela atravessa |
| D, vários cortes | o mesmo para cada segmento; reedição |
| E, falhas | `SIGKILL` em cada passo e disco cheio: sessão antiga íntegra ou nova íntegra |
| F, economia | bytes antes e depois por artefato; nenhum resto em `staging` |
| G, consumo | só frames e comandos mantidos; sem referências órfãs |
| H, reabrir | Replay, hashes, revisão e ausência de 409 inesperado |

## 8. Dependências

Nenhuma. FFmpeg 6.1.1 (`h264_nvenc`, `libx264`), PyArrow e Linux já presentes.

## 9. Riscos

- Irreversível: um erro do editor perde dados. Mitigação: validação antes da troca.
- Recodificação perde qualidade e acumula em reedições.
- Sem o original, não há como revalidar com critérios futuros nem reproduzir o dataset.
- Recodificar usa a GPU: bloquear durante gravação.
- Hoje cada leitura de sessão elegível decodifica o vídeo (cerca de 0,5 s por segundo gravado). Proposta opcional: validação completa na publicação e conferência de SHA-256 nas leituras.
- Os documentos oficiais contradizem o novo requisito (ver abaixo).

## Decisões que preciso de você

1. **Documentos.** `SPEC.md` §6 manda preservar vídeo e eventos originais; `DATASET.md` §6 manda manter os brutos imutáveis e §10.1 não editar a evidência. Autoriza emendar (schema 1.5)?
2. **Validador.** Autoriza o caminho por segmento, sem mudar nenhum limite?
3. **Cortes.** Exatos, recodificando quando preciso (recomendado), ou arredondar o início de cada segmento ao próximo keyframe (sempre sem perda, descarta até 59 frames a mais por corte)?
4. **Aprovação.** Unir "salvar" e "concluir revisão" numa única confirmação (recomendado)?
5. **Sessões reprovadas.** Ficam só com descarte (recomendado) ou também podem ser aparadas?
6. **Fronteira.** Aceita guardar a última linha de estado anterior ao corte?

Observação: no quadro 2514 a barra do sistema já aparece. O cenário A o mantém; para retirá-lo, excluir de 2514 em diante.

## Desvios na implementação

- Sem colunas novas (`segment_id`, `source_frame_id`, `carried_over`): segmentos e contexto ficam em `edit_manifest.json`, e os schemas Parquet não mudam.
- Latência kernel→recorder é avaliada na sessão inteira, não por segmento (um segmento sem comandos do operador não tem o que medir).
- Contrato final em DATASET.md seção 12.
