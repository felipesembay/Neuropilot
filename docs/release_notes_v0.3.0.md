# v0.3.0 — Data Recorder

Conclui a Etapa 03. Grava demonstrações humanas no simulador FPV com vídeo e controle sincronizados e as valida. Não inclui pilotagem autônoma nem treinamento.

## Novidades

- Captura X11/NVENC a 60 FPS e controle físico passivo a 120 Hz, com Force Feedback.
- Sincronização causal e correspondência individual entre frames e PTS.
- Dataset em Parquet, schema 1.4, com SHA-256 dos artefatos.
- Validador definitivo: qualidade temporal, rejeição estrutural terminal e revisão semântica vinculada ao conteúdo.
- CLI `devices`, `check`, `record`, `validate`, `report`.
- Nova dependência: `pyarrow==18.1.0`.

## Validação

- 169/169 testes; `pip check` limpo.
- Auditoria independente: sete achados corrigidos e confirmados.
- Oito sessões experimentais no simulador; zero violações causais reportadas; interrupção por Ctrl+C validada.
- Nenhuma sessão experimental é elegível para treinamento.

## Ressalvas

- A primeira sessão de repouso foi rejeitada por cadência (P95 22,35 ms, P99 28,36 ms); a causa não foi comprovada.
- Pouca validação sob carga gráfica elevada com movimento.
- Latência física não medida.
- Force Feedback não identifica inequivocamente colisões.
- O chat do jogo aparece nos vídeos.

## Pendências para as próximas etapas

- Validar sob carga gráfica elevada antes da coleta extensa.
- Investigar a desativação do chat.
- Revisar intervalos com perda de foco, carregamento e reinícios.
- Fazer a revisão semântica das demonstrações.
- Tratar a latência física como limitação conhecida.
- Exigir dos consumidores do dataset os mecanismos oficiais de elegibilidade.
