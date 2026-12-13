# NeuroPilot

O NeuroPilot tem como objetivo pilotar autonomamente um drone no simulador FPV a partir de imagens do jogo e demonstrações humanas. O critério principal de sucesso é completar uma avaliação de voo em loop fechado no próprio simulador, sem intervenção humana.

**A pilotagem autônoma ainda não existe.** O projeto grava, valida e cataloga demonstrações; não há modelo treinado.

## Estado

| Etapa | Entrega | Situação |
|---|---|---|
| 01 | Auditoria e ambiente isolado | Concluída |
| 02 | Controle virtual no FPV | Concluída (v0.2.0) |
| 03 | Data Recorder | Concluída (v0.3.0), com ressalvas |
| 04 | Dataset Explorer | Em andamento: E4-I1 e E4-I1.1 encerrados; E4-I2 não iniciado |
| 05 em diante | Behavioral Cloning, piloto autônomo e evolução | Não iniciadas |

## Arquitetura do Data Recorder

O recorder é passivo: lê o controle físico sem `grab` e não envia comandos. Trabalha em duas fases:

- **Captura:** FFmpeg (`x11grab` + `h264_nvenc`, 60 FPS), eventos e snapshots do controle a 120 Hz, Force Feedback e amostras de relógio.
- **Processamento:** correspondência individual entre frames e PTS, conversão `CLOCK_REALTIME` → `CLOCK_MONOTONIC`, sincronização causal (nunca usa comando posterior ao frame), tabelas Parquet e validação definitiva.

Código em [`src/neuropilot/recorder/`](src/neuropilot/recorder/).

| Módulo | Responsabilidade |
|---|---|
| `session.py`, `cli.py` | Ciclo da sessão e linha de comando |
| `lock.py` | Trava de gravação única |
| `video.py`, `window.py` | Captura de vídeo e região da tela |
| `controller.py` | Controle físico e Force Feedback |
| `sync.py` | Relógios e sincronização causal |
| `storage.py`, `contracts.py` | Artefatos, schemas e interfaces |
| `validator.py`, `integrity.py`, `stats.py`, `annotations.py` | Qualidade, elegibilidade e revisão semântica |

## Instalação

Requisitos de sistema: Linux com X11, GPU NVIDIA com NVENC, `ffmpeg`, `ffprobe`, `xwininfo`, Python 3.12 e permissão de leitura do dispositivo do controle em `/dev/input`. Validado em Ubuntu 24.04, RTX 4060 e ThrustMaster XB1.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

O controle reconhecido e a calibração são definidos no código de configuração. Outro controle exige ajuste e nova validação.

## Uso

Todos os comandos: `.venv/bin/python scripts/record_session.py <comando>`. Configuração padrão em [`configs/recorder_default.json`](configs/recorder_default.json) (`--config` para outra).

| Comando | Função |
|---|---|
| `devices` | Mostra o controle físico reconhecido |
| `check` | Verifica pré-requisitos sem gravar |
| `record` | Grava uma sessão (`--name`, `--duration`, `--countdown`) |
| `validate <sessão>` | Revalida (`--annotations`, `--output-dir`) |
| `report <sessão>` | Resume o relatório de qualidade |

```bash
.venv/bin/python scripts/record_session.py check
.venv/bin/python scripts/record_session.py record --name sessao01 --duration 30
.venv/bin/python scripts/record_session.py validate data/sessions/sessao01
```

A região capturada é a da janela com o título configurado (`--region`, `--window-id` e `--window-name` substituem). Nada pode cobrir a janela. `Ctrl+C` encerra com segurança e a sessão fica `interrupted`.

**Parada normal:** `kill -USR1 <PID do recorder>` durante a captura encerra com `stop_reason=operator_stop` e passa pela mesma validação de uma gravação que atinge a duração. Antes do primeiro frame o pedido aguarda; falhas e limites de segurança têm precedência. Durante a contagem regressiva, `SIGUSR1` cancela sem gravar. Sinais repetidos são ignorados. Com `duration_s` nulo na configuração a captura só termina por sinal ou limite de segurança.

**Trava compartilhada:** `record` mantém um `flock` em `data/.recorder.lock` durante toda a execução, pela CLI ou pelo dashboard. Uma segunda gravação é recusada com "Já existe uma gravação em andamento". O kernel libera a trava se o processo morrer; metadados antigos em `recording` não bloqueiam. A trava vale para a mesma cópia do repositório.

Códigos de saída: `record` 0 concluída, 3 rejeitada, 4 falha, 5 interrompida; `validate` 0 elegível, 6 aprovada e não elegível, 3 rejeitada; 1 erro.

## Dataset (schema 1.4)

Cada sessão em `data/sessions/<id>/` (não versionada) contém `session.mp4`, `frames.parquet`, `actions.parquet`, `dataset.parquet`, `feedback.parquet`, `actions.jsonl`, `clock_samples.jsonl`, `metadata.json`, `capture_evidence.json`, `quality_report.json`, o log e a saída `showinfo` do FFmpeg.

Contrato completo em [DATASET.md](DATASET.md). Aprovação técnica não basta para treinamento: exige também revisão semântica aprovada, vinculada ao conteúdo por digest em `annotations.jsonl`. Consumidores do dataset devem usar `eligible_for_training` e respeitar a rejeição terminal.

## Dataset Explorer

Catálogo local de sessões, com lixeira recuperável, gravação (duração fixa ou livre) e temas claro, escuro e sistema. Exige `requirements-explorer.lock` e Node.js para compilar a interface.

```bash
.venv/bin/pip install -r requirements-explorer.lock
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -B scripts/dataset_explorer.py
```

Abra <http://127.0.0.1:8765/> e encerre com Ctrl+C.

**Reinicie o backend após qualquer alteração** ou atualização do projeto: o Python não recarrega o código, mas a interface compilada é lida do disco, e um processo antigo falha com a interface nova. Depois recarregue a página. Fechar o servidor durante uma gravação a interrompe.

Detalhes e limitações em [docs/dataset_explorer_plan.md](docs/dataset_explorer_plan.md).

## Resultados experimentais

Oito sessões no simulador, detalhadas em [docs/data_recorder_validation.md](docs/data_recorder_validation.md):

- Seis aprovadas tecnicamente; uma rejeitada por cadência (repetição aprovada) e uma interrompida de propósito.
- Nas sessões aprovadas: 60 FPS, intervalo P99 <= 16,97 ms, controle a cerca de 120 Hz.
- Zero violações causais reportadas.
- Nenhuma sessão elegível para treinamento (revisão semântica não feita).

## Testes

```bash
.venv/bin/python -B -W error::ResourceWarning -m unittest discover -s tests -p 'test_*.py' -v
.venv/bin/python -m pip check
```

```bash
npm --prefix frontend test
npm --prefix frontend run test:e2e
```

No fechamento do E4-I1.1 (2026-12-13): 199 testes Python, 4 Vitest e 7 Playwright aprovados. Usam controle e vídeo simulados e, em alguns casos, FFmpeg com fonte sintética; não substituem o teste no jogo. A gravação real pelo dashboard foi validada pelo responsável.

## Limitações

- O atraso físico entre a imagem renderizada e o timestamp de captura não foi medido.
- A validação sob carga gráfica elevada com movimento é limitada.
- Perder o foco do jogo pode repetir frames.
- Force Feedback registra a ocorrência de comandos, sem intensidade nem duração, e não identifica colisões.
- O vídeo grava tudo que está na região, inclusive o chat do jogo.
- A rejeição de sessão não é assinada criptograficamente.
- Gravação iniciada pela CLI bloqueia o dashboard, mas não aparece no painel dele.
- O painel não mostra estado ao vivo do controle nem métricas de captura em tempo real.

## Documentos oficiais

- [SPEC.md](SPEC.md): objetivo, arquitetura e critérios de avaliação.
- [ROADMAP.md](ROADMAP.md): etapas e requisitos de aprovação.
- [DATASET.md](DATASET.md): contrato do dataset.
- [AGENTS.md](AGENTS.md) e [CLAUDE.md](CLAUDE.md): orientação dos agentes.
- [Notas da v0.3.0](docs/release_notes_v0.3.0.md)
- [Auditoria do ambiente](docs/environment_audit.md) e [validação do controle virtual](docs/virtual_controller_validation.md).
