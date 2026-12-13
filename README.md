# NeuroPilot

O NeuroPilot tem como objetivo pilotar autonomamente um drone no simulador FPV a partir de imagens do jogo e demonstrações humanas. O critério principal de sucesso é completar uma avaliação de voo em loop fechado no próprio simulador, sem intervenção humana.

**A pilotagem autônoma ainda não existe.** Até a v0.3.0 o projeto grava e valida demonstrações; não há modelo treinado.

## Estado

| Etapa | Entrega | Situação |
|---|---|---|
| 01 | Auditoria e ambiente isolado | Concluída |
| 02 | Controle virtual no FPV | Concluída (v0.2.0) |
| 03 | Data Recorder | Concluída (v0.3.0), com ressalvas |
| 04 | Dataset Explorer | Próxima etapa, não iniciada |
| 05 em diante | Behavioral Cloning, piloto autônomo e evolução | Não iniciadas |

## Arquitetura do Data Recorder

O recorder é passivo: lê o controle físico sem `grab` e não envia comandos. Trabalha em duas fases:

- **Captura:** FFmpeg (`x11grab` + `h264_nvenc`, 60 FPS), eventos e snapshots do controle a 120 Hz, Force Feedback e amostras de relógio.
- **Processamento:** correspondência individual entre frames e PTS, conversão `CLOCK_REALTIME` → `CLOCK_MONOTONIC`, sincronização causal (nunca usa comando posterior ao frame), tabelas Parquet e validação definitiva.

Código em [`src/neuropilot/recorder/`](src/neuropilot/recorder/).

| Módulo | Responsabilidade |
|---|---|
| `session.py`, `cli.py` | Ciclo da sessão e linha de comando |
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

Códigos de saída: `record` 0 concluída, 3 rejeitada, 4 falha, 5 interrompida; `validate` 0 elegível, 6 aprovada e não elegível, 3 rejeitada; 1 erro.

## Dataset (schema 1.4)

Cada sessão em `data/sessions/<id>/` (não versionada) contém `session.mp4`, `frames.parquet`, `actions.parquet`, `dataset.parquet`, `feedback.parquet`, `actions.jsonl`, `clock_samples.jsonl`, `metadata.json`, `capture_evidence.json`, `quality_report.json`, o log e a saída `showinfo` do FFmpeg.

Contrato completo em [DATASET.md](DATASET.md). Aprovação técnica não basta para treinamento: exige também revisão semântica aprovada, vinculada ao conteúdo por digest em `annotations.jsonl`. Consumidores do dataset devem usar `eligible_for_training` e respeitar a rejeição terminal.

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

169 testes. Usam controle e vídeo simulados e, em alguns casos, FFmpeg com fonte sintética; não substituem o teste no jogo.

## Limitações

- O atraso físico entre a imagem renderizada e o timestamp de captura não foi medido.
- A validação sob carga gráfica elevada com movimento é limitada.
- Perder o foco do jogo pode repetir frames.
- Force Feedback registra a ocorrência de comandos, sem intensidade nem duração, e não identifica colisões.
- O vídeo grava tudo que está na região, inclusive o chat do jogo.
- A rejeição de sessão não é assinada criptograficamente.

## Documentos oficiais

- [SPEC.md](SPEC.md): objetivo, arquitetura e critérios de avaliação.
- [ROADMAP.md](ROADMAP.md): etapas e requisitos de aprovação.
- [DATASET.md](DATASET.md): contrato do dataset.
- [AGENTS.md](AGENTS.md) e [CLAUDE.md](CLAUDE.md): orientação dos agentes.
- [Notas da v0.3.0](docs/release_notes_v0.3.0.md)
- [Auditoria do ambiente](docs/environment_audit.md) e [validação do controle virtual](docs/virtual_controller_validation.md).
