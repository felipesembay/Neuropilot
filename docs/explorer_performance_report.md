# E4-PERF — desempenho do Dataset Explorer (14/12/2026)

Resultado do gate: **pendente de validação do responsável**.

## Causas comprovadas

1. **Catálogo revalidava por inteiro.** `catalog._inspect` chamava `validate_session` para cada sessão elegível em listagem, detalhes, curadoria e Analytics.
2. **Decodificação em uma thread.** Perfil de uma validação da `demo_002_freestyle` (18.010 frames): 109 s de 124 s no `ffprobe -show_entries frame=pts`. O mesmo caminho atende gravação, edição e validação.
3. **Fila na vaga de validação.** Cada leitura do catálogo tomava a trava exclusiva de `data/` com espera sem limite, por cerca de 2 minutos por sessão grande. Requisições concorrentes se enfileiravam; curadoria e lixeira recebiam "Sessão em uso".

## Investigação de deadlock

- Não encontrei aquisição aninhada da mesma trava no código do produto. O que existe no Explorer é a fila do item 3.
- Reproduzido em cópia temporária, com o código antigo: `lookup` bloqueia até o timeout quando outro descritor segura `data/`, inclusive sob `flock -s data <comando>`. Com o código novo responde em 5 ms.
- O travamento de mais de 13 min do benchmark do Codex é compatível com esse segundo caso (processo pai com trava compartilhada, filho pedindo exclusiva no mesmo diretório). Não tenho o comando original para comprovar o caminho travado.
- Ainda há espera sem limite na finalização da gravação (`session.py`), mantida de propósito: um timeout ali faria a gravação falhar. O catálogo deixou de disputar essa vaga.

## Correções

| Correção | Arquivo |
|---|---|
| `ffprobe -threads 0` na leitura de PTS | `src/neuropilot/recorder/video.py` |
| Catálogo usa o parecer publicado com conferência leve; não toma a vaga de validação | `src/neuropilot/explorer/catalog.py` |
| Tempos de cada etapa da finalização no console | `src/neuropilot/recorder/session.py` |
| Aviso "parecer publicado" e texto do novo motivo | `frontend/src/main.tsx`, `frontend/src/catalog.ts` |
| Testes ajustados ao novo contrato e dois novos | `tests/explorer/test_catalog.py`, `test_curation.py` |
| Frase desatualizada | `docs/dataset_explorer_plan.md` |

### Elegibilidade publicada e verificada

A tela mostra a elegibilidade **publicada**. Para afirmá-la, o catálogo exige: registros consistentes, sem rejeição terminal ou marcador pendente, tamanho de cada artefato igual ao do relatório, nenhum artefato modificado depois do parecer, digest semântico atual igual ao aprovado e trava compartilhada da sessão obtida sem espera.

A verificação integral permanece em publicação, aprovação, edição física, CLI, recuperação e consumo (`iter_eligible_frames`, não modificado). Schemas, critérios de qualidade, captura e sincronização não mudaram.

## Medições

Mesma máquina, cópias temporárias do acervo, `TestClient` no processo. Uma amostra por operação.

| Operação | Antes | Depois | Redução | Meta |
|---|---|---|---|---|
| Catálogo | 161,35 s | 0,023 s | 99,99% | ≤ 1 s |
| Detalhes da sessão | 117,94 s | 0,006 s | 99,99% | ≤ 2 s |
| Analytics (demo) | 112,12 s | 0,59 s | 99,5% | ≤ 1 s |
| Curadoria, abrir | 17,58 s | 0,021 s | 99,9% | — |
| Timeline | 0,33 s | 0,30 s | igual | ≤ 500 ms |
| Lixeira, prévia + confirmação | 0,010 s | 0,010 s | igual | ≤ 500 ms |
| Curadoria física (120 frames finais) | 109,53 s | 26,25 s | 76,0% | redução |
| Processamento final (demo, 5 min) | 207,20 s | 42,52 s | 79,5% | redução |

Etapas do processamento final: frames do vídeo 98,8 → 16,0 s; validação oficial 105,2 → 23,4 s; sincronização 2,6 s e checksums 0,5 s sem mudança. Foi medido chamando as mesmas funções sobre uma sessão pronta, **não** com uma gravação real.

As saídas do `ffprobe` com 1, 4, 8 e 16 threads são byte-idênticas (18.010 linhas).

Navegador (Chrome headless, cópia do acervo):

| Operação | Medido | Meta |
|---|---|---|
| Abrir catálogo | 140 ms | ≤ 1 s |
| Destaque da seleção | 35–63 ms | ≤ 100 ms |
| Abrir Replay (primeiro frame) | 805–811 ms | ≤ 2 s; **acima** dos 500 ms de navegação |
| Voltar ao catálogo | 19–49 ms | ≤ 500 ms |
| Analytics geral, 9 sessões | 1,82 s na primeira; 316 ms em cache | **acima** na primeira |
| Lixeira (tela) | 67 ms | ≤ 500 ms |

A lixeira em si já era rápida (a prévia lê só o rodapé do Parquet e a movimentação é `renameat2` no mesmo filesystem). A lentidão vinha do catálogo recarregado em seguida e das travas. Não foi alterada.

## Testes

- Python: 253/253 (`unittest discover -s tests`). A primeira execução reprovou `test_readers_and_trash_during_exchange`: o catálogo sem trava lia a sessão durante a publicação. Corrigido com a trava compartilhada não bloqueante.
- Vitest: 15/15. Build do frontend concluído.
- Playwright, última execução completa: 18 aprovados, 8 ignorados, 2 falhas:
  - `curation.spec.ts` "fronteira 2516/2517": depende do acervo real; a sessão de referência tem hoje 2515 frames e o teste pede o frame 2517.
  - `replay.spec.ts` "replay, Range, passos e cobertura": intermitente (espera fixa de 2 s). Passou na execução completa anterior e 3 de 3 isoladas.

## Integridade

306 arquivos em `data/` com SHA-256 idêntico antes e depois. Nenhuma sessão real editada, aprovada ou movida. Cópias temporárias removidas.

## Limitações

- O catálogo não detecta alteração que preserve tamanho e mtime, nem corrupção de disco. A verificação integral no consumo detecta.
- Copiar uma sessão sem preservar mtime (`cp -r`) a faz aparecer como "Artefato alterado após o parecer" até revalidar.
- A população "Elegíveis" do Analytics segue agora o parecer publicado.
- `-threads 0` usa vários núcleos (cerca de 8 na medição) na finalização e na edição.
- `iter_eligible_frames` continua revalidando a cada abertura; ficou mais rápido apenas pelo `ffprobe`.
- O Explorer precisa ser reiniciado para carregar o código novo.
- O gate E4-I4 e suas decisões pendentes não foram tocados. Sem commit ou push.
