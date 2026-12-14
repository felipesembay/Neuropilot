# Auditoria independente E4-I4 · 14/12/2026

**Gate NÃO APROVADO. Edições definitivas no acervo dependem de decisão humana.** Os testes destrutivos usaram diretórios temporários. O inventário SHA-256 antes/depois da primeira rodada coincidiu para 277 arquivos de dados, incluindo a lixeira e excluindo a trava de gravação. Os 126 hashes registrados nas evidências de captura conferiram.

**Crítico — publicação.** Após `renameat2`, um erro de `fsync` podia apagar a reserva. Uma exclusão parcial podia comunicar sucesso. Corrigi a sincronização dos diretórios, a trava sobre a versão entrante, a conferência do parecer publicado e a comunicação de limpeza pendente. A recuperação verifica a versão oficial antes de remover a reserva. Arquivos desconhecidos na sessão impedem a edição. Testei ENOSPC/EIO injetados, exclusão parcial, SIGKILL antes/depois da troca e 12 corridas de SIGKILL contra trocas reais. Sobreviveu uma versão íntegra em todos os cenários testados. Queda elétrica e perda física do dispositivo permanecem fora dessa comprovação.

**Alto — integridade e escopo.** Nas cópias testadas, comandos, referências de ação, causalidade, tempos de captura e IDs originais coincidiram por frame. Corrigi a leitura das fronteiras sob trava, duração e contexto em reedições, contagens do manifesto e estatísticas de snapshots. A publicação exige correspondência integral entre frames físicos e elegíveis. A validação recusou corrupção estrutural e um corte cujo P99 temporal excedia o limite. A suíte confirmou compatibilidade legada e recuperação de reprovação localizada. Jitter e prazos perdidos provêm da captura inteira. A latência é recalculada nos eventos retidos, incluindo contexto. Bloqueei a edição quando a origem já reprova por latência.

**Vídeo e disco.** Manter 0–2514 e excluir 2515–3610 produziram 2.515 frames decodificáveis e elegíveis. No corte final, os hashes RGB coincidiram em todos eles. A cauda continha 30,35% dos frames e somente 10,41 MB dos 196,07 MB do MP4. O diário de ações encolheu 2,39 MB. Economia total de 13.324.908 bytes lógicos (6,33%) e 13.320.192 alocados. Contra o original, PSNR mínimo/médio de 45,93/52,81 dB no corte intermediário NVENC e 43,63/50,30 dB após nova edição com dois cortes. A inspeção visual pontual confirmou o enquadramento.

**Desempenho e interface (rodada inicial).** Duas edições de cauda levaram 124,54 e 131,27 s. Na segunda, havia outras suítes em execução. Vídeo consumiu 63,19 s, reconstrução e demais artefatos 21,36 s, incluindo nova leitura do vídeo e 0,72 s de escrita Parquet. Duas validações consumiram 46,53 s. Hashes instrumentados somaram 0,56 s dentro dessas fases. A troca levou 0,13 s. A abertura de `iter_eligible_frames` ainda exige validação integral (20,66–21,23 s). Arraste, restauração, prévia, confirmação e reabertura passaram no navegador. Corrigi perda da seleção após recusa, corrida no vídeo do Replay e cache transitório do Analytics. CLI, lixeira e leitor recusaram acesso conflitante. Doze ciclos contínuos completaram sem erro HTTP/JS.

---

## Retomada e fechamento após interrupção elétrica (14/12/2026)

### 1. Correções recuperadas (rodada 11h59–12h16)
- **`editing.py` e `segments.py`:** preservação integral do parecer técnico e métricas originais em `edit_manifest.json` (`original.technical_verdict` via `_technical_verdict()`), histórico acumulado em `operations` (`removed_intervals`, `kept_intervals`, `previous_checksums`, `metrics_before`, `metrics_after`, `recovery`), contador `reencodes` com PSNR mínimo, allowlist fail-closed `RECOVERABLE_QUALITY_REASONS` + `_prove_localized_recovery()` para recuperação condicionada, e bloco `semantic_approval` (`confirmed_with_edit: true`, `artifacts_sha256`).
- **`validator.py` e `curation_jobs.py`:** validação estrita da consistência de `original` e `semantic_approval` contra `capture_evidence.json` e `checksums` (`edit_original_evidence_mismatch`, `edit_semantic_approval_mismatch`), registro de motivos por corte e auditoria de `refused`/`recovery_pending`/`failed`.
- **`replay.ts`, `Replay.tsx` e `Curation.tsx`:** separação de saltos legítimos em `counts.jumps` (`saltos`), reset de `last` e pré-carregamento da página de destino nos saltos da prévia curada, além de diálogo explícito de confirmação conjunta (exclusão definitiva + revisão semântica condicionada à validação oficial).
- **Testes recuperados:** `test_edit.py` (`test_provenance_preserved_across_reedits_without_parquet_schema_change`, `test_conditional_recovery_prohibits_non_localized_and_integrity_failures`), `replay.test.ts` (`jumps === 0`) e `curation.spec.ts` (saltos, múltiplos cortes físicos, confirmação conjunta e reprodução pós-edição).

### 2. Evidências quantitativas e verificação final
- **Suíte Python (`unittest discover -s tests`, `NEUROPILOT_RECORDER_LOCK` isolado):** **252/252 aprovados** em 303,97 s.
- **Vitest (`vitest run src`):** **15/15 aprovados** em 194 ms (4 arquivos).
- **Build do frontend:** `frontend/dist/` compilado em `12:16:01` (posterior à última edição em `Replay.tsx`), sem novas alterações de código.
- **Playwright:** última execução completa aprovada às `12:17:35` (`frontend/test-results/.last-run.json`: `status: passed`, `failedTests: []`), preservada sem repetição integral.
- **`pip check`:** `No broken requirements found.`
- **Medição direcionada do Replay na fixture com 2 saltos (`curation_fixture.py`, cortes 12–29 e 45–69, Chrome headless):**
  - Cobertura após correções: **52,00%** (`25 apresentados · 13 associados · 12 indisponíveis · 34 descartados · 12 sem callback · 2 saltos`), versus 48,46% antes da separação de saltos.
  - Integridade da associação: **0** divergências imagem↔comando, **0** frames excluídos exibidos, **0** conflitos HTTP 409, **0** `Amostra indisponível` e **0** `PTS ambíguo`.

### 3. Integridade do acervo
- **Inventário SHA-256 antes/depois das verificações:** os **276 arquivos originais de sessões e lixeira** (incluindo `20261213-162128`) permaneceram **100% inalterados** (`276/276`).
- Durante a execução do `unittest`, o operador gravou uma nova sessão real (`data/sessions/20261214-153648`, 12 arquivos) e testou dois `apply` no Explorer (ambos `refused` sem alterar artefatos), acrescentando 4 linhas em `data/.sessions-explorer/audit.jsonl`.
- **Evidências de captura:** **135/135 hashes SHA-256** conferiram (126 das 14 sessões anteriores + 9 de `20261214-153648`).
- **Registro histórico em `audit.jsonl` (preservado sem modificação):** linha 45 (`2026-12-14 01:32:01`, `operation_id: 4820ac68ffdfe8c2b6a7ed39e3a5e9b6`, sessão `20261213-162128`, `action: apply`, `result: started`) permanece sem evento de fechamento; a sessão `20261213-162128` segue íntegra em schema `1.4` (9/9 hashes válidos, sem `edit_manifest.json`, `staging/` vazio).

### 4. Pendências efetivas e limitações
- **Cobertura contínua do Replay (52,00% em headless):** a separação dos saltos foi resolvida, mas `requestVideoFrameCallback` continua perdendo callbacks (`12 sem callback`) e descartando frames (`34 descartados`) em Chrome headless a 60 FPS; a causa da falha intermitente observada pelo operador em ambiente real não foi reproduzida nem encerrada.
- **Custo de abertura de `iter_eligible_frames` (~21 s):** sem otimização implementada. Proposta segura para Etapa 05: reutilizar `eligible_frame_snapshot()` uma única vez por execução de treino (sob trava compartilhada) em vez de chamadas avulsas; qualquer atalho que pule redecodificação/ressincronização completa em abertura fria (verificando apenas SHA-256 contra `capture_evidence.json`/`edit_manifest.json`) exige aprovação formal.
- **Limitação residual de durabilidade:** queda elétrica real durante a janela pós-`renameat2` e falha física de disco permanecem fora da cobertura de testes automatizados.

### 5. Decisões metodológicas pendentes de autorização do responsável
1. **Recuperação condicionada:** autorizar formalmente a allowlist `RECOVERABLE_QUALITY_REASONS` + prova de localização para tornar editáveis sessões reprovadas apenas por cadência/lacuna localizada.
2. **Proveniência concentrada no manifesto:** confirmar manutenção dos schemas Parquet inalterados com proveniência, métricas e parecer técnico original centralizados em `edit_manifest.json` (schema 1.5).
3. **Confirmação conjunta:** aprovar o fluxo em que uma única confirmação humana autoriza exclusão física definitiva e aprovação semântica dos trechos mantidos (condicionada à validação oficial).
4. **Gate E4-I4:** deliberar se a pendência de cobertura contínua do Replay em 60 FPS (sem erro de associação imagem↔comando) bloqueia ou não o encerramento do E4-I4.

### 6. Parecer técnico sobre o E4-I4
- **Técnico (implementação e integridade):** a arquitetura de edição física destrutiva (schema 1.5), publicação atômica, proveniência em reedições, preservação integral do parecer técnico original, recuperação condicionada fail-closed e confirmação conjunta está **implementada e verificada** (252 testes Python, 15 Vitest, Playwright aprovado, 135/135 hashes íntegros).
- **Gate E4-I4:** **NÃO APROVADO automaticamente** — permanece **pendente de validação humana** quanto às quatro decisões metodológicas acima e à validação em navegador real do comportamento contínuo do Replay.
