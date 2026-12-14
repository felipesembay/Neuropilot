# NeuroPilot Dataset Explorer — Etapa 04

Planejamento aprovado. E4-I1 aprovado, inclusive visualmente. E4-I1.1 aprovado pelo responsável e encerrado em 2026-12-13. E4-I2 tecnicamente aprovado com ressalvas de desempenho. E4-I3 autorizado, com validação humana pendente. Cada incremento requer aceite explícito. O gate da etapa é a reprodução sincronizada das sessões reais com os quatro eixos e relatório de qualidade.

## Arquitetura

- Aplicação desktop-first de tema escuro. FastAPI em 127.0.0.1 serve a API em `/api/v1` e o build local de React 19, TypeScript, Vite e Tailwind CSS. Recursos locais, sem CDN, telemetria ou banco adicional.
- `src/neuropilot/explorer/` reúne contratos, catálogo e API. `frontend/` contém a interface. Testes Python descobertos por unittest, Vitest para lógica frontend e Playwright com Chrome instalado para o fluxo no navegador. Fixar versões e dependências transitivas em locks.
- O backend usa SessionPaths, schemas PyArrow e mecanismos oficiais do recorder. O frontend exibe os resultados. Preservar int64 como strings decimais no transporte temporal, valores ausentes como null e fontes originais imutáveis. Limitar memória por projeção de colunas, grupos de linhas, lotes e cache limitado.

## Incrementos e critérios de aceite

### E4-I1 — Catálogo somente leitura

Descobrir sessões em data/sessions e ignorar diretórios auxiliares. GET /api/v1/sessions e GET /api/v1/sessions/{id} com contratos tipados. Resolver IDs do catálogo dentro da raiz configurada, recusar travessia e links externos. Busca, ordem, filtros e detalhes com duração, frames, armazenamento, motivos e dimensões independentes de estado operacional, qualidade técnica, revisão e elegibilidade. Permitir inspeção de legadas, rejeitadas e interrompidas. Falhar conservadoramente diante de contradições e rejection.json.

Conferir a referência atual por leitura dos artefatos. São 11 sessões, 50.390 frames, 8.742 candidatos nas I5 tecnicamente aprovadas, 18.010 candidatos em freestyle, 18.008 frames em warehouse reprovada, 3.610 na legada teste02 e zero elegíveis. Esses números são referências de aceite do E4-I1; o acervo mudou depois, com exclusões intencionais. Preservar hashes e 169 testes anteriores, testar API, interface e isolamento da raiz. Documentar inicialização.

### E4-I1.1 — Gerenciamento local, gravação e temas

O ícone de lixeira abre uma prévia com nome, frames e tamanho. Descarte, restauração e exclusão definitiva exigem confirmações próprias vinculadas ao conteúdo inventariado. A lixeira fica em `data/.sessions-explorer/trash/`, fora do catálogo. Os movimentos usam renomeação atômica sem substituição, no mesmo sistema de arquivos. O diário `data/.sessions-explorer/audit.jsonl` registra início e resultado por operação. Se houver falha de E/S durante a exclusão definitiva, confira o diário e os arquivos restantes antes de tentar outra operação. A exclusão não é transacional.

Só sessões com estado terminal confirmado e arquivos regulares no formato plano do recorder podem ser gerenciadas. Não há descarte automático. O serviço aceita escritas JSON na mesma origem de loopback, com Host, Origin e token CSRF conferidos. Use o servidor do Explorer para servir a interface compilada. A preferência de tema fica no navegador.

**Nova gravação** consulta XRandR e captura uma miniatura por tela em memória com a entrada X11 do FFmpeg. Com mais de uma tela, nenhuma vem pré-selecionada. Durações: 1, 2, 5 ou 10 minutos, personalizada (1 a 86.400 segundos) ou livre, até parar; contagem de 0 a 300 segundos, inicialmente 5. A CLI oficial executa `check` e `record`. A duração livre usa uma cópia em memória da configuração com duração nula.

**Parada.** "Parar gravação" envia SIGUSR1 (`operator_stop`, encerramento normal com a validação oficial). "Cancelar", na contagem, envia SIGINT e nada é gravado. SIGINT durante a captura continua gerando interrupção e inelegibilidade, inclusive ao fechar o servidor. Nenhum critério técnico é dispensado e a revisão semântica continua obrigatória.

**Acompanhamento.** O painel sobrevive à recarga da página e mostra estado, tempo decorrido, modo, FPS configurado, monitor, tamanho já gravado e espaço livre. O controle aparece como verificado no início, pois o recorder não publica estado ao vivo.

**Exclusividade.** O recorder mantém um `flock` em `data/.recorder.lock`, comum à CLI e ao dashboard. Mensagens de erro do recorder aparecem no painel; o detalhe fica no terminal e em `recorder.log`. Em queda abrupta do servidor, o Linux envia SIGINT ao recorder.

**Atualizações.** Reinicie o backend após alterar ou atualizar o projeto e recarregue a página. A interface avisa quando detecta um processo desatualizado.

#### Fechamento do E4-I1.1 (2026-12-13)

- Testes automatizados: 199 Python, 4 Vitest e 7 Playwright aprovados; build e `pip check` sem erros. A execução Python não usou `-W error::ResourceWarning` e emitiu `ResourceWarning` de subprocesso nos testes.
- Parada pelo operador testada com sinais reais sobre dispositivos simulados; exclusividade testada entre processos reais.
- Sessões e lixeira com SHA-256 preservados durante os testes.
- Validação humana: o responsável testou a exclusão e a gravação no ambiente real e aprovou o incremento.
- Causa da falha da primeira entrega: backend em execução anterior ao código. Sobreposição do modal: botões herdavam a altura fixa do cabeçalho.

#### Limitações remanescentes

- Gravação iniciada pela CLI é recusada pelo dashboard, mas não aparece no painel nem pode ser parada por ele.
- A trava vale para uma cópia do repositório. `validate` pela CLI não participa das travas do Explorer.
- Sem métricas de captura em tempo real.
- A exclusão definitiva não é transacional.

### E4-I2 — Replay

Servir MP4 original por HTTP Range. Play, pausa, seek, velocidade e passo individual. Associar mediaTime aos PTS reais com a origem do vídeo verificada. Confirmar o frame por decodificação a partir do keyframe anterior com FFmpeg quando necessário. Evitar parser próprio sem necessidade demonstrada. Em ambiguidade indicar sincronização indisponível. Exibir frame_id, timestamps, delta, idade, validade, valores e dois joysticks. Conferir exatamente 100 frames por demonstração, incluindo extremos e seeks aleatórios, PTS e respectivos comandos.

#### Plano técnico aprovado do E4-I2

| Bloco | Entrega e dependências | Verificação |
|---|---|---|
| A | `replay.py` usa SessionPaths, schemas e conversão oficial de ticks para indexar PTS e consultar Parquet em páginas | IDs, origem, precisão, validade e causalidade |
| B | `app.py` e `replay_api.py` servem o acervo ativo após A | Range, revisão dos arquivos e isolamento da raiz |
| C | `main.tsx`, `Replay.tsx` e `style.css` abrem uma página por hash a partir do catálogo após B | Identidade visual, temas, player, painel responsivo e tela cheia |
| D | `replay.ts` e coordenador em `Replay.tsx` associam cada apresentação ao índice de A no player de C | Descartar respostas obsoletas, verificar eixos e estados indisponíveis |
| E | `frame_decoder.py` oferece inspeção individual após A e D | PNG em memória com PTS confirmado, navegação consecutiva e aleatória |
| F | unittest, Vitest e Playwright no Chrome instalado | Regressão, demonstrações reais, desempenho e integridade |

**Contrato de leitura.** Sob `/api/v1/sessions/{id}/replay`, GET de `manifest` fornece revisão, timebase, extremos em ns e contagem. Informar `revision` nas consultas seguintes. `video` aceita GET/HEAD e Range. `index?start=0` retorna blocos de até 32.768 PTS em ordem de frame_id contíguo. `samples?start=0&limit=512` retorna até 2.048 linhas e estado do feedback. `frames/{frame_id}/image` identifica a imagem em X-Frame-Id e X-Pts-Ns. Uma mudança na revisão exige reabertura. IDs e tempos int64 são strings decimais. Ausências permanecem null. Sem acesso à lixeira, revalidação com escrita ou promoção de elegibilidade.

**Tempo e imagem.** Verificar a origem do contêiner, do stream e do primeiro PTS. Se indisponível ou não sustentada, permitir apenas vídeo sem associação. Localizar mediaTime por busca binária a cada requestVideoFrameCallback. Exigir erro de até 1 µs e estritamente inferior à metade da distância ao vizinho mais próximo. Conteúdo repetido pode ter PTS distintos. Comparar chaves das tabelas e exigir delta não positivo igual a action_ns menos capture_ns. O dataset determina os comandos. Consultar ações apenas para diagnóstico. Nunca estimar por FPS, interpolar ou completar alvos. A associação registrada não mede latência física.

Usar o canvas para apresentar a imagem junto com os dados. Na inspeção, pausar, limpar dados, buscar a partir do keyframe anterior pelo demuxer FFmpeg e confirmar timebase e PTS com showinfo. Se necessário, tentar desde o início. Retomar pelo PTS selecionado e reconciliar o próximo callback. Invalidar a geração anterior em seeks e trocas de sessão. Cache limitado em RAM, sem proxies ou imagens persistentes.

**Operação.** Espaço alterna reprodução, setas percorrem frames, Shift com setas salta cinco segundos, Home e End vão aos extremos. F abre tela cheia e Esc sai. Velocidades de 0,25× a 2×. Esquerda mostra yaw e throttle, direita mostra roll e pitch. Positivo para direita e para cima, throttle central em 0,5. Mostrar feedback bruto por feedback_timestamp_ns em [capture_ns atual, próxima captura), sem interpretar colisão. No último frame só é verificável a coincidência com o instante registrado. Distinguir ausência, comprometimento e indisponibilidade.

**Validação.** Selecionar sessões aprovadas, irregulares e interrompidas do acervo vigente. Para cada uma comparar 100 imagens do canvas com hashes RGB de decodificação sequencial independente, incluindo extremos, passos, intervalos extremos e amostragem determinística. Conferir PTS, ação e quatro eixos. Em reprodução contínua reportar apresentações, associações, indisponibilidade por motivo e cobertura. Saltos de presentedFrames entram como indisponíveis. Descartes de getVideoPlaybackQuality são separados. A cobertura mede associações aceitas, sem provar identidade visual por si só. Exigir zero associações erradas.

Metas propostas de abertura em 2 s, seek contínuo P95 de 500 ms, extração P95 de 800 ms, cache quente P95 de 50 ms e callback P95 de 4 ms. Cache backend de até 128 MiB e memória adicional de até 512 MiB em cada lado. Auditar com Claude origem, causalidade, identidade visual, concorrência, caminhos, subprocessos, limites de memória e orientação dos eixos.

Para gerar referências temporárias, use na raiz uma pasta temporária e execute para cada sessão selecionada `.venv/bin/python -B tests/explorer/replay_reference.py data/sessions/ID > PASTA/ID.json`. Rode `REPLAY_REFERENCE=PASTA REPLAY_FULL=1 npm --prefix frontend run test:e2e -- replay.spec.ts --workers=1`. Essas variáveis habilitam verificações longas do acervo real.

#### Evidências de reprodução contínua do E4-I2

Medição local em Chrome com uma sessão por vez a 1×. O contador de apresentações soma callbacks e lacunas observadas em presentedFrames. Os descartes são lidos separadamente em droppedVideoFrames e não devem ser somados às apresentações para reconstruir o total do arquivo.

| Sessão | Apresentações | Associadas | Sem callback | Cobertura | Descartes |
|---|---:|---:|---:|---:|---:|
| demo_002_freestyle | 18.008 | 17.909 | 99 | 99,45% | 102 |
| demo_001_warehouse | 14.508 | 13.867 | 641 | 95,58% | 4.142 |
| i5_e_interrupt | 1.416 | 1.405 | 11 | 99,22% | 11 |

Em todos os casos o único motivo de indisponibilidade contabilizado foi ausência de callback. Conferência adicional de 37.434 linhas contra Parquet e de 100 frames por sessão por hash RGB do canvas contra decodificação sequencial. Esta última verifica o modo individual. A cobertura do modo contínuo não certifica pixel a pixel todos os frames mostrados. A aceitação da cobertura e a validação visual pelo responsável permanecem pendentes.

No build final, nova conferência de 300 imagens em sequência, sem divergências. O P95 medido do preenchimento do campo até a confirmação do canvas no Playwright foi 820 ms em freestyle, 824 ms em warehouse e 824 ms em i5_e_interrupt. Esse tempo inclui a automação. Em warehouse, abertura de 363 ms e 237 callbacks conferidos após seeks nas cinco velocidades, com P95 de 9,4 ms por callback. Metas de latência de navegação e callback pendentes. A execução integral acima precedeu ajustes de proteção dos descritores, verificação de origem, tipagem e pré-carregamento. O orçamento de memória do navegador não foi validado.

#### Auditoria independente do E4-I2 (2026-12-13)

- Corrigido: no modo contínuo, o canvas podia receber um frame mais novo que o `mediaTime` usado para os comandos. O Replay agora deriva os dois do mesmo `VideoFrame`.
- Corrigido: a desconexão do cliente não encerrava o FFmpeg, porque `is_disconnected()` não funciona sob o middleware HTTP.
- Corrigido: falha transitória ao buscar amostras ficava em cache.
- O P95 de callback de 9,4 ms vinha do Chrome headless sem GPU. Na RTX 4060, o `drawImage` teve P95 de 0,4 ms. Sem otimização.
- 208 testes Python e 6 Vitest aprovados. Playwright: 10 aprovados e 8 ignorados (dependem de referência externa ou de sessões hoje na lixeira). Aceite do responsável pendente.

### E4-I3 — Timeline, qualidade e analytics

uPlot, cursor sincronizado, zoom, seleção, quatro eixos, eventos, feedback, exclusões e irregularidades. Relatório oficial e diagnósticos de intervalos abaixo de 13 e 8 ms, distribuição, FPS máximo local e janelas degradadas. Preservar critérios oficiais. Force Feedback não comprova colisões ou intensidade. Comparar histogramas, percentis, centro, extremos, simultaneidade e cobertura. Centro do throttle corresponde a cerca de meia escala.

Consolidar sessões, frames disponíveis, válidos, excluídos, candidatos e elegíveis, duração útil e distribuição agregada. Reproduzir métricas oficiais, degradação de warehouse e contagem dos candidatos I5.

#### Plano aprovado e execução do E4-I3

| Bloco | Escopo | Critério de aceite |
|---|---|---|
| A | `analytics.py` projeta as tabelas, cruza chaves e usa o parecer conservador do catálogo | Separar populações, conferir denominadores e estatísticas independentes |
| B | `cadence.py` usa FrameTiming e NsHistogram do recorder | Reproduzir o relatório oficial e separar diagnósticos |
| C | `timeline.py` e `analytics_api.py` fornecem séries, eventos e agregações consultivas | Preservar extremos, ordem e descontinuidades, conferir revisões |
| D | `Timeline.tsx` sob o Replay, com zoom, deslocamento, inspeção e navegação | O cursor segue o ID publicado pelo Replay, preservando o mesmo VideoFrame para pixels e PTS |
| E | `Analytics.tsx` e `analytics.ts` oferecem acervo, sessão e comparação | Mesmos filtros e fórmulas em todas as vistas, temas existentes |
| F | unittest, Vitest e Playwright | Fixtures temporárias, integridade, medições, capturas e validação visual |

**Dependência avaliada.** uPlot 1.6.32, MIT, módulo ESM para integração com Vite e React via referência DOM. Nenhuma dependência transitiva ou peer exigida. Registro npm consultado em 13/12/2026, sem avisos para a versão no endpoint de vulnerabilidades em lote. O pacote não foi instalado nem testado no build. A implementação usa SVG nativo com traçados memorizados e linhas de cursor independentes. Qualquer instalação exige autorização específica.

**Consultas.** GET sob `/api/v1`. `sessions/{id}/timeline` recebe revisão obrigatória do Replay, índices inicial e final inclusivos e largura de 1 a 2.048. PTS, IDs e tempos absolutos são strings decimais. Os pontos vêm de buckets em PTS, com união ordenada de primeiro, último, mínimos e máximos dos quatro eixos por segmento. Uma ruptura divide os segmentos. Marcadores agrupam contagens por pixel e identificam o primeiro frame por categoria. Ao ampliar aparecem os eventos individuais. O tooltip usa `replay/samples` original e a navegação usa o índice e o seek existentes. O limite de 50 mil pontos com descontinuidades excessivas exige zoom. O feedback segue o contrato do Replay e sua limitação de 8.192 eventos por sessão. Ausência, captura comprometida e indisponibilidade são estados distintos. Não inferir colisões.

`sessions/{id}/analytics`, `sessions/{id}/cadence`, `analytics/overview` e `analytics/compare?ids=A&ids=B` atendem a análise. Filtros estatísticos são `population=all|candidates|eligible`, `weighting=frame|time`, `center=0.05` e `saturation=0.025`. Leitura projetada em lotes de 2.048. Duas consultas pesadas simultâneas, cache LRU de respostas serializadas limitado a 64 MiB e 128 entradas, chaveado por revisões e parâmetros. Validar raiz ativa, identidade e revisão antes e depois, inclusive em cache. Sessões em andamento ficam fora do consolidado. Erros de dados aparecem como totais parciais. A lixeira não é consultada pela análise.

**Populações e fórmulas.** Disponíveis contam frames. Validade temporal exige amostra causal utilizável. Excluídos contam intervalos confirmados aplicados em capture_ns, inclusive linhas inválidas. Candidatos são válidos fora de exclusões confirmadas. Elegíveis são os candidatos de sessões com aprovação técnica, revisão aprovada, elegibilidade oficial reconfirmada e sem legado. Uma sessão reprovada pode ter candidatos. Contabilizar ausências e jamais preencher eixos inválidos.

- Peso 1 por frame válido ou quantidade de ns entre capturas consecutivas válidas da população, atribuída ao primeiro registro. Descartar limites de exclusão, lacunas, tempos não positivos e fronteiras de sessão. Sem duração presumida no último frame. A contribuição de uma sessão é seu peso dividido pelo peso total, indisponível se zero.
- Média ponderada Σwx/Σw e desvio padrão populacional pela raiz do segundo momento menos média ao quadrado. Histogramas com 40 classes de mesma largura. Quantis P1, P5, P25, P50, P75, P95 e P99 por interpolação nas posições (Σw−1)p da distribuição conjunta. Acima de 4.096 valores distintos por eixo, arredondar para grade de 4.096 divisões apenas nos quantis e sinalizar aproximação.
- Centro inclusivo para |x−c| ≤ 0,05A, com amplitude A=1 e c=0,5 no throttle, A=2 e c=0 nos demais. Saturação nos 2,5% de cada extremo. Direções abaixo/acima da banda e simultaneidade por máscara exclusiva dos eixos fora dela, com frequência Σw da classe / Σw. Limiares diagnósticos configuráveis. Variação média Σ|Δx|/pares e por segundo Σ|Δx|/ΣΔt, apenas entre pares válidos consecutivos sem exclusões confirmadas, regressões ou lacunas.
- PTS e captura têm séries separadas. FPS efetivo (N−1)·10⁹/(último PTS−primeiro PTS). Janelas completas (t−1 s,t] a cada frame. Exibir mínimo oficial, máximo diagnóstico e janelas abaixo de 54 FPS. Contar intervalos positivos abaixo de 8 e 13 ms, acima de 20, 25 e 100 ms e rajadas de dois ou mais intervalos consecutivos positivos abaixo de 13 ms. Nenhuma alteração nos critérios oficiais ou atribuição causal à GPU. Delta e idade são por frame válido da população, independentemente da ponderação dos eixos.

**Validação local.** A sessão ativa warehouse reproduziu P50/P95/P99 de 16,667/24,901/31,692 ms, mínimo local 29 FPS e global 59,999 FPS. O diagnóstico encontrou 1.182 intervalos abaixo de 8 ms e 2.174 abaixo de 13 ms, 374 rajadas e 1.220 janelas degradadas. As médias agregadas dos quatro eixos foram conferidas por leitura independente. Medições diretas dos handlers em CPU, sem rede nem pintura, com o índice PTS já disponível. P95 de 10 consultas frias de warehouse de 384 ms para a timeline e 739 ms para a análise individual. P95 de 20 janelas de 1.500 frames de 40,5 ms e 0,91 ms em cache. Visão global inicial de 1,82 s no acervo observado. RSS de pico de 109,3 MiB contra referência inicial de 72,9 MiB. Heap JS após coleta no Chrome a 600 px de largura, 3,1 MiB no catálogo, 3,3 MiB em Analytics e 3,9 a 5,1 MiB no Replay com zoom. Memória total do navegador, GPU e custo isolado do cursor não medidos.

219 testes Python e 9 Vitest passaram. Playwright teve 12 aprovados, oito ignorados e um filtrado por acionar a contagem para gravação real. Na amostra contínua, 60 de 63 frames apresentados tiveram associação (95,24%), três ficaram sem callback. Os 275 arquivos inventariados preservaram seus SHA-256.

Playwright em janela protegida por flock compartilhado, sem iniciar gravação. Três casos de imagens requerem REPLAY_REFERENCE, três integrais requerem REPLAY_FULL, um depende do trio histórico e outro de demo_001_warehouse. As sessões históricas ausentes não foram restauradas. Excluir o teste de contagem de gravação real quando a captura estiver proibida. Atualizar o inventário SHA-256 de acervo e lixeira antes e depois das verificações. [Timeline](explorer_timeline.png) · [Analytics](explorer_analytics.png).

**Referência reservada à curadoria.** Na sessão `20261213-162128`, o último frame no simulador é 2516. O primeiro fora é 2517, PTS 41,950880 s, capture_ns 4235189442092. A fronteira preserva o inteiro decimal original para futura seleção [início, fim) em tempo monotônico. Sem gravação de anotações ou alteração dessa sessão.

#### Auditoria independente do E4-I3 (2026-12-13)

- Estatísticas, histogramas, combinações, variação, cadência, Δ e Force Feedback sem divergência contra cálculo independente nas 9 sessões. Lacunas, inválidos, exclusões e downsampling conferidos em 150 sessões sintéticas.
- Corrigido: limite de centro ou saturação fora do intervalo exibia mensagem de acervo alterado.
- 219 testes Python, 9 Vitest e 13 Playwright aprovados, 8 ignorados e o teste de gravação real excluído. Aceite do responsável pendente.
- Para o E4-I4: a timeline não desenha exclusões nem seleciona intervalos, e o arraste já é usado para deslocar. Após anotar sem revalidar, a sessão sai dos totais como parcial.

### E4-I4 — Curadoria

Selecionar, motivar, editar e remover exclusões em [início, fim) monotônico. Antes da implementação autorizar a interface de escrita de annotations.jsonl. Reutilizar load_annotations, digest oficial, validate_session, publish_verdict e published_conflict. Aprovação humana explícita vinculada ao conteúdo. Revalidação assíncrona com progresso. ETag e If-Match com trava por sessão e reconferência de alterações externas pela CLI. Suspender elegibilidade em revisão obsoleta, contradição ou validação pendente. Verificar o contrato de iter_training_frames antes do consumo.

Demonstrar em cópias temporárias a invalidação de aprovações, concorrência, exclusões exatas, rejeição terminal e impossibilidade de contornar reprovação técnica. Legadas somente para consulta. Alterar o recorder exige autorização própria.

### E4-I5 — Integração

Reproduzir as duas demonstrações completas de cinco minutos, verificar hashes e regressões, medir memória, fluidez e responsividade. Validar visualmente os controles e o fluxo de revisão com o responsável. Registrar limitações de latência física, seek e integridade. Splits, datasets derivados e treinamento ficam fora desta etapa.

## Inicialização local do Explorer

Com o ambiente do projeto e `frontend/node_modules` preparados, execute na raiz do repositório

```bash
npm --prefix frontend run build
.venv/bin/python -B scripts/dataset_explorer.py
```

Abra [o catálogo](http://127.0.0.1:8765/) e encerre com Ctrl+C. Use **Atualizar** para reler o acervo. Os totais abrangem todas as sessões, mesmo com filtros ativos. Um traço indica valor indisponível. Em sessões legadas sem duração publicada, a estimativa usa os intervalos entre frames e o FPS efetivo. Só um parecer de elegibilidade positivo e consistente aciona a confirmação pelo validador em memória.

Para reproduzir os testes, deixe a porta de testes 18765 livre e use o Chrome instalado após compilar a interface.

```bash
.venv/bin/python -m pip check
.venv/bin/python -B -W error::ResourceWarning -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run test:e2e
```

[Captura do catálogo com as 11 sessões](dataset_explorer.png)
