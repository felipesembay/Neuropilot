# NeuroPilot Dataset Explorer — Etapa 04

Planejamento aprovado. Só E4-I1 está autorizado, com instalação sujeita a aprovação prévia. Cada incremento requer aceite explícito. O gate da etapa é a reprodução sincronizada das sessões reais com os quatro eixos e relatório de qualidade.

## Arquitetura

- Aplicação desktop-first de tema escuro. FastAPI em 127.0.0.1 serve a API em `/api/v1` e o build local de React 19, TypeScript, Vite e Tailwind CSS. Recursos locais, sem CDN, telemetria ou banco adicional.
- `src/neuropilot/explorer/` reúne contratos, catálogo e API. `frontend/` contém a interface. Testes Python descobertos por unittest, Vitest para lógica frontend e Playwright com Chrome instalado para o fluxo no navegador. Fixar versões e dependências transitivas em locks.
- O backend usa SessionPaths, schemas PyArrow e mecanismos oficiais do recorder. O frontend exibe os resultados. Preservar int64 como strings decimais no transporte temporal, valores ausentes como null e fontes originais imutáveis. Limitar memória por projeção de colunas, grupos de linhas, lotes e cache limitado.

## Incrementos e critérios de aceite

### E4-I1 — Catálogo somente leitura

Descobrir sessões em data/sessions e ignorar diretórios auxiliares. GET /api/v1/sessions e GET /api/v1/sessions/{id} com contratos tipados. Resolver IDs do catálogo dentro da raiz configurada, recusar travessia e links externos. Busca, ordem, filtros e detalhes com duração, frames, armazenamento, motivos e dimensões independentes de estado operacional, qualidade técnica, revisão e elegibilidade. Permitir inspeção de legadas, rejeitadas e interrompidas. Falhar conservadoramente diante de contradições e rejection.json.

Conferir a referência atual por leitura dos artefatos. São 11 sessões, 50.390 frames, 8.742 candidatos nas I5 tecnicamente aprovadas, 18.010 candidatos em freestyle, 18.008 frames em warehouse reprovada, 3.610 na legada teste02 e zero elegíveis. Esses números são referências de aceite. Preservar hashes e 169 testes anteriores, testar API, interface e isolamento da raiz. Documentar inicialização.

### E4-I2 — Replay

Servir MP4 original por HTTP Range. Play, pausa, seek, velocidade e passo individual. Associar mediaTime aos PTS reais com a origem do vídeo verificada. Confirmar o frame por decodificação a partir do keyframe anterior com FFmpeg quando necessário. Evitar parser próprio sem necessidade demonstrada. Em ambiguidade indicar sincronização indisponível. Exibir frame_id, timestamps, delta, idade, validade, valores e dois joysticks. Conferir exatamente 100 frames por demonstração, incluindo extremos e seeks aleatórios, PTS e respectivos comandos.

### E4-I3 — Timeline, qualidade e analytics

uPlot, cursor sincronizado, zoom, seleção, quatro eixos, eventos, feedback, exclusões e irregularidades. Relatório oficial e diagnósticos de intervalos abaixo de 13 e 8 ms, distribuição, FPS máximo local e janelas degradadas. Preservar critérios oficiais. Force Feedback não comprova colisões ou intensidade. Comparar histogramas, percentis, centro, extremos, simultaneidade e cobertura. Centro do throttle corresponde a cerca de meia escala.

Consolidar sessões, frames disponíveis, válidos, excluídos, candidatos e elegíveis, duração útil e distribuição agregada. Reproduzir métricas oficiais, degradação de warehouse e contagem dos candidatos I5.

### E4-I4 — Curadoria

Selecionar, motivar, editar e remover exclusões em [início, fim) monotônico. Antes da implementação autorizar a interface de escrita de annotations.jsonl. Reutilizar load_annotations, digest oficial, validate_session, publish_verdict e published_conflict. Aprovação humana explícita vinculada ao conteúdo. Revalidação assíncrona com progresso. ETag e If-Match com trava por sessão e reconferência de alterações externas pela CLI. Suspender elegibilidade em revisão obsoleta, contradição ou validação pendente. Verificar o contrato de iter_training_frames antes do consumo.

Demonstrar em cópias temporárias a invalidação de aprovações, concorrência, exclusões exatas, rejeição terminal e impossibilidade de contornar reprovação técnica. Legadas somente para consulta. Alterar o recorder exige autorização própria.

### E4-I5 — Integração

Reproduzir as duas demonstrações completas de cinco minutos, verificar hashes e regressões, medir memória, fluidez e responsividade. Validar visualmente os controles e o fluxo de revisão com o responsável. Registrar limitações de latência física, seek e integridade. Splits, datasets derivados e treinamento ficam fora desta etapa.

## Inicialização local do E4-I1

Com o ambiente do projeto e `frontend/node_modules` preparados, execute na raiz do repositório

```bash
npm --prefix frontend run build
.venv/bin/python -B scripts/dataset_explorer.py
```

Abra [o catálogo](http://127.0.0.1:8765/) e encerre com Ctrl+C. Use **Atualizar** para reler o acervo. Os totais abrangem todas as sessões, mesmo com filtros ativos. Um traço indica valor indisponível. Em sessões legadas sem duração publicada, a estimativa usa os intervalos entre frames e o FPS efetivo. Só um parecer de elegibilidade positivo e consistente aciona a confirmação pelo validador em memória.

Para reproduzir os testes, deixe a porta 8765 livre e use o Chrome instalado após compilar a interface.

```bash
.venv/bin/python -m pip check
.venv/bin/python -B -W error::ResourceWarning -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run test:e2e
```

[Captura do catálogo com as 11 sessões](dataset_explorer.png)
