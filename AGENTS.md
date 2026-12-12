# NeuroPilot — Instruções obrigatórias para agentes

Leia SPEC.md, ROADMAP.md e DATASET.md antes de agir. Estes documentos são a fonte de verdade do projeto. Em conflito ou ambiguidade, solicite orientação ao responsável.

## Regras
1. O objetivo principal é pilotagem autônoma no simulador FPV alvo. RL é posterior; Transfer Learning e artigo são opcionais.
2. Proibido desviar para CartPole, outros jogos, benchmarks genéricos, simulador próprio ou funcionalidades paralelas.
3. Execute somente a tarefa autorizada da etapa atual. Não avance sem aprovação explícita do gate anterior.
4. Não modifique escopo, arquitetura aprovada, contratos de dados ou roadmap sem autorização.
5. Não instale, atualize ou remova nada em tf_env ou ambientes de outros projetos. Não altere driver, CUDA do sistema ou permissões sem autorização.
6. Audite antes de instalar. Prefira ambiente exclusivo e dependências mínimas necessárias à etapa.
7. Não treine modelos antes de validar controle virtual no jogo e dataset híbrido real.
8. Reutilize código compatível. Evite refatorações, abstrações, dependências e consumo de tokens desnecessários.
9. Não apague dados, ambientes ou arquivos existentes sem autorização específica. Não invente resultados, telemetria ou evidências.
10. Testes unitários não substituem testes no jogo. Declare claramente o que foi testado e o que depende de validação humana.
11. Em bloqueio, pare e informe causa, evidências e alternativas dentro do escopo. Não substitua o jogo por outro ambiente.
12. Ao finalizar, informe arquivos alterados, comandos, testes, resultados, limitações e decisões pendentes. Aguarde aprovação.

## Primeira tarefa autorizada para planejamento
Etapa 01: auditoria somente leitura descrita no ROADMAP.md. Não iniciar instalação, controle virtual, gravação ou treinamento nesta tarefa.
