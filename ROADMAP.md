# NeuroPilot — Roadmap com gates de aprovação

Somente uma etapa ativa por vez. O responsável aprova cada gate com evidência real. Status inicial: etapa 01 pendente; demais bloqueadas.

| Etapa | Entrega | Gate de aprovação |
|---|---|---|
| 01 | Auditoria e ambiente isolado | Python, GPU, captura e leitura do controle verificados; nenhuma alteração em tf_env |
| 02 | Controle virtual no FPV | Jogo reconhece e responde aos quatro eixos; parada e retomada humana demonstradas |
| 03 | Data Recorder | Partida humana curta com vídeo e eventos sincronizados, sem perdas inexplicadas |
| 04 | Dataset Explorer | Dataset validado e reprodução com eixos sincronizados; relatório de qualidade |
| 05 | Behavioral Cloning | Baseline treinado com dados FPV reais, split por sessão e avaliação offline reproduzível |
| 06 | Autonomous Pilot | Modelo controla o drone em loop fechado; tentativas gravadas e avaliadas no jogo |
| 07 | Human-in-the-loop | Se necessário, correções humanas incorporadas com avaliação comparativa |
| 08 | Reinforcement Learning | Se autorizado, recompensa, término e reset comprovados; comparação com política supervisionada |
| 09 | Avaliação adicional | Transfer Learning, MLOps e artigo somente se autorizados e úteis |

## Situação vigente confirmada pelo responsável

Felipe Sembay confirmou a conclusão da Etapa 04 e aprovou seu gate, incluindo Dataset Explorer, curadoria, edição física das sessões, auditorias e otimização de desempenho. A tabela de 2026-12-13 permanece como registro histórico.

| Etapa ou incremento | Situação vigente |
|---|---|
| 04 | Concluída, gate aprovado pelo responsável |
| 05 | Em andamento (investigação experimental de Behavioral Cloning encerrada por decisão do pesquisador; avaliação final protegida `E05-I7` pendente — não declarar Etapa 05 integralmente encerrada até aprovação de `E05-I7`) |
| E05-I1 a E05-I6.1 | Concluídos (infraestrutura BC, snapshots V0/V2.1/V3, baselines BC-00, arquiteturas BC-01..BC-05, métricas auditadas v2.0 e investigação V4) |
| E05-I6.2 | Concluída após correções da auditoria independente e validação integral (treinamentos V5-A/V5-B executados, revisão `v2.1` de overfitting aplicada, contrato de inferência formalizado e publicação seletiva validada) |
| E05-I7 | Pendente (avaliação final única sobre holdouts protegidos `test` e `ood`, ainda intactos e bloqueados) |
| 06 | Pendente (implementação do Autonomous Pilot em malha fechada aguarda autorização explícita) |

Durante a V5, `val_takeoff_landing_01` e `val_obstacles_01` permaneceram exclusivas de avaliação complementar. A investigação experimental de Behavioral Cloning foi encerrada nesta fase por decisão do pesquisador (sem novas sementes nem V6), registrando `BC-01 V3` e `BC-01 V5-B` como candidatos operacionais prioritários com perfis complementares (`V5-A`, `V4-C` e `BC-03 MobileNetV3` preservados como alternativos). Nenhuma métrica offline comprova autonomia em voo real.

## Situação em 2026-12-13

| Etapa / incremento | Situação |
|---|---|
| 01, 02 | Concluídas |
| 03 | Concluída, com ressalvas (v0.3.0) |
| 04 · E4-I1 (catálogo) | Encerrado |
| 04 · E4-I1.1 (gerenciamento, gravação, temas) | Aprovado pelo responsável após gravação real; encerrado |
| 04 · E4-I2 em diante | Não iniciados; aguardam autorização |
| 05 a 09 | Bloqueadas |

Naquela data, o gate da etapa 04 estava pendente e exigia reprodução sincronizada com os quatro eixos.

## Etapa 01 — tarefa inicial
Auditoria somente leitura: listar ambientes Conda e venvs relevantes, versões Python, driver/GPU, FFmpeg/NVENC, bibliotecas existentes, sessão gráfica, controle físico, acesso a /dev/uinput e arquivos reaproveitáveis. Identificar o nome/versão do jogo alvo e forma de execução. Apresentar plano mínimo de ambiente exclusivo e aguardar autorização para alterações. Não instalar nada durante a auditoria.

## Etapa 02 — tarefa seguinte
Criar PoC mínima de controle virtual. Validar no Linux e no jogo, primeiro na calibração e depois com comandos controlados. Testar quatro eixos, interrupção e devolução do controle. Não treinar redes. Não declarar sucesso sem confirmação do responsável dentro do jogo.

## Registro obrigatório de cada entrega
- Etapa e objetivo.
- Arquivos alterados e comandos executados.
- Testes e evidências reais.
- Limitações, decisões não aprovadas e bloqueios.
- Resultado do gate: pendente, aprovado pelo responsável ou reprovado.

Não iniciar automaticamente a etapa seguinte. Não usar quantidade de testes unitários ou linhas de código como indicador de autonomia.
