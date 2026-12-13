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

## Situação em 2026-12-13

| Etapa / incremento | Situação |
|---|---|
| 01, 02 | Concluídas |
| 03 | Concluída, com ressalvas (v0.3.0) |
| 04 · E4-I1 (catálogo) | Encerrado |
| 04 · E4-I1.1 (gerenciamento, gravação, temas) | Aprovado pelo responsável após gravação real; encerrado |
| 04 · E4-I2 em diante | Não iniciados; aguardam autorização |
| 05 a 09 | Bloqueadas |

O gate da etapa 04 continua pendente: exige reprodução sincronizada com os quatro eixos.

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
