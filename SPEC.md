# NeuroPilot — Especificação oficial

Versão: 1.0 | Status: especificação inicial aprovada em princípio pelo responsável.

## 1. Objetivo
Desenvolver um agente capaz de pilotar autonomamente um drone dentro do simulador FPV utilizado pelo responsável, a partir de observações visuais e demonstrações humanas. O sucesso principal é o voo autônomo em loop fechado no próprio jogo, sem intervenção humana durante a execução avaliada.

Reinforcement Learning (RL) é uma etapa posterior de aprimoramento. Transfer Learning e publicação científica são possibilidades opcionais, não condições de sucesso.

## 2. Escopo e governança
- Trabalhar exclusivamente com o simulador FPV alvo e dados relacionados à pilotagem.
- Não executar CartPole, LunarLander, MountainCar ou benchmarks de outros jogos.
- Não criar simulador próprio, integração com drone físico, aplicações paralelas ou infraestrutura não solicitada.
- Alterações de escopo, arquitetura aprovada e ordem das etapas exigem autorização explícita do responsável.
- Não iniciar etapas futuras sem aprovação da etapa anterior. Em bloqueios, apresentar evidências e alternativas diretamente relacionadas ao objetivo.
- Priorizar implementação mínima, reutilização de código compatível e economia de tokens e recursos.

## 3. Ambiente
Ubuntu 24.04/X11, RTX 4060 8 GB, controle ThrustMaster XB1, Steam/Proton quando aplicável. Estes são dados históricos a confirmar localmente. Preferir ambiente exclusivo `neuropilot`; auditar primeiro o venv existente e o Conda. Não modificar `tf_env`, outros ambientes, driver NVIDIA ou CUDA do sistema. Qualquer instalação sistêmica ou alteração de permissões requer autorização. Verificar compatibilidade PyTorch/CUDA antes de instalar; não instalar CUDA Toolkit por padrão.

## 4. Arquitetura funcional
### Coleta humana
Simulador → captura visual e captura de controle físico simultâneas → sincronização → vídeo e tabelas Parquet → dataset híbrido.
### Execução autônoma
Simulador → captura visual → pré-processamento → política neural → quatro comandos → controle virtual → simulador.
O agente deve operar em loop fechado, sem depender de vídeo pré-gravado durante a pilotagem autônoma.

## 5. Controle programático (bloqueador P0)
Validar `evdev/uinput` no próprio jogo antes de treinar. Confirmar reconhecimento, calibração e resposta independente de throttle, yaw, pitch e roll. Testar comandos limitados, inicialmente na tela de calibração e depois em voo. Implementar parada manual, timeout/watchdog e retorno ao controle humano; verificar empiricamente o estado seguro (incluindo throttle mínimo). Não presumir que o Steam ou o jogo aceita um dispositivo apenas porque o Linux o reconhece. Não contornar proteções do jogo.

## 6. Dados
Seguir DATASET.md. Preservar vídeo original, eventos brutos, timestamps e calibração. Exceção autorizada em 14/12/2026 (E4-I4): o responsável pode apagar fisicamente trechos de uma sessão, com confirmação humana explícita (DATASET.md seção 12). Os dados brutos permanecem íntegros até a confirmação e durante o processamento; depois da publicação, só os dados mantidos ficam na sessão oficial. Calibração, timestamps originais e evidência de captura do que foi mantido continuam preservados. A coleta deve ocorrer durante pilotagem humana real no jogo. Não usar dados artificiais como substitutos das demonstrações; fixtures sintéticas são permitidas somente em testes unitários.

## 7. Aprendizado
Começar por Behavioral Cloning: regressão supervisionada dos quatro eixos a partir de imagens. Baseline CNN simples; comparar frame stacking, CNN+GRU e CNN+LSTM apenas se houver justificativa e autorização. A arquitetura temporal original é candidata, não obrigação. Usar somente frames presentes ou passados como entrada. Throttle em [0,1] e demais eixos em [-1,1], após calibração. Saída sigmoid ou tanh reescalada para throttle e tanh para demais eixos. Preservar proporção visual no pré-processamento. Separar treino/validação/teste por sessões completas, antes de criar janelas temporais.

## 8. Avaliação
Offline: MAE/RMSE por eixo, comparação com baseline simples, latência de inferência. Online: tempo de voo, colisões, obstáculos ultrapassados, conclusão de percurso, intervenções e latência ponta a ponta. Definir percurso, condições iniciais, número de tentativas e limiares de aceitação com o responsável antes do teste final. Métricas offline não comprovam autonomia. Registrar vídeos e logs das tentativas, inclusive falhas.

## 9. Evolução opcional
Human-in-the-loop e DAgger somente após primeiro teste autônomo. RL somente após demonstrar observação, ação, recompensa, término e reset confiáveis no simulador alvo. Investigar telemetria/API legítima ou sinais visuais; não inventar recompensas nem presumir acesso ao estado interno. Transfer Learning entre simuladores e artigo científico somente mediante autorização posterior.

## 10. Estado e limitações
Controle virtual, sincronização real, acesso a telemetria e autonomia ainda não comprovados. Nenhum teste anterior em outro jogo constitui evidência de sucesso. ROADMAP.md define os gates; o responsável aprova cada avanço.
