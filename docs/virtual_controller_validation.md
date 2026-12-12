# Etapa 02 — Controle virtual

Gate pendente. Objetivo: confirmar controle dentro do FPV Drone Simulator, parada e retomada humana.

## Implementação e verificações

- src/neuropilot/virtual_controller.py cria o NeuroPilot FPV por evdev.UInput. Cada pulso sincroniza os quatro eixos no mesmo relatório, dura até dois segundos e restaura o estado inicial. O encerramento libera o dispositivo.
- scripts/test_virtual_controller.py consulta ABS_Y do ThrustMaster sem acesso exclusivo após o piloto indicar mínimo. A auditoria confirmou o eixo, mas deixou a polaridade do jogo em aberto. O diagnóstico escolhe o extremo medido e exige conferir o indicador de mínimo no jogo antes de testar movimentos.
- Todos os eixos usam -32768 a 32767. Os centros utilizados são ABS_X=120 (yaw), ABS_RY=-1 (pitch) e ABS_RX=-557 (roll). Os comandos positivos indicam direita, frente e direita, respectivamente.
- Verificação local com .venv/bin/python -B e unittest.mock: duas polaridades de throttle, saturação, centros, sincronização e restauração após KeyboardInterrupt passaram com UInput simulado.
- Comando interativo: .venv/bin/python -B scripts/test_virtual_controller.py. Cada pulso exige confirmação. Pendente medir o mínimo físico, identificar o nó Linux, confirmar no jogo seleção, calibração, resposta separada e simultânea, interrupção e retomada pelo ThrustMaster. Se o jogo não reconhecer o dispositivo, interromper e registrar a observação do piloto.

## Ressalva aceita na Etapa 01

A Etapa 01 foi aprovada com ressalvas. Foram observados 13 ajustes de DTS, 13 intervalos de apresentação de duração zero, lacuna máxima de 216,67 ms e 111 pares de frames consecutivos idênticos. A quantidade de frames perdidos na origem permanece indeterminada. A resolução é obrigatória na Etapa 03.

## Reconhecimento no Linux

Com o piloto segurando o throttle físico no mínimo, o diagnóstico leu ABS_Y=32767. O Linux expôs NeuroPilot FPV em /dev/input/event19 nesta execução. A leitura do nó virtual confirmou ABS_Y=32767, ABS_X=120, ABS_RY=-1 e ABS_RX=-557, todos com limites -32768 a 32767. O dispositivo permanece aberto na configuração inicial, aguardando confirmação visual no simulador. Nenhum pulso de teste foi enviado.

## Bloqueio no simulador

Com o jogo já aberto e o dispositivo ativo no Linux, o piloto informou que NeuroPilot FPV não apareceu na lista de controles. O diagnóstico foi encerrado com `sair` e retornou código 0. Nenhum pulso foi enviado e o jogo não foi reiniciado. A causa da ausência na lista é desconhecida. Seleção, calibração, resposta dos eixos, interrupção em voo e retomada humana continuam sem validação. Etapa 02 interrompida, gate pendente.

O piloto corrigiu a observação anterior: viu uma indicação no canto inferior da tela. Ainda é preciso confirmar o nome exibido e se o controle pode ser selecionado na configuração. A primeira instância já havia sido encerrada quando a correção chegou.

Na segunda instância, o piloto voltou a indicar o mínimo físico e a leitura repetiu ABS_Y=32767. O Linux criou novamente NeuroPilot FPV em /dev/input/event19, com os quatro valores iniciais conferidos. O diagnóstico aguarda a seleção no jogo, sem pulsos enviados.

Na segunda tentativa, com o dispositivo virtual ativo, o piloto informou que a tela do jogo mostrava apenas a opção teclado marcada e que o ThrustMaster físico continuava funcionando. O piloto não encontrou um seletor para o NeuroPilot FPV. A origem do aviso no canto permanece desconhecida. Essa observação deixa em aberto se o simulador recebe eventos virtuais. A segunda instância foi encerrada com `sair`, código 0, sem pulsos ou reinicialização do jogo. Gate pendente.

## Verificação no Steam

Em 11/12/2026 às 23:57:13, a instância recriada apareceu em /dev/input/event20 com throttle=32767, yaw=120, pitch=-1 e roll=-557. O log ~/.local/share/Steam/logs/controller.txt registrou “Product: NeuroPilot FPV”, abertura do dispositivo de índice 1 e mapeamento SDL leftx:a0, lefty:a1, rightx:a2, righty:a3. controller_ui.txt também registrou a conexão do controle 1. A resposta dos indicadores no teste de entradas do Steam e a resposta do jogo seguem pendentes. Nenhum pulso enviado nesta instanciação.

O operador confirmou a abertura do teste de entradas do Steam e autorizou yaw. Foi executado uma vez controller.pulse(yaw=0.2, seconds=0.5). Após o pulso, a consulta no nó Linux mediu yaw=120, throttle=32767, pitch=-1 e roll=-557. A confirmação visual do indicador horizontal esquerdo no Steam está pendente.

O piloto informou que não observou alteração no primeiro teste de yaw no Steam. Na repetição autorizada, após contagem de 3 segundos, a sessão de diagnóstico enviou um quadro com ABS_X=16444 (yaw +50%), ABS_Y=32767 (throttle mínimo), ABS_RY=-1 e ABS_RX=-557. Leituras diretas por absinfo no nó virtual em 1,0 s e 4,0 s confirmaram os quatro valores. Em 5,0 s, após o retorno automático, a leitura confirmou ABS_X=120 e os mesmos valores nos demais eixos. O pulso foi executado diretamente na sessão existente, sem alteração da implementação. Aguardando confirmação visual no Steam.

O piloto confirmou visualmente no teste de entradas do Steam o deslocamento do indicador horizontal esquerdo para a direita e seu retorno ao centro no pulso de yaw de +50% por 5 s. A resposta do Steam a yaw está verificada. A resposta do simulador permanece pendente.

Com o drone no solo e autorização do piloto, foi executado um único controller.pulse(throttle=0.15, seconds=1), com ABS_Y comandado em 22937. Após o pulso, a leitura do nó virtual confirmou ABS_Y=32767, ABS_X=120, ABS_RY=-1 e ABS_RX=-557. A resposta visual do simulador aguarda relato do piloto.

O operador não observou reação do simulador ao pulso de throttle de 15% por 1 s com o controle físico conectado. O limiar de decolagem é desconhecido. O operador sugeriu observar um comando por 5 s.

Após autorização explícita e contagem de 3 segundos, foi aplicado um único pulso de throttle de 50% por 5 s. No nó Linux, ABS_Y=0 em 1,0 s e 4,0 s. Em 5,0 s, a leitura confirmou retorno ao mínimo ABS_Y=32767. Nas três leituras, yaw=120, pitch=-1 e roll=-557. A resposta do simulador aguarda confirmação visual.

O piloto informou que o drone não decolou em nenhum momento do pulso de 50% por 5 s com o controle físico conectado. O relato confirma ausência de decolagem. Outras reações visíveis do simulador ainda não foram esclarecidas.

Após a desconexão informada pelo piloto, /proc/bus/input/devices listava NeuroPilot FPV e já não listava o ThrustMaster. Com autorização, repetiu-se uma vez o throttle de 50% por 5 s, após contagem de 3 segundos. Em 1,0 s e 4,0 s, o nó Linux reportou ABS_Y=0. Em 5,0 s, reportou ABS_Y=32767. Nas três leituras, ABS_X=120, ABS_RY=-1 e ABS_RX=-557. Aguardando observação do piloto no jogo.

O piloto confirmou que, com o ThrustMaster desconectado, não observou reação do drone nem do indicador de throttle durante o pulso. O NeuroPilot FPV permanece ativo no mínimo. O próximo teste previsto é iniciar novamente o AppID 691730 com o dispositivo virtual já presente, mediante autorização do piloto.

Após autorização do piloto, a janela 0x9200003 do AppID 691730 foi fechada via WM_DELETE_WINDOW. O fechamento foi verificado antes de executar steam -applaunch 691730. xwininfo confirmou a nova janela 0x9000003 do FPV Drone Simulator em 1920×1080+1920+0. O ThrustMaster estava desconectado antes da abertura. A mesma instância NeuroPilot FPV permaneceu ativa em /dev/input/event20. Após o relançamento, a leitura confirmou ABS_Y=32767, ABS_X=120, ABS_RY=-1 e ABS_RX=-557. Nenhum pulso foi enviado durante a reinicialização.

Com o simulador reiniciado, o piloto confirmou o drone no solo e autorizou a repetição. Após contagem de 3 segundos, um único pulso de throttle de 50% foi aplicado por 5 s. Em 1,0 s e 4,0 s, o Linux leu ABS_Y=0. Em 5,0 s, confirmou retorno ao mínimo ABS_Y=32767. Nas três leituras, ABS_X=120, ABS_RY=-1 e ABS_RX=-557. A resposta no simulador aguarda confirmação visual.

## Diagnóstico após a reinicialização

O operador informou ausência de mudança no jogo com o throttle a 50% por 5 s. No mapeamento linear usado, 50% corresponde ao centro bruto de ABS_Y (0), 0% a 32767 e 100% a -32768. Continua desconhecido o significado efetivo do centro para o simulador.

| Item | ThrustMaster físico | NeuroPilot FPV |
|---|---|---|
| Identificação Steam | 24c6:581a, perfil Xbox One | 0001:0001, perfil genérico |
| Capacidades | Dois sticks, dois gatilhos, direcional e vários botões | Dois sticks, quatro eixos e um botão anunciado |
| Mapeamento SDL | leftx:a0, lefty:a1, rightx:a3, righty:a4 | leftx:a0, lefty:a1, rightx:a2, righty:a3 |
| Eixos de voo | ABS_X/Y/RX/RY, -32768 a 32767 | Mesmos códigos e limites |

O Steam carregou controller_generic_gamepad_joystick.vdf para o AppID 691730 e registrou XInput habilitado no perfil carregado para o jogo. O log Unity output_log.txt registra um dispositivo XInput::1 e alternância entre “Virtual Controller” e “XInput Controller”. Não identifica NeuroPilot por nome nem registra valores de throttle. O nome interno “Virtual Controller” não permite atribuir os eventos ao dispositivo criado por Python. A leitura do controle físico vem do log de conexão do Steam e da auditoria anterior à desconexão.

Os testes anteriores não mediram o foco da janela no instante do pulso nem o ABS_Y do controle intermediário Microsoft X-Box 360 pad 0 (28de:11ff). Essas verificações permitem distinguir entrada no Linux, encaminhamento pelo Steam e resposta no jogo. Nesta análise não houve novo pulso nem alteração de código ou configuração. Gate pendente.

Após autorização, a janela ativa foi conferida pelo X11 (WM_CLASS steam_app_691730 e WM_NAME FPV Drone Simulator) imediatamente antes de um único pulso de throttle de 100% por 2 s. Leituras de ABS_Y no NeuroPilot e no Xbox virtual do Steam (/dev/input/event9), nessa ordem: antes (32767, 32767), em 0,25 s, 1,00 s e 1,75 s (-32768, -32767), após o retorno (32767, 32767). Isso confirma o encaminhamento do eixo até o controle Xbox virtual. O efeito no simulador aguarda confirmação visual.

O piloto confirmou visualmente que o drone decolou durante o pulso de throttle de 100% por 2 s. Throttle virtual validado dentro do FPV Drone Simulator nesta condição. Os testes não determinaram o limiar de decolagem. Encerrada a investigação de reconhecimento. Yaw, pitch e roll ainda precisam de confirmação no jogo, assim como comandos simultâneos, interrupção e retomada humana. Gate da Etapa 02 pendente.

Teste de yaw em voo autorizado, com o jogo em foco. O nó do NeuroPilot confirmou ABS_Y=-32768 no pulso de 2 s. ABS_X iniciou em 120 e passou a 16444 (+50% à direita) no segundo final. ABS_RY=-1 e ABS_RX=-557 nas duas leituras. Após o pulso, a leitura confirmou ABS_Y=32767 e ABS_X=120, com pitch e roll centralizados. O sentido do giro no jogo aguarda observação do piloto.

O piloto confirmou que o drone girou para a direita durante o teste de yaw. Yaw positivo em ABS_X está validado no simulador com throttle aplicado simultaneamente. Throttle e yaw têm confirmação visual. Pitch, roll, interrupção e retomada humana seguem pendentes.

Teste de pitch autorizado com o simulador em foco. O nó virtual confirmou ABS_Y=-32768 durante o comando de throttle de 2 s. ABS_RY passou de -1 para -16384 (50% para a frente) no segundo final. ABS_X=120 e ABS_RX=-557 nas três leituras. Ao fim, ABS_RY voltou a -1 e ABS_Y a 32767. A resposta do drone ao pitch aguarda confirmação visual.

O piloto observou inclinação perceptível do nariz durante o pulso de pitch. A resposta do eixo está confirmada no jogo. O relato ainda não distingue nariz para baixo de nariz para cima, portanto a direção do pitch positivo permanece pendente.

O piloto confirmou que o nariz baixou durante o comando de pitch para a frente. A direção está validada no simulador: pitch normalizado +0,5, ABS_RY=-16384. Throttle, yaw à direita e pitch para a frente têm confirmação visual.

Teste de roll à direita autorizado, com o jogo em foco. O nó virtual confirmou throttle a 100% (ABS_Y=-32768) e roll inicialmente centralizado (ABS_RX=-557). No segundo final, ABS_RX passou a 16105 (+50%). Após os 2 s, ABS_Y voltou a 32767 e ABS_RX a -557. Yaw e pitch permaneceram nos centros nas três leituras. A resposta no jogo aguarda confirmação visual.

O piloto confirmou que o lado direito do drone baixou durante o comando roll à direita. Direção validada: roll normalizado +0,5, ABS_RX=16105. Os quatro eixos têm resposta direcional observada no jogo. Seguem pendentes teste de comandos simultâneos adicionais, interrupção segura e retomada humana.

## Validações finais (12/12/2026, sessão Claude Code)

Plano autorizado pelo responsável. Script novo: `scripts/diagnose_etapa02.py` (um único dispositivo, comandos por FIFO, SIGINT/SIGTERM/SIGHUP restauram o repouso e liberam o dispositivo; SIGKILL não é tratável). O módulo `virtual_controller.py` não foi alterado. O caminho de interrupção foi exercitado somente com UInput simulado: último quadro em repouso e dispositivo fechado. Log real: `data/sessions/_diagnostics/etapa02-final.log`.

- PID 1983360 (processo anterior) confirmado por linha de comando, diretório e descritores de `/dev/uinput` e `event20`; repouso ABS_Y=32767, 120, -1, -557. Encerrado com SIGTERM; nenhum NeuroPilot FPV restou.
- Nova instância (PID 2051509): NeuroPilot FPV em `/dev/input/event9`, Xbox virtual do Steam (28de:11ff, "pad 1") em `/dev/input/event19`. ThrustMaster desconectado. `winedevice.exe` mantém `event19` aberto.
- Teste 0 (throttle 15%, 0,5 s, simulador em foco): Xbox leu ABS_Y 0 → 22938 → 32767. Antes da primeira mudança o Xbox lia zero em todos os eixos.
- Teste 1 (throttle 100%, yaw/pitch/roll +50%, 2 s, simulador em foco): NeuroPilot -32768/16444/-16384/16105; Xbox -32767/16444/-16383/16105; repouso restaurado em ambos.
- **Resultado no jogo: o responsável informou que o drone não saiu do lugar em nenhum dos testes.** Teste 1 reprovado no simulador, apesar do encaminhamento até o Xbox virtual.
- Causa não confirmada. Hipótese: o jogo, aberto antes da recriação do dispositivo, registrou desconexão e reconexão do joystick no `output_log.txt` e não voltou a usar a entrada. O sucesso anterior a 100% ocorreu com o jogo iniciado com o dispositivo já presente.
- Teste 2 (interrupção) e retomada humana não executados. Gate da Etapa 02: **pendente**.

### Reprodução do teste de decolagem (12/12/2026)

`scripts/diagnose_etapa02_takeoff.py` escreve no nó evdev do dispositivo já aberto, com o mesmo `VirtualController.pulse`, sem criar outro. Throttle 100% por 2 s, demais eixos nos centros, ThrustMaster desconectado, tela de voo, sem menu.

| Teste | Condição | Xbox Steam antes/durante/depois | Jogo (relato do responsável) |
|---|---|---|---|
| A | Simulador aberto antes da recriação do dispositivo | 32767 / -32767 / 32767 (`event19`) | Não se moveu |
| B | Simulador fechado (WM_DELETE_WINDOW) e reaberto com o dispositivo ativo | 32767 / -32767 / 32767 (`event20`) | **Decolou** |

Logs: `data/sessions/_diagnostics/etapa02-testeA.log` e `etapa02-testeB.log`. Os valores no Linux e no Steam foram iguais nos dois testes; a mudança aplicada foi reiniciar o simulador (o Steam também recriou o Xbox virtual). Isso é consistente com o jogo não usar o joystick reconectado em execução, sem comprovar o mecanismo interno. Condição operacional adotada: criar o dispositivo virtual antes de abrir o simulador.

### Validação 1: quatro comandos simultâneos (12/12/2026) — aprovada

Após o Teste B, comando `quad` (throttle 100%, yaw, pitch e roll +50%, 2 s). NeuroPilot -32768/16444/-16384/16105; Xbox Steam (`event20`) -32767/16444/-16383/16105; repouso restaurado em ambos. O responsável confirmou no jogo, juntos: subida, giro à direita, nariz baixando e lado direito baixando.

### Validação 2: interrupção com SIGINT (12/12/2026) — aprovada

Comando `int`: mesmo quadro de quatro eixos, `SIGINT` enviado pelo próprio processo 0,7 s após o início. NeuroPilot e Xbox Steam (`event20`) leram throttle 32767 e centros antes do fechamento. O processo encerrou com código 0; NeuroPilot FPV e Xbox virtual do Steam deixaram de existir (confirmado também 10 s depois). Relato do responsável: houve um impulso rápido, o drone parou e caiu de volta ao solo. SIGTERM e SIGHUP usam o mesmo tratador, mas não foram testados no jogo; SIGKILL não é tratável. O SIGINT foi automático, não um Ctrl+C digitado.

### Validação 3: retomada humana (12/12/2026) — aprovada

Após a validação 2, o responsável reconectou o ThrustMaster e informou que os quatro comandos responderam no jogo.

## Resultado do gate da Etapa 02

| Requisito | Resultado |
|---|---|
| Jogo reconhece e responde aos quatro eixos, isolados | Confirmado (sessão Codex) |
| Quatro comandos simultâneos | Confirmado |
| Interrupção com retorno ao mínimo e liberação | Confirmado com SIGINT |
| Retomada humana pelo ThrustMaster | Confirmado |

**Gate: pendente de aprovação do responsável.** As anotações "pendente" das seções anteriores refletem o momento em que foram escritas.

Limitações:

- O simulador precisa ser aberto (ou reiniciado) com o dispositivo virtual já ativo; recriado com o jogo aberto, o comando chegou ao Xbox virtual e o drone não se moveu.
- Antes da primeira mudança de eixo, o Xbox virtual pode ler zero (throttle no centro bruto). Também foi observado zerado entre pulsos, sem causa confirmada. Convém verificar isso antes de qualquer piloto autônomo.
- O comando é limitado a 2 s por pulso; não há watchdog independente do processo. SIGTERM/SIGHUP não testados no jogo; SIGKILL e travamento do processo não estão cobertos. `virtual_controller.py` sozinho não trata SIGTERM/SIGHUP (só o script de diagnóstico).
- O envio contínuo de comandos (frequência de controle) não foi testado.

## Aprovação do gate da Etapa 02 (12/12/2026)

**Resultado: aprovado com ressalvas pelo responsável** (aprovação funcional). Substitui o status "pendente" registrado acima.

Débitos técnicos obrigatórios antes da liberação do primeiro voo autônomo (não implementados):

1. Watchdog independente.
2. Tratamento de SIGTERM e SIGHUP no módulo principal.
3. Validação de falhas, travamentos e perda de comunicação.
4. Validação do envio contínuo de comandos.
5. Procedimento reproduzível de inicialização do dispositivo virtual antes do simulador.
6. Verificação do estado inicial dos eixos do Xbox virtual.
7. Calibração da resposta do throttle.

Essas pendências não bloqueiam a coleta de dados nem o treinamento offline; bloqueiam a liberação do voo autônomo.
