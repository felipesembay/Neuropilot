# Auditoria do ambiente NeuroPilot

Etapa 01 · 11/12/2026 · Aprovação pendente

## Evidências locais

| Item | Resultado |
|---|---|
| Sistema e vídeo | Ubuntu 24.04.4 LTS, kernel 6.14.0-33-generic, sessão X11 com Xorg. Display `:1`, área total de 3840×1080. A região do jogo ainda precisa ser identificada. |
| GPU e driver | No host, NVIDIA GeForce RTX 4060 com 8188 MiB de VRAM. Driver 580.196.07 anuncia suporte CUDA até 13.0. |
| Toolkit | Pacote Ubuntu nvidia-cuda-toolkit 12.0.140~12.0.1-4build4. Compilador /usr/bin/nvcc 12.0.140. |
| Captura e codificação | FFmpeg 6.1.1-3ubuntu5 lista x11grab e os encoders h264_nvenc, hevc_nvenc e av1_nvenc. Captura e codificação durante o jogo seguem sem medição. |
| Controle | O kernel identifica ThrustMaster XB1 Classic Controller em /dev/input/event9 e /dev/input/js0. No host, event9 pertence a root:input e a ACL efetiva concede leitura e escrita a felipe. test -r confirmou acesso. Também aparecem teclado, mouse e dispositivos de áudio. |
| Controle virtual | /dev/uinput existe no host, pertence a root:root, modo 0660 e ACL efetiva rw para felipe. test -w confirmou acesso. Nenhum comando foi injetado. |
| Steam e simulador | /usr/bin/steam instalado. A biblioteca ~/.local/share/Steam contém FPV Drone Simulator, AppID 691730, build 2395199, StateFlags 4. O executável instalado é FPV drone simulator.exe. O prefixo steamapps/compatdata/691730 registra Proton Experimental em config_info. Não foi aberta uma partida. |
| Disco | Volume do projeto /dev/nvme1n1p2 com 915 GiB totais, 146 GiB disponíveis e 84% de uso, segundo df -h. |

## Python e ambientes

O sistema oferece Python 3.12.3 e 3.11.15. O pacote python3.12-venv está instalado. Os prefixos registrados em ~/.conda/environments.txt foram conferidos consultando a versão de cada interpretador.

| Raiz | Ambientes e versões de Python |
|---|---|
| ~/anaconda3 | base 3.9.7, ML 3.10.18, IA 3.10.18, voice_separation 3.9.23, backtest 3.11.14, ts 3.10.19, regression 3.12.12 |
| ~/miniconda3 | base 3.13.5, tf_env 3.8.20 |

Em ~/miniconda3/envs/tf_env, os metadados registram TensorFlow 2.13.1, Keras 2.13.1, torch 2.4.1, NumPy 1.24.3, pandas 2.0.3, PyArrow 17.0.0, cudatoolkit Conda 11.8.0 e bibliotecas NVIDIA cu11 e cu12. O inventário foi feito sem ativar o ambiente ou importar os frameworks.

VIRTUAL_ENV aponta para /home/felipe/Projeto/NeuroPilot/neuropilot, caminho inexistente. O Python resolvido pelo shell pertence ao Anaconda base. A busca por pyvenv.cfg encontrou ambientes de outros projetos, incluindo ComputaLens e ExperimentLab, e nenhum venv neste repositório. Nenhum prefixo Conda registrado se chama neuropilot. Antes da inicialização, o repositório continha os documentos oficiais e um .gitignore reutilizável.

## Configuração mínima proposta

Após aprovação, usar /usr/bin/python3.12 para criar o venv exclusivo neuropilot/ na raiz, com pacotes isolados. Para a futura validação do controle, a dependência Python proposta é evdev. Para captura posterior, já há FFmpeg do sistema com X11 e H.264 NVENC disponíveis na compilação. A seleção de PyTorch e de seu runtime CUDA fica para a etapa de aprendizado.

## Bloqueios e aprovação

A sandbox ocultou os nós de entrada e impediu a comunicação de nvidia-smi com o driver. As consultas no host confirmaram GPU e permissões efetivas. Permanecem pendentes a leitura de movimentos reais dos eixos, a captura no jogo e a validação de NVENC sob carga. A resposta do simulador ao controle virtual pertence à etapa 02. Nenhuma dessas validações foi executada nesta auditoria.

O gate da etapa 01 permanece pendente de validação prática e aprovação do responsável.

## Comandos e entregas

- Documentos e inventário por cat, ls, rg, find e git --no-optional-locks status --short.
- Sistema e GPU por uname -r, printenv, xdpyinfo, df -h ., nvidia-smi, nvcc --version e dpkg-query -W.
- Ambientes por type -a, consulta a ~/.conda/environments.txt, execução de cada python -V e leitura dos metadados Conda e dist-info.
- Captura por ffmpeg -version, ffmpeg -hide_banner -encoders e ffmpeg -hide_banner -devices.
- Entrada por /proc/bus/input/devices, id, ls -l, getfacl -cp, test -r e test -w. Steam por leitura de libraryfolders.vdf, appmanifest_691730.acf e config_info.
- Inicialização por mkdir -p e escrita de README.md, .gitignore e deste relatório. Diretórios vazios foram mantidos sem arquivos auxiliares.

## Etapa 01 após aprovação da configuração

**01A verificada.** O ambiente .venv/ já existia no início desta execução. Seu pyvenv.cfg registra criação por /usr/bin/python3.12, versão 3.12.3, com include-system-site-packages=false. O sys.prefix aponta para o .venv do projeto e sys.base_prefix para /usr. Tanto .venv/bin/pip quanto .venv/bin/python -m pip informaram pip 24.0 dentro do .venv. O inventário continha somente pip e evdev 2.0.0. A dependência já satisfeita foi registrada em requirements.txt. pip check passou e git check-ignore -v confirmou a regra .venv/ na linha 4.

**01B parcial.** Criado scripts/test_controller.py. A execução com --listar no host encontrou o ThrustMaster pelo nome e abriu o dispositivo sem acesso exclusivo. A seleção de CLOCK_MONOTONIC no descritor funcionou. Os valores abaixo vieram do dispositivo antes da confirmação de repouso pelo operador.

| Eixo | Mínimo | Máximo | Posição na consulta |
|---|---:|---:|---:|
| ABS_X | -32768 | 32767 | 231 |
| ABS_Y | -32768 | 32767 | -1 |
| ABS_RX | -32768 | 32767 | -248 |
| ABS_RY | -32768 | 32767 | -7 |
| ABS_Z e ABS_RZ | 0 | 1023 | 0 em ambos |
| ABS_HAT0X e ABS_HAT0Y | -1 | 1 | 0 em ambos |

**01C pendente.** xrandr identificou HDMI-0 em 1920×1080+0+0 e DP-2 em 1920×1080+1920+0. A consulta de janelas por título não encontrou o simulador naquele momento. Aguardam-se confirmação de repouso, movimento individual dos quatro eixos e pilotagem para captura de 10 s. Ainda não há vídeo ou métricas de ffprobe. Gate pendente.

Comandos desta execução incluíram leitura dos seis documentos, cat .venv/pyvenv.cfg, consulta de sys.executable e prefixos, pip --version, pip list, pip freeze, pip check, git check-ignore -v, .venv/bin/python scripts/test_controller.py --listar, xrandr --listactivemonitors e xwininfo -root -tree. A consulta dos dispositivos exigiu execução no host.

Com o jogo aberto, xwininfo confirmou a janela FPV Drone Simulator (steam_app_691730) em 1920×1080+1920+0, no monitor DP-2. Na primeira tentativa de leitura contínua houve SYN_DROPPED na inicialização. O script passou a descartar eventos anteriores à consulta da posição inicial após selecionar o relógio. Na repetição, a leitura contínua produziu eventos reais com timestamp monotônico, incluindo ABS_RX=-1323 em 53920652754000 ns. O mapeamento individual e o vídeo continuam pendentes.

Primeiro movimento informado como throttle: no intervalo acumulado, ABS_X, ABS_Y, ABS_RX e ABS_RY atingiram -32768 e 32767. ABS_Y terminou em -32768. A amostra acumulada é ambígua. Foi iniciada uma leitura separada para repetir o gesto.

Na repetição identificada pelo operador como throttle, ABS_Y percorreu -32768 a 32767. ABS_X variou entre -1954 e 3402 e ABS_RX entre -1208 e -1145 no recorte analisado. Apenas ABS_Y percorreu o curso completo. A última posição do recorte foi -1, próxima ao centro. Associação física confirmada: throttle → ABS_Y. A polaridade aplicada pelo jogo permanece a verificar. Evidência em data/sessions/_diagnostics/throttle-q8kA5m.log.

Ensaio de yaw (yaw-Sm269x.log): houve dois gestos separados com excursão negativa seguida de positiva e retorno ao centro. O primeiro ocorreu em ABS_RX e o último em ABS_X. No gesto final, ABS_X ficou cerca de 5,65 s abaixo de -30000 e 3,89 s acima de 30000. A identificação depende de confirmar qual gesto o operador executou como yaw.

O operador confirmou que o último gesto esquerda → direita → centro foi o yaw. Mapeamento físico confirmado: yaw → ABS_X, com valores negativos à esquerda e positivos à direita.

No gesto de pitch confirmado pelo operador, somente ABS_RY percorreu o curso completo. O movimento para a frente atingiu -32768, o movimento para trás atingiu 32767 e o retorno terminou em -1. ABS_RX variou de -5903 a 6115. Evidência em data/sessions/_diagnostics/pitch-bHVowc.log.

No gesto de roll, somente ABS_RX percorreu todo o curso. A esquerda atingiu -32768, a direita atingiu 32767 e a última leitura foi -10. ABS_RY variou de -6457 a 5855. Evidência em data/sessions/_diagnostics/roll-qYZ5Nd.log. Os quatro comandos físicos foram identificados. Resta a gravação durante pilotagem humana para o teste de captura da etapa 01.

## Resultado final da Etapa 01

Ambiente, GPU, leitura física e captura do simulador verificados. Gate pendente de aprovação do responsável.

| Comando informado pelo operador | Eixo Linux | Posição inicial no ensaio de roll |
|---|---|---:|
| Throttle | ABS_Y | 6 |
| Yaw | ABS_X | 120 |
| Pitch | ABS_RY | -1 |
| Roll | ABS_RX | -557 |

As posições são amostras brutas com o controle solto. Os logs preservam os timestamps monotônicos do kernel. Ctrl+C encerrou a leitura. Os intervalos observados e a direção de cada gesto constam nos ensaios acima.

### Captura durante pilotagem humana

Em 11/12/2026, após o operador informar que estava voando, xwininfo confirmou que a janela do FPV Drone Simulator estava visível em 1920×1080+1920+0 no DP-2. A captura selecionou essa janela por ID. O vídeo e o log estão em data/sessions/_diagnostics/voo-20261211-233714.{mp4,log}.

Comando de captura, com win obtido da janela da aplicação Steam 691730 e base apontando para o arquivo acima:

```bash
ffmpeg -nostdin -n -hide_banner -stats -f x11grab -draw_mouse 0 -framerate 60 -video_size 1920x1080 -window_id "$((win))" -i "$DISPLAY" -t 10 -an -c:v h264_nvenc -pix_fmt yuv420p -fps_mode passthrough "$base.mp4" 2>"$base.log"
```

- ffprobe -count_frames confirmou H.264, 1920×1080, 10,000 s, 600 quadros decodificados e média de 60,00 FPS.
- O log de captura contém 13 avisos de correção de DTS. O FFmpeg não exibiu contadores dup/drop. A análise de PTS por ffprobe -show_frames encontrou 584 intervalos de 16,67 ms, 13 de zero, um de 33,33 ms e um de 216,67 ms.
- A comparação dos pixels decodificados por ffmpeg -fps_mode passthrough -f framemd5 encontrou 111 pares consecutivos idênticos entre os 599 pares. A causa dessas repetições e a quantidade de frames de origem eventualmente perdidos permanecem indeterminadas. A captura comprova o funcionamento de X11/NVENC e apresenta cadência irregular.
