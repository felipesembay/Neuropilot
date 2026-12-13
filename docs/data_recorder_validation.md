# Etapa 03 — Validação do Data Recorder

## Incremento I1 — Diagnóstico temporal do vídeo

Data: 12/12/2026 · Status: **aprovado com ressalvas pelo responsável**.

---

### 1. Objetivo e protocolo experimental

Reproduzir e isolar experimentalmente as anomalias temporais registradas na Etapa 01 (`voo-20261211-233714.mp4`: 13 intervalos de PTS zerados, avisos de DTS, lacuna máxima de 216,67 ms e 18,53% de pares consecutivos decodificados idênticos), validar a preservação de timestamps de aquisição, testar a conversão `CLOCK_REALTIME → CLOCK_MONOTONIC` e provar a correspondência individual frame-a-frame sem executar o FPV Drone Simulator.

Todos os experimentos controlados foram executados pelo script [scripts/diagnose_video_timing.py](../scripts/diagnose_video_timing.py) em janela Tkinter 1920×1080 posicionada no monitor secundário `HDMI-0` (`+0+0`, display `:1`), sem instalar novas dependências no `.venv`.

Modos de cena utilizados:
- `static`: quadro fixo 1920×1080 com barcode visual fixo (`seq=1`).
- `dynamic`: animação 60 Hz controlada por `CLOCK_MONOTONIC` com 6 obstáculos móveis + barcode binário de 48 bits (`seq` 16 bits + tempo relativo 24 bits em 0,1 ms + `CRC-8`) em `(40, 40)` (`1152×48` px, 24×48 px por bit) e registro em `render_log.jsonl`.
- `dynamic_irregular`: mesmo barcode, porém com pausas deliberadas no padrão `[1, 1, 3, 1, 2, 1, 4, 2]` quadros para quebrar simetria de rampa e separar duplicação de cena de duplicação de pipeline.
- `dynamic_complex`: 18 obstáculos móveis sobre grade 64×64 px a 60 Hz para estressar o encoder H.264.

Artefatos brutos preservados localmente (ignorados pelo Git) em `data/sessions/_diagnostics/i1/summary.json`.

---

### 2. Configurações FFmpeg avaliadas (isolamento de variáveis)

| Exp. | Cena | Alteração isolada em relação ao passo anterior | Encerramento / Container |
|---|---|---|---|
| `E0` | Voo Etapa 01 | Referência existente (`voo-20261211-233714.mp4`): `x11grab -window_id`, `h264_nvenc` padrão (`2000 kb/s`, B-frames habilitados), `-fps_mode passthrough`. | `-t 10` / MP4 |
| `E1` | `static` | Reprodução exata da linha de `E0` fora do jogo. | `-t 10` / MP4 |
| `E2` | `static` | Sobre `E1`: desabilita B-frames e ativa baixa latência (`-preset p4 -tune ll -bf 0 -rc vbr -cq 21 -b:v 0`). | `-t 10` / MP4 |
| `E2b` | `static` | Sobre `E2`: adiciona apenas `-thread_queue_size 64` na entrada `x11grab`. | `-t 10` / MP4 |
| `E2c` | `static` | Sobre `E2b`: adiciona apenas `-enc_time_base -1 -video_track_timescale 1000000`. | `-t 10` / MP4 |
| `E3` | `static` | Troca `-window_id` por região `:1+0,0`, adiciona `-copyts -vf showinfo,setpts=PTS-STARTPTS` e `-video_track_timescale 1000000` (ainda sem `-enc_time_base -1`). | `-t 10` / MP4 |
| `E4` | `dynamic` | Igual a `E3`, alterando apenas a cena para `dynamic` (60 Hz). | `-t 10` / MP4 |
| `E4b` | `dynamic_irregular` | Configuração candidata completa: região `:1+0,0`, `-thread_queue_size 64`, `-copyts`, `-vf showinfo,setpts=PTS-STARTPTS`, `-preset p4 -tune ll -bf 0 -g 60 -rc vbr -cq 21 -b:v 0`, `-fps_mode passthrough`, `-enc_time_base -1`, `-video_track_timescale 1000000`, `-movflags +frag_keyframe+empty_moov+default_base_moof`. | Gracioso (`q`) / fMP4 |
| `E5a` | `dynamic` | Igual a `E4b` em cena dinâmica 60 Hz contínua. | Gracioso (`q`) / fMP4 |
| `E5b` | `dynamic` | Alternativa de container: gravação em `.mkv` encerrada por `SIGINT` + remux lossless (`-c copy -movflags +faststart`) para `.mp4`. | `SIGINT` / MKV→MP4 |
| `E5c` | `dynamic` | Igual a `E5a`, interrompido abruptamente por `SIGKILL` aos 5 s (teste de resiliência do fMP4). | `SIGKILL` / fMP4 |
| `E6` | `dynamic_complex` | Igual a `E5a`, alterando apenas `-preset p2` em cena dinâmica de maior entropia espacial. | Gracioso (`q`) / fMP4 |

---

### 3. Tabela comparativa das métricas

| Exp. | Frames (`ffprobe` / `showinfo`) | FPS efetivo | `has_b_frames` | Timebase MP4 | Avisos DTS | Intervalos PTS=0 | ΔPTS min / p50 / p99 / max (ms) | Dup. decod. (`framemd5`) / bruto (`showinfo`) | CRC barcode OK | Erro `|PTS_mp4 - PTS_si|` max (ms) | CPU FFmpeg méd/máx (%) | NVENC méd (%) | Taxa disco (MB/min) |
|---|---:|---:|---:|---|---:|---:|---|---|---:|---:|---|---:|---:|
| `E0` | 600 / — | 60,000 | 2 | `1/15360` | 14 | 13 | 0,00 / 16,67 / 16,67 / **216,67** | 18,53% / — | — | — | — | — | 18,83 |
| `E1` | 600 / — | 60,000 | 2 | `1/15360` | 18 | 18 | 0,00 / 16,67 / 16,67 / **266,67** | 70,45% / — | 600/600 | — | 94,3 / 135,0 | 11,0 | 0,50 |
| `E2` | 600 / — | 60,000 | 0 | `1/15360` | **17** | **0** | 0,07 / 16,67 / 33,33 / **200,00** | 99,50% / — | 600/600 | — | 92,6 / 130,6 | 9,9 | 0,33 |
| `E2b` | 600 / — | 60,000 | 0 | `1/15360` | **0** | **0** | 16,67 / 16,67 / 16,67 / **16,67** | 99,50% / — | 600/600 | — | 105,4 / 141,1 | 9,3 | 0,33 |
| `E2c` | 600 / — | 59,999 | 0 | `1/1000000` | **0** | **0** | 16,33 / 16,67 / 16,71 / **17,01** | 99,50% / — | 600/600 | — | 108,0 / 142,0 | 10,5 | 0,35 |
| `E3` | 600 / 601 | 60,000 | 0 | `1/1000000` | 0 | 0 | 16,67 / 16,67 / 16,67 / 16,67* | 99,50% / 100,0% | 600/600 | — | 109,9 / 143,4 | 11,7 | 0,35 |
| `E4` | 600 / 601 | 60,000 | 0 | `1/1000000` | 0 | 0 | 16,67 / 16,67 / 16,67 / 16,67* | 0,00% / 0,00% | 600/600 | 1,225* | 132,4 / 208,8 | 9,3 | 7,75 |
| `E4b` | 603 / 603 | 59,999 | 0 | `1/1000000` | **0** | **0** | 14,95 / 16,67 / 17,51 / 17,92 | 1,16% / 46,68% | 603/603 | **0,000** | 170,4 / 219,4 | 8,8 | 5,89 |
| `E5a` | 598 / 598 | 59,999 | 0 | `1/1000000` | **0** | **0** | 15,56 / 16,67 / 17,09 / 17,79 | 0,00% / 0,00% | 598/598 | **0,000** | 147,2 / 221,0 | 8,9 | 7,51 |
| `E5b` | 598 / 598 | 60,000 | 0 | `1/16000` | 0 | 0 | 1,00 / 17,00 / 17,04 / **35,00** | 0,00% / 0,67% | 595/598 | **0,500** | 123,0 / 208,3 | 9,2 | 9,42 |
| `E5c` | 238 / 293 | 59,999 | 0 | `1/1000000` | 0 | 0 | 15,42 / 16,67 / 17,33 / 17,90 | 0,00% / 0,00% | 238/238 | — | 163,9 / 212,9 | 8,7 | 7,50 |
| `E6` | 599 / 599 | 59,999 | 0 | `1/1000000` | **0** | **0** | 15,50 / 16,67 / 16,96 / 17,85 | 0,00% / 0,00% | 599/599 | **0,000** | 134,8 / 213,2 | 5,7 | 41,91 |

*\*Em `E3` e `E4`, a ausência de `-enc_time_base -1` fez o encoder quantizar silenciosamente os PTS para `1/60 s` (erro de até 1,225 ms em relação aos timestamps reais de `x11grab` registrados pelo `showinfo`). Em `E3`/`E4`, o uso de `-t 10.0` também causou descasamento de 1 frame entre `showinfo` (601) e `ffprobe` (600).*

Observações adicionais de recursos:
- RAM do processo FFmpeg: 207–307 MB (`VmRSS` máximo).
- GPU total (`nvidia-smi` sem jogo aberto): 4,8–10,7% média; VRAM total ocupada: 911–1365 MiB.
- Remux de `E5b` (`.mkv → .mp4`): 68,0 ms, porém o container MKV arredondou timestamps para 1 ms (`max_err = 0,500 ms`), além de ter ocorrido um salto de 35 ms e 3 frames rasgados (`crc_failed = 3`, tearing do Tkinter sem VSync).

---

### 4. Causas comprovadas das anomalias

1. **Reprodutibilidade fora do simulador (`E1`):** a exata configuração da Etapa 01 em cena estática reproduziu 18 avisos de DTS, 18 intervalos zerados e lacuna máxima de 266,67 ms, descartando o FPV Drone Simulator / Proton como causa primária dessas anomalias.
2. **Combinação `-bf 0 -tune ll` no `h264_nvenc` eliminou `Invalid DTS` e intervalos de PTS zerados (`E1 → E2`):** desabilitar B-frames conjuntamente com `-tune ll` reduziu `has_b_frames` de 2 para 0 e eliminou os intervalos zerados (`18 → 0`), mas **não** eliminou os avisos `Non-monotonic DTS` (`17`) nem a lacuna inicial de `200,0 ms`. *(Ressalva: como `-bf 0` e `-tune ll` foram alterados conjuntamente em `E2`, não se atribui a eliminação dos intervalos zerados exclusivamente aos B-frames.)*
3. **Fila de entrada padrão insuficiente do `x11grab` durante a inicialização do NVENC causava a lacuna de ~200 ms e `Non-monotonic DTS` (`E2 → E2b`):** adicionar isoladamente `-thread_queue_size 64` eliminou todos os 17 avisos `Non-monotonic DTS` (`17 → 0`) e derrubou a lacuna máxima de `200,0 ms` para `16,67 ms`. O atraso de inicialização do NVENC (~195–218 ms, visível no pico de `stderr_arrival_lag_ms`) passou a ser absorvido pela fila de entrada sem bloquear a captura.
4. **Quantização silenciosa de PTS pelo padrão `-enc_time_base 0` (`E2b → E2c` e `E4 → E5a`):** mesmo com `-fps_mode passthrough` e `-video_track_timescale 1000000`, sem `-enc_time_base -1` o FFmpeg convertia os timestamps do `x11grab` (`1/1000000`) para a grade `1/60 s` antes do muxer (erro de até 1,225 ms em `E4`). Com `-enc_time_base -1`, os deltas reais de `x11grab` (`14,95–17,92 ms`) foram preservados intactos até o MP4 com erro **`0,000 ms`**.
5. **Efeito de `-t` no descasamento `showinfo` vs MP4 (`E3`/`E4` vs `E4b`/`E5a`/`E6`):** `-t 10.0` cortou o 601º frame após o filtro `showinfo`, produzindo `601` linhas no log para `600` frames no MP4. Com encerramento gracioso via `q` no stdin, a contagem foi exatamente `1:1` (`603/603`, `598/598`, `599/599`).
6. **Subestimação de duplicação por `framemd5` pós-H.264 (`E4b`):** na cena `dynamic_irregular` com exatamente 281 repetições reais de quadro, o checksum bruto do `showinfo` (pré-codificação) detectou **281/602 pares idênticos (46,68%)**, enquanto o `framemd5` pós-H.264 detectou apenas **7/602 (1,16%)** devido a variações de reconstrução com perdas entre P-frames. Em contrapartida, em cenas dinâmicas a 60 Hz (`E4`, `E5a`, `E6`), ambos registraram **0,00%** de duplicação.

---

### 5. Hipóteses ainda não comprovadas

- **Origem exata dos 18,53% de pares idênticos em `E0` (voo da Etapa 01):** embora `E4`/`E5a`/`E6` comprovem que o pipeline corrigido introduz 0% de duplicação em cena dinâmica a 60 Hz, ainda não foi medido durante execução real do FPV Drone Simulator (Proton/DXVK). Os 18,53% podem decorrer de taxa de renderização/VSync do jogo, aliasing entre a taxa do jogo e 60 Hz do `x11grab`, ou artefato da fila bloqueada em `E0`.
- **Desempenho e estabilidade sob carga simultânea do simulador:** CPU (~135–170% de 1 núcleo no FFmpeg, majoritariamente `swscale` `bgr0→yuv420p` e `showinfo` Adler32) e uso de NVENC/VRAM ainda precisam ser verificados com o FPV Drone Simulator renderizando em tempo real (Testes C e D em I5).
- **Latência interna de renderização/apresentação do simulador FPV:** a latência medida em `E4b`/`E5a`/`E6` refere-se à janela Tkinter sobre X11, não ao pipeline gráfico DXVK/Proton do simulador.

---

### 6. Confiabilidade dos timestamps e correspondência frame-a-frame

Separação explícita das cinco componentes medidas:

| Componente | Medição experimental (`E4b`, `E5a`, `E6`) | Interpretação e escopo |
|---|---|---|
| **1. Incerteza da conversão `CLOCK_REALTIME ↔ CLOCK_MONOTONIC`** | Incerteza máxima de bracket: `0,94 – 1,91 μs`. Variação do offset em 10 s (`offset_span`): `0,25 – 0,59 μs`. | Mede exclusivamente o erro matemático de mapear `av_gettime()` (`CLOCK_REALTIME`, confirmado em `showinfo` como epoch em μs) para `CLOCK_MONOTONIC` sem salto NTP. Não mede latência visual. |
| **2. Preservação `showinfo` → `session.mp4`** | Contagem exata (`603/603`, `598/598`, `599/599`); erro absoluto `|(PTS_mp4 - PTS_mp4[0]) - (PTS_si - PTS_si[0])|` = **`0,000 ms`** (min/p50/max). | Prova que os timestamps em μs gerados pelo `x11grab` sobrevivem sem quantização até o arquivo MP4 quando se usa `-enc_time_base -1 -video_track_timescale 1000000`. |
| **3. Correspondência individual frame-a-frame (`frame_id i ↔ showinfo[i]`)** | Verificação estrita (tolerância `0,000 ms`) do barcode de 48 bits contra a janela real `[mono_before(seq_i), mono_after(seq_i+1)]`: **`shift = 0`: 0 violações** (`0/603` em `E4b`, `0/598` em `E5a`, `0/599` em `E6`); **`shift = -1`: 100% violações** (`321/321`, `597/597`, `598/598`); **`shift = +1`: 100% violações** (`321/321`, `597/597`, `598/598`). | Prova correspondência individual 1:1 sem deslocamento de ±1 frame entre cada frame gravado no MP4 e seu respectivo registro `showinfo`. |
| **4. Latência de exibição + aquisição (`capture_mono_ns - render_mono_after_ns`)** | `E5a`: p50 `4,69 ms` (min `2,70`, max `5,29 ms`); `E6`: p50 `3,37 ms` (min `1,12`, max `4,28 ms`); `E4b` (excluindo quadro 0 que estava em pausa antes da captura): p50 `3,24 ms`, p99 `4,05 ms`. | Inclui atraso de composição X11 + fase de amostragem do `x11grab` dentro de um período de `16,67 ms`. Em fonte assíncrona a 60 Hz, a incerteza de fase de amostragem inerente é `[0, 16,67] ms`. |
| **5. Latência de processamento/codificação até `stderr` (`stderr_arrival - capture_mono_ns`)** | `E4b`: p50 `63,59 ms`, p99 `209,01 ms`, max `218,70 ms`; `E5a`: p50 `7,48 ms`, p95 `98,84 ms`, max `205,26 ms`; `E6`: p50 `7,21 ms`, p95 `84,80 ms`, max `195,99 ms`. | Confirma que a chegada de linhas no `stderr` sofre buffering e atraso de inicialização (>200 ms) e **jamais** deve ser usada como timestamp de aquisição. |

**Harmonização dos limites de controle de relógio (para I3–I5):**
- **Incerteza de leitura de bracket (`max_bracket_uncertainty`):** limiar de alerta `<= 0,5 ms` (medido `< 0,002 ms`).
- **Variação de offset `REALTIME ↔ MONOTONIC` durante a sessão (`offset_span`, detecção de salto NTP/ajuste de relógio):** limiar de aprovação `<= 1,0 ms` (medido `< 0,001 ms`; acima de `2,0 ms`, invalidar sincronização da sessão).
- **Erro de sincronização efetivamente demonstrado vídeo ↔ controle:** composto pela incerteza de fase de amostragem do `x11grab` (`<= 16,67 ms` a 60 Hz) + latência de leitura do `evdev` (a medir em I2) + latência interna desconhecida do simulador. Não será reivindicada precisão audiovisual de `< 1 ms`.

---

### 7. Resiliência a interrupção (`E5a` vs `E5b` vs `E5c`)

- **fMP4 com encerramento gracioso (`q` no stdin — `E4b`, `E5a`, `E6`):** `returncode = 0`, 0 frames perdidos, 0 avisos, `showinfo_count == nb_read_frames`, timebase exata `1/1000000`.
- **fMP4 com corte abrupto (`SIGKILL` — `E5c`):** arquivo permaneceu decodificável para os 4 fragmentos completos (`238` frames, `4,00 s`, `crc_ok = 238/238`, `shift = 0` com `0` violações), perdendo apenas o último fragmento em trânsito (`55` frames, `< 1 s` com `-g 60`) e emitindo aviso explícito `partial file` no `ffprobe` (evitando perda silenciosa).
- **MKV + `SIGINT` + remux (`E5b`):** degradou precisão temporal para 1 ms (`erro max 0,500 ms`), exigiu etapa extra de remux e apresentou salto de 35 ms. **Descartado em favor do fMP4.**

---

### 8. Configuração recomendada para I3/I4

```bash
ffmpeg -y -hide_banner \
  -thread_queue_size 64 \
  -f x11grab -draw_mouse 0 -framerate 60 \
  -video_size 1920x1080 -i ":1+${X},${Y}" \
  -an \
  -copyts \
  -vf "showinfo,setpts=PTS-STARTPTS" \
  -c:v h264_nvenc -preset p2 -tune ll -bf 0 -g 60 \
  -rc vbr -cq 21 -b:v 0 \
  -pix_fmt yuv420p -fps_mode passthrough \
  -enc_time_base -1 -video_track_timescale 1000000 \
  -movflags +frag_keyframe+empty_moov+default_base_moof \
  session.mp4
```

Justificativa resumida:
- `-thread_queue_size 64`: absorve a inicialização de ~200 ms do NVENC sem bloquear `x11grab` nem gerar `Non-monotonic DTS`.
- `-bf 0 -tune ll -g 60`: elimina reordenação de B-frames (`has_b_frames=0`), zera intervalos PTS=0 e cria keyframes a cada 1 s para fragmentação segura.
- `-preset p2 -rc vbr -cq 21 -b:v 0`: menor uso de NVENC (5,7% vs 8,9% em `p4`), qualidade visual constante adaptada à complexidade da cena (evita os 2 Mbps / `q=37` da Etapa 01) e taxa de disco controlada (~42 MB/min em cena complexa).
- `-copyts -vf showinfo,setpts=PTS-STARTPTS -enc_time_base -1 -video_track_timescale 1000000`: preserva integralmente o timestamp original em microssegundos do `x11grab` tanto no log (`capture_ns` via conversão validada `CLOCK_REALTIME → CLOCK_MONOTONIC`) quanto no `session.mp4` (`pts_ns`, erro 0,000 ms), fornecendo também o checksum bruto pré-H.264 para detecção confiável de frames duplicados na origem.
- `-movflags +frag_keyframe+empty_moov+default_base_moof` + encerramento gracioso via `q`: mantém o vídeo íntegro tanto em parada normal quanto em interrupção abrupta (Teste E).

---

### 9. Limitações técnicas remanescentes

1. `x11grab` utiliza `CLOCK_REALTIME` (`av_gettime()`); a conversão para `CLOCK_MONOTONIC` depende da ausência de saltos NTP durante a sessão (que serão monitorados continuamente a 1 Hz e sinalizados/invalidados se excederem o limite).
2. A captura ainda não foi validada sob carga simultânea do FPV Drone Simulator (Proton/DXVK), onde taxa de renderização do jogo, VSync, uso de CPU (~1,35 núcleo no FFmpeg) e bitrate real em cenário 3D precisarão ser verificados em I5.
3. Em caso de `SIGKILL` (morte não tratável do processo), até 1 fragmento (`<= 1 s` com `-g 60`) em memória pode não ser gravado no fMP4, gerando `showinfo_count > nb_read_frames` e aviso `partial file` no `ffprobe` (condição detectável e nunca silenciosa).
4. A conversão `bgr0 → yuv420p` em CPU (`swscale`) + `showinfo` checksum consome ~1,35 núcleo; caso cause competição com o simulador em I5, pode-se investigar redução de overhead (ex.: avaliar conversão de cor em hardware ou ajuste de `preset`/`cq`) mediante medição.

---

### 10. Arquivos criados ou modificados em I1

- Criado: [scripts/diagnose_video_timing.py](../scripts/diagnose_video_timing.py) — harness controlado dos experimentos I1.
- Criado: [docs/data_recorder_validation.md](data_recorder_validation.md) — este relatório.
- Artefatos temporários de diagnóstico (gitignored): `data/sessions/_diagnostics/i1/*`.
- Nenhuma dependência instalada; nenhum documento oficial ou módulo existente alterado; nenhum commit realizado.

### 11. Ressalvas registradas na aprovação de I1

- A validação sob carga real do FPV Drone Simulator permanece pendente para I5.
- A precisão da conversão entre relógios (`CLOCK_REALTIME ↔ CLOCK_MONOTONIC`) não representa necessariamente a precisão da sincronização final entre imagens e comandos.
- A detecção de frames repetidos priorizará checksums anteriores à compressão H.264 (`showinfo`).
- O consumo de memória, backpressure e latência associados a `-thread_queue_size 64` deverão ser monitorados durante a integração (I4/I5).
- Como `-bf 0` e `-tune ll` foram alterados conjuntamente em `E2`, a resolução dos intervalos zerados não é atribuída exclusivamente aos B-frames.
- A recuperação parcial do `fMP4` após `SIGKILL` não garante integridade completa da sessão.

---

## Incremento I2 — Captura do controle físico

Data: 12/12/2026 · Status: **aprovado com ressalvas pelo responsável**.

### 1. Arquivos criados

- [src/neuropilot/__init__.py](../src/neuropilot/__init__.py) e [src/neuropilot/recorder/__init__.py](../src/neuropilot/recorder/__init__.py) — inicialização do pacote.
- [src/neuropilot/recorder/config.py](../src/neuropilot/recorder/config.py) — contratos de calibração (`AxisCalibration`, `ControllerCalibration`), identidade do dispositivo físico (`ControllerIdentity`) e configuração (`ControllerConfig`).
- [src/neuropilot/recorder/controller.py](../src/neuropilot/recorder/controller.py) — descoberta dinâmica, leitura não exclusiva `evdev`, `EVIOCSCLOCKID(CLOCK_MONOTONIC)`, agrupamento `SYN_REPORT`, tratamento/ressincronização de `SYN_DROPPED`, agendador monotônico de snapshots a 120 Hz com deadlines absolutos, monitoramento de overflow/desconexão e encerramento seguro.
- [tests/test_controller_recorder.py](../tests/test_controller_recorder.py) — 15 testes unitários com `unittest` e mocks (sem dependência de hardware).
- [scripts/validate_controller_i2.py](../scripts/validate_controller_i2.py) — script auxiliar pronto para o protocolo curto de validação física (não executado sem autorização).

### 2. Funcionalidades implementadas

- **Descoberta dinâmica e rejeição segura:** inspeciona dispositivos disponíveis via `list_devices()`, valida nome (`ThrustMaster XB1 Classic Controller`), `vendor:product` (`24c6:581a`) e presença dos 4 eixos obrigatórios (`ABS_Y`, `ABS_X`, `ABS_RY`, `ABS_RX`). Rejeita explicitamente `BUS_VIRTUAL`, `NeuroPilot FPV` (`0001:0001`), `Microsoft X-Box 360 pad` (`28de:11ff`), nomes virtuais e correspondências ambíguas (`AmbiguousControllerError`).
- **Leitura não exclusiva e relógio monotônico:** abre `InputDevice` sem `EVIOCGRAB`, aplica `EVIOCSCLOCKID` com `CLOCK_MONOTONIC` exclusivamente no descritor, drena eventos pré-existentes e emite `initial_snapshot` via `absinfo()`.
- **Normalização e calibração:** `throttle` (`ABS_Y`: `32767 → 0,0`, `-32768 → 1,0`), `yaw` (`ABS_X`: `[-1, 1]`, centro calibrado `120`), `pitch` (`ABS_RY`: `[-1, 1]`, invertido com `-32768 → +1,0` frente/nariz baixo, centro `-1`), `roll` (`ABS_RX`: `[-1, 1]`, centro `-557`). Preserva integralmente valores brutos e proíbe deadzone destrutiva (`deadzone != 0.0` levanta `ValueError`).
- **Integridade temporal e `SYN_REPORT`:** registra separadamente `kernel_timestamp_ns`, `received_ns`, `snapshot_timestamp_ns` e `*_updated_ns` por eixo; preserva eventos de botões (`EV_KEY`) e demais eixos (`EV_ABS`); agrupa atualizações simultâneas até `SYN_REPORT` antes de atualizar o estado atômico compartilhado; preserva ordem por `action_id` crescente mesmo sob timestamps idênticos.
- **Snapshots periódicos a 120 Hz:** agendador por deadlines absolutos inteiros (`base_ns + (slot * 1_000_000_000) // 120`) sem drift acumulado; deadlines perdidos são contabilizados em `missed_deadlines_count` sem emissão de snapshots retroativos.
- **`SYN_DROPPED`, desconexão e overflow:** `SYN_DROPPED` descarta lote parcial, invalida `state_valid=False`, emite marcador explícito e ignora todos os eventos intermediários (mesmo entre múltiplas chamadas `read()`) até receber o próximo `SYN_REPORT`, quando então ressincroniza via `absinfo()` (`resync_snapshot`); desconexões (`OSError`/`ENODEV`) invalidam o estado e encerram com segurança; fila limitada contabiliza overflows sem bloquear nem descartar silenciosamente.

### 3. Testes automatizados (`unittest`)

Comando executado em sandbox (sem hardware físico):

```bash
.venv/bin/python -B -m unittest discover -s tests -p "test_*.py" -v
```

Resultado: **15/15 testes aprovados** em `0,126 s`, cobrindo descoberta válida, rejeição de virtuais/incompatíveis/ambíguos, normalização nos limites e centros não-zero, rejeição de deadzone destrutiva, configuração de `EVIOCSCLOCKID` + drenagem + snapshot inicial, atomicidade de `SYN_REPORT` com múltiplos eixos e ordenação no mesmo timestamp, persistência sem eventos, deadlines perdidos sem retroatividade, `SYN_DROPPED` aguardando o próximo `SYN_REPORT` entre múltiplos `read()` + ressincronização via `absinfo()`, regressão de timestamp do kernel, overflow de fila, desconexão (`ENODEV`) e encerramento seguro via context manager.

### 4. Limitações identificadas

- Testes unitários não substituem validação com o ThrustMaster físico conectado no host (latência real do driver USB/kernel, jitter real do agendador a 120 Hz no SO e coerência dos movimentos humanos permanecem pendentes de validação física).
- Centros padrão (`120`, `-1`, `-557`) são os medidos na Etapa 01; pequenas variações de repouso entre sessões exigirão leitura/registro do estado inicial ou perfil de calibração por sessão no I4.
- `stats()` mantém listas em memória para intervalos/jitter/latência; adequado para sessões curtas/médias (~6 MB para 30 min a 120 Hz), mas pode ser migrado para histogramas/streaming se sessões muito longas forem necessárias no futuro.
- Em Python/Linux sem privilégios de tempo real (`SCHED_FIFO`), o jitter do `Event.wait()` para snapshots a 120 Hz depende do escalonador do SO (será medido na validação física).

### 5. Validação física autorizada (ThrustMaster `/dev/input/event9`, `24c6:581a`)

Pré-checagens confirmadas antes dos ensaios:
- ThrustMaster físico conectado e identificado dinamicamente em `/dev/input/event9` (`24c6:581a`, `exclusive_grab=false`, `clock_id=CLOCK_MONOTONIC`).
- Nenhum controle virtual `NeuroPilot FPV` (`0001:0001`) ativo. O controle virtual do Steam (`Microsoft X-Box 360 pad 0`, `28de:11ff`, `/dev/input/event19`) estava presente e foi rejeitado automaticamente pelo descobridor.
- FPV Drone Simulator fechado; nenhuma nova dependência instalada; calibração padrão mantida inalterada.

Relatórios JSON preservados em `data/sessions/_diagnostics/`:
- `i2_2a_rest_clean.json` — **Teste 2A (repouso limpo, 10 s)**.
- `i2_2b_motion.json` — **Teste 2B (movimentação humana, 15 s)**.
- `i2_2c_right_stick.json` — **Teste 2C (ensaio complementar de 10 s para stick direito)**.
- `i2_2a_rest.json` — primeira tentativa do 2A (10 s, com movimentação dos dois sticks; preservada sem sobrescrita).

#### Tabela comparativa — 2A, 2B, 2C e tentativa inicial `i2_2a_rest`

| Métrica | 2A Repouso (`i2_2a_rest_clean`) | 2B Movimentação (`i2_2b_motion`) | 2C Stick direito (`i2_2c_right_stick`) | Tentativa inicial (`i2_2a_rest`) | Critério provisório | Status |
|---|---:|---:|---:|---:|---:|---|
| Duração efetiva (s) | 10,0144 | 15,0052 | 10,0137 | 10,0099 | ~10 s / ~15 s | OK |
| Eventos nativos (`SYN_REPORT`) | 936 (692) | 1712 (1152) | 701 (582) | 1948 (927) | — | OK |
| Snapshots totais (inicial + periódicos) | 1202 (1 + 1201) | 1801 (1 + 1800) | 1202 (1 + 1201) | 1202 (1 + 1201) | — | OK |
| Frequência efetiva dos snapshots (Hz) | **119,927** | **119,958** | **119,936** | **119,981** | >= 118 Hz | **PASS** |
| Intervalo snapshots `min / p50 / p95 / p99 / max` (ms) | `7,35 / 8,33 / 8,38 / 8,78 / 9,35` | `7,12 / 8,33 / 8,37 / 8,96 / 9,54` | `7,33 / 8,33 / 8,36 / 8,55 / 9,35` | `6,90 / 8,33 / 8,37 / 8,64 / 9,77` | — | OK |
| Jitter absoluto vs deadlines `p50 / p95 / p99 / max` (ms) | `0,068 / 0,108 / 0,512 / 1,070` | `0,069 / 0,099 / 0,703 / 1,277` | `0,069 / 0,092 / 0,287 / 1,079` | `0,068 / 0,094 / 0,379 / 1,503` | P95 <= 2 ms, P99 <= 5 ms | **PASS** |
| Deadlines perdidos (%) | **0 (0,0%)** | **0 (0,0%)** | **0 (0,0%)** | **0 (0,0%)** | <= 1,0% | **PASS** |
| Latência recebimento kernel→usuário* `p50 / p95 / p99 / max` (ms) | `0,028 / 0,056 / 0,374 / 1,061` | `0,027 / 0,059 / 0,507 / 1,525` | `0,028 / 0,053 / 0,289 / 0,907` | `0,026 / 0,055 / 0,348 / 1,173` | P95 <= 5 ms, P99 <= 10 ms | **PASS** |
| Regressões / Overflow / `SYN_DROPPED` / Fora dos limites | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | **PASS** |

*\*Latência de entrega do evento do kernel (`CLOCK_MONOTONIC`) ao espaço de usuário Python; não representa latência física USB total.*

#### Valores brutos e normalizados por eixo (repouso / mínimo / máximo)

| Eixo (`ecode`) | 2A Repouso (`rest_init` / `min..max` bruto → norm) | 2B Movimentação (`rest_init` / `min..max` bruto → norm) | 2C Stick direito (`rest_init` / `min..max` bruto → norm) | Tentativa inicial (`min..max` bruto → norm) |
|---|---|---|---|---|
| `throttle` (`ABS_Y`) | `5` (`0,4999`) / `5..556` → `0,4915..0,4999` | `1029` (`0,4843`) / `-32768..32767` → **`0,0000..1,0000`** | `3` (`0,4999`) / `-1..147` → `0,4977..0,5000` | `-32768..9237` → `0,3590..1,0000` |
| `yaw` (`ABS_X`) | `439` (`+0,0098`) / `6..448` → `-0,0035..+0,0100` | `0` (`-0,0036`) / `-4978..2026` → `-0,1550..+0,0584` | `7` (`-0,0034`) / `-473..7` → `-0,0180..-0,0034` | `-32768..32494` → **`-1,0000..+0,9916`** |
| `pitch` (`ABS_RY`) | `-1` (`0,0000`) / `-1..-1` → `0,0000..0,0000` | `-1` (`0,0000`) / `-1..-1` → `0,0000..0,0000` | `-1` (`0,0000`) / `-1..-1` → `0,0000..0,0000` | `-32768..1428` → `-0,0436..+1,0000` |
| `roll` (`ABS_RX`) | `-496` (`+0,0018`) / `-526..-492` → `+0,0009..+0,0020` | `-505` (`+0,0016`) / `-536..-463` → `+0,0006..+0,0028` | `-609` (`-0,0016`) / `-641..-578` → `-0,0026..-0,0007` | `-32768..32767` → **`-1,0000..+1,0000`** |

#### Esclarecimentos documentais e observações do Teste 2C

1. **`throttle ≈ 0,5` em repouso (2A):** o ThrustMaster XB1 Classic possui mola autocentrante no stick esquerdo (`ABS_Y`); solto sem intervenção humana, retorna ao centro mecânico (`~0..500`, `~0,49–0,50` em `[0, 1]`), e não ao mínimo (`32767 → 0,0`, que exige puxar o stick para baixo).
2. **Intervalo de persistência do `throttle` em 2B:** os rótulos `[2.9s]` e `[1.9s]` exibidos no terminal indicam **tempo restante** (`t_end - now`), correspondendo ao intervalo cronológico crescente de **~12,1 s a ~13,1 s** do ensaio de 15 s (timestamps monotônicos estritamente crescentes).
3. **Faixa total de `ABS_Y` (`5..556`) vs micro-ruído em 2A:** no 1º segundo de `i2_2a_rest_clean`, `ABS_Y` partiu de `5` e assentou para `~512` (acomodação mecânica inicial da mola); nos 9 s estacionários seguintes (`t=1..10 s`), oscilou entre `499` e `556` (~±28 em torno de `515`). A faixa total observada foi `5..556` (amplitude `551`).
4. **Resultado do Teste 2C (`i2_2c_right_stick.json`):** todos os critérios temporais e de integridade foram atingidos (`119,936 Hz`, `0` deadlines perdidos, jitter P95 `0,092 ms` / P99 `0,287 ms`, latência kernel→usuário P95 `0,053 ms` / P99 `0,289 ms`, `0` erros). **Contudo, `pitch` (`-1..-1`) e `roll` (`-641..-578`) permaneceram em repouso durante toda a janela de 10 s**, não exercitando os extremos do stick direito. Causa operacional provável: a execução via ferramenta em segundo plano não exibe a contagem regressiva de 5 s em tempo real no terminal do operador antes do retorno inicial de 10 s, dessincronizando a janela de gravação da ação humana (o hardware de `ABS_RY`/`ABS_RX` já foi comprovado ativo em `i2_2a_rest` e nas Etapas 01–02).
5. **Confirmação de `SYN_DROPPED`:** inspecionado em `controller.py` (`process_input_event`), ao receber `SYN_DROPPED` o módulo invalida `state_valid=False`, limpa o lote pendente e ignora todos os eventos subsequentes **até o próximo `SYN_REPORT`, inclusive** (sem comitar eventos parciais), ressincronizando via `absinfo()` (`EVIOCGABS`) somente nesse delimitador.

#### Separação entre evidência por testes unitários e evidência com hardware físico

- **Comprovado experimentalmente com hardware físico (`/dev/input/event9`, `24c6:581a`):** identificação dinâmica, rejeição automática do controle virtual do Steam (`28de:11ff`), leitura não exclusiva (`exclusive_grab=false`), `EVIOCSCLOCKID(CLOCK_MONOTONIC)`, snapshot inicial, snapshots a ~120 Hz (`119,93–119,98 Hz`, `0` deadlines perdidos, jitter absoluto P95 `<= 0,11 ms`, P99 `<= 0,70 ms`), latência de recebimento kernel→usuário (`P95 <= 0,06 ms`, `P99 <= 0,51 ms`), zero regressões/overflows/`SYN_DROPPED`/valores fora de faixa, persistência de `pitch` e `throttle` sem novos eventos, e extremos físicos de `throttle` (`0..1`), `yaw` (`-1..+0,99`), `roll` (`-1..+1`) e `pitch` frente (`+1`) somando 2B e `i2_2a_rest`.
- **Comprovado exclusivamente por testes unitários (mocks/sintéticos):** `SYN_DROPPED` ignorando eventos até o próximo `SYN_REPORT` inclusive e ressincronizando via `absinfo()`, desconexão física (`ENODEV`), overflow de fila limitada, deadlines perdidos sem retroatividade, regressão de timestamp do kernel, atomicidade de `SYN_REPORT` sob concorrência, rejeição de `BUS_VIRTUAL`/`NeuroPilot FPV`/ambiguidade e extremo `pitch` trás (`+32767 → -1,0`) no módulo I2 (validado fisicamente na Etapa 01).

### 6. Ressalvas registradas na aprovação de I2

- O teste 2C não apresentou movimentação significativa do stick direito, provavelmente por uma limitação operacional da contagem regressiva.
- A validação física do extremo `pitch` para trás permanece pendente.
- A validação simultânea dos quatro eixos durante a pilotagem no FPV Drone Simulator será concluída no I5.
- As funcionalidades de recuperação de `SYN_DROPPED`, desconexão e overflow foram comprovadas por testes unitários, não por ocorrência física durante os experimentos.
- A latência medida corresponde ao intervalo kernel→usuário, não à latência física total do controle.

---

## Incremento I3 — Sincronização temporal (e revisão I3-R1)

Data: 12/12/2026 · Histórico:
- **I3 inicial:** reprovado temporariamente após auditoria independente pelo Claude Code (achados P0-1, P1-1..P1-3, P2-1..P2-5 e P3).
- **I3-R1 (atual):** correções implementadas e verificadas com 56 testes (incluindo integração `controller.py → sync.py`); pronto para nova auditoria independente e aprovação do responsável.

### 1. Arquivos criados ou modificados em I3 / I3-R1

- Criado/corrigido: [src/neuropilot/recorder/sync.py](../src/neuropilot/recorder/sync.py) — `ClockMapper` (conversão inteira/racional com validação por amostra usada, limite de extrapolação e separação deriva gradual vs salto abrupto), `build_frame_records` (sem avanço de ponteiros por frames inválidos), `iter_consolidated_control_states` (fechamento explícito `SYN_REPORT`, separação botões vs eixos de voo, detecção de lacunas de `action_id`, limites de heap/grupo) e `synchronize_stream` (segunda barreira P0-1, rejeição explícita de sessão em perda irrecuperável).
- Corrigido: [src/neuropilot/recorder/controller.py](../src/neuropilot/recorder/controller.py) — captura atômica de timestamp+estado sob `_state_lock` (P0-1), timestamp pós-consulta `absinfo()` + `acquisition_span_ns`, delimitador explícito `syn_group_end` e `syn_report_timestamp_ns` (P1-1), canal garantido para `queue_overflow` / `syn_dropped` / `resync_snapshot` / `disconnect` + `drain_records()` (P2-1, P2-2), campo aditivo `invalid_reason` em `ActionRecord` (P2-3).
- Criado/atualizado: [tests/test_sync.py](../tests/test_sync.py) (32 testes), [tests/test_controller_recorder.py](../tests/test_controller_recorder.py) (20 testes) e [tests/test_controller_sync_integration.py](../tests/test_controller_sync_integration.py) (4 testes de integração `controller → sync`).
- Inalterados: `config.py`, `virtual_controller.py`, documentos oficiais (`DATASET.md` não modificado), `.venv` e `requirements.txt`.

### 2. Correções I3-R1 após auditoria independente

| Achado | Causa confirmada | Correção implementada | Arquivos e linhas | Teste de regressão | Resultado | Limitação remanescente |
|---|---|---|---|---|---|---|
| **P0-1** Snapshot carrega estado futuro | `_snapshot_loop` lia `clock` fora de `_state_lock` antes de copiar `_raw_axes`; `absinfo()` carimbava timestamp antes das 4 `ioctl`. | Timestamp + cópia do estado + `syn_group_id` sob o mesmo `_state_lock` (`now_ns=None`); `absinfo()` usa timestamp pós-consulta e registra `acquisition_span_ns`; 2ª barreira em `sync.py` rejeita `max(axis_updated_ns) > ref_ns` nos modos `physical_event_time` e `availability_time`. | `controller.py` L405–442, L791–831, L926–1002; `sync.py` L724–762, L910–949 | `test_p0_1_snapshot_atomic_timestamp_and_state_race`, `test_p0_1_absinfo_query_uses_post_query_timestamp_and_span`, `test_p0_1_sync_second_barrier_rejects_future_axis_snapshot_both_modes` | PASS | Em `absinfo()`, incerteza intra-consulta permanece limitada por `acquisition_span_ns` (reportado, não mascarado). |
| **P1-1** Último grupo `SYN_REPORT` retido | `pending_group` só fechava quando outro `syn_group_id` chegava; retenção > 500 ms derrubava o último movimento. | Produtor marca `syn_group_end=(idx == last_idx)` e `syn_report_timestamp_ns`; `sync.py` fecha imediatamente ao receber `syn_group_end=True` (ou delimitador `syn_report`), preservando snapshots intercalados. | `controller.py` L694–755; `sync.py` L1115–1168 | `test_p1_1_syn_report_sets_explicit_group_end_delimiter`, `test_p1_1_last_syn_report_held_beyond_reorder_horizon`, `test_live_concurrency_events_buttons_and_prolonged_hold` | PASS | Registros legados sem `syn_group_end` usam fallback de 50 ms entre snapshots. |
| **P1-2** Botões invalidam o dataset | `_consolidate_syn_group` usava `max(physical_ns, axis_updated_ns)` em eventos `other_event`, elevando `latest_physical_transition_ns` e marcando todos os snapshots posteriores como obsoletos. | Separação explícita (`has_flight_axis_update` e `last_physical_event_ns = _max_axis_updated_ns(last)`). Botões (`EV_KEY`) e eixos auxiliares preservados sem alterar `latest_axis_state_ns`. | `sync.py` L701–795, L1418–1441 | `test_p1_2_buttons_do_not_invalidate_snapshots_with_stationary_sticks`, `test_live_concurrency_events_buttons_and_prolonged_hold` | PASS | Apenas os 4 eixos de voo compõem os alvos supervisionados; botões ficam preservados em `actions.parquet`. |
| **P1-3** Invalidação atrasada descartada | `st.effective_ns < last_yielded_ns` fazia `continue`, descartando `SYN_DROPPED`/desconexões/eventos além do horizonte sem rejeitar a sessão. | Adicionados `session_valid`, `unrecoverable_integrity_loss` e `reject_session()` em `SyncMetrics`. Invalidações tardias jamais são descartadas: rejeitam a sessão e entram no fluxo em `last_yielded_ns` (`retroactive_invalidation=True`); eventos regulares além do horizonte também rejeitam a sessão. | `sync.py` L609–645, L1264–1311, L1595–1598 | `test_p1_3_late_invalidation_beyond_horizon_never_dropped_rejects_session` | PASS | Em streaming de passo único, amostras já emitidas antes da chegada da invalidação tardia não são reescritas in-place; a sessão inteira é rejeitada explicitamente (`session_valid=False`). |
| **P2-1** Perda na fila invisível | Overflow só incrementava `stats()`; marcador não entrava no fluxo nem `sync.py` verificava lacunas de `action_id`. | Canal crítico garantido (`_critical_records` + `_pending_overflow_count` consolidado em O(1)) entregue via `_emit`/`drain_records()`; `sync.py` trata `queue_overflow` e detecta lacunas de `action_id` (`track_action_id` com janela de reordenação 2-thread), rejeitando a sessão. | `controller.py` L586–656, L1014–1025; `sync.py` L826–858, L1012–1073, L1173–1217 | `test_p2_1_overflow_marker_guaranteed_in_drain_records`, `test_p2_1_overflow_marker_and_action_id_gap_reject_session`, `test_overflow_from_controller_propagates_and_rejects_sync_session` | PASS | O consumidor no I4 deve usar `drain_records()` (não apenas `drain_queue()`) para garantir entrega do marcador se a fila morrer saturada no último instante. |
| **P2-2** Desconexão incremental | `controller.py` não emitia registro `disconnect`; `sync.py` dependia de `disconnect_ns` externo. | `_handle_disconnect` emite `ActionRecord(record_subtype="disconnect", state_valid=False)` via `_emit_critical()`; `sync.py` trata incrementalmente e impede qualquer restauração posterior (`permanently_disconnected=True`). | `controller.py` L833–874; `sync.py` L860–891, L1381–1391 | `test_p2_2_disconnect_emits_explicit_critical_record_even_if_queue_full`, `test_p2_2_incremental_disconnect_cannot_be_restored`, `test_syn_dropped_resync_and_incremental_disconnect_controller_to_sync` | PASS | Desconexões detectadas somente na leitura/`select` do descritor Linux. |
| **P2-3** Contrato de validade | Faltava `invalid_reason` em `ActionRecord`; amostras `control_age_exceeded` mantinham alvos normalizados preenchidos. | Adicionado `invalid_reason: str \| None` em `ActionRecord`; `make_invalid_sample` zera todos os alvos supervisionados (`throttle..roll = None`) preservando dados brutos para auditoria quando aplicável. | `controller.py` L122; `sync.py` L1448–1499 | `test_p2_3_invalid_samples_never_supply_training_targets` | PASS | Extensão aditiva de `DATASET.md` pendente de aprovação explícita do responsável. |
| **P2-4** `ClockMapper` | Checava `min(uncertainties)` em vez das amostras usadas; extrapolava indefinidamente; confundia deriva gradual com salto abrupto. | Valida `uncertainty_ns <= bracket_invalid_ns` (2 ms) nas amostras efetivamente usadas; limita extrapolação a `max_extrapolation_ns` (5 s, para amostragem a 1 Hz); separa deriva gradual (`<= 100 ppm`) de salto abrupto (`excess_jump > 2 ms`), inclusive entre amostras limpas adjacentes a um bracket ruidoso. | `sync.py` L108–310 | `test_p2_4_clock_mapper_bracket_100ms_extrap_1h_drift_10ppm_and_jump`, `test_clock_mapper_and_spurious_frame_with_controller_output` | PASS | Assunção de estabilidade entre amostras de 1 Hz depende da frequência de amostragem do gravador no I4. |
| **P2-5** Frame inválido avança ponteiros | `synchronize_stream` e `build_frame_records` atualizavam `max_frame_capture_ns` e consumiam `states_iter` antes de checar `frame.valid`. | Verificação `if not frame.valid:` movida para antes de atualizar `first_valid_capture_ns`, `max_frame_capture_ns` e `states_iter`; `build_frame_records` não avança `prev_capture_ns`/`prev_pts_ns` em frames inválidos. | `sync.py` L437–468, L1519–1536 | `test_p2_5_invalid_frame_with_spurious_future_ts_does_not_advance_pointers`, `test_clock_mapper_and_spurious_frame_with_controller_output` | PASS | — |
| **P3** Complexidade, limites e requisito I4 | Complexidade documentada como `O(M log W)`/`O(W)` tratando 500 ms como limite absoluto de registros; faltavam limites de heap/grupo. | Documentação corrigida para **`O(M log K)` tempo e `O(K)` memória** (`K` = registros simultâneos no heap); adicionados limites explícitos `max_reorder_heap_size=65536` e `max_pending_group_size=256` com flush seguro e rejeição explícita da sessão se excedidos. | `sync.py` L364–367, L1132–1144, L1315–1325 | `test_p3_explicit_heap_and_pending_group_limits` | PASS | — |

### 3. Proposta aditiva ao contrato de `actions.parquet` (P2-3, sem alterar `DATASET.md`)

Propõe-se estender aditivamente o schema de `actions.parquet` preservando integralmente todos os campos oficiais de `DATASET.md`:
- `state_valid` (`bool`): indica se o estado dos 4 eixos neste registro é confiável (`False` em `syn_dropped`, `queue_overflow`, `disconnect` e snapshots durante invalidação).
- `invalid_reason` (`string` nullable): causa explícita da invalidação (`"syn_dropped_invalidation"`, `"queue_overflow"`, `"controller_disconnected"`, etc.), `null` quando `state_valid=True`.
- `syn_group_end` (`bool` nullable) e `syn_report_timestamp_ns` (`int64` nullable): delimitador e instante kernel de fechamento do grupo `SYN_REPORT` (P1-1).
- `acquisition_span_ns` (`int64`): duração `query_end_ns - query_start_ns` da consulta `absinfo()` em snapshots de inicialização/ressincronização (P0-1).

Registros inválidos em `actions.parquet` podem preservar os valores brutos observados para auditoria, mas em `dataset.parquet` (`SynchronizedSample`) amostras com `valid=False` **nunca** fornecem alvos supervisionados (`throttle`, `yaw`, `pitch`, `roll` permanecem `null`).

### 4. Algoritmo, complexidade corrigida e testes (I3-R1)

- **Complexidade:** reordenação em janela deslizante em **`O(M log K)` tempo** e **`O(K)` memória**, onde `K` é o número de registros simultaneamente armazenados no heap (o horizonte de `500 ms` não impõe limite absoluto sobre `K` sob rajadas; por isso aplicam-se os tetos explícitos `max_reorder_heap_size=65536` e `max_pending_group_size=256`), seguida de merge causal de dois ponteiros em `O(N + M)` tempo e `O(1)` memória auxiliar.
- **Testes automatizados (`.venv/bin/python -B -m unittest discover -s tests -p "test_*.py" -v`):**
  - Antes de I3-R1: **37 testes** (15 em `test_controller_recorder.py` + 22 em `test_sync.py`).
  - Depois de I3-R1: **56/56 testes aprovados** em `5,312 s` (20 em `test_controller_recorder.py` + 32 em `test_sync.py` + 4 de integração real `controller.py → sync.py` em `test_controller_sync_integration.py`). Todos os 37 testes anteriores foram preservados intactos.

### 5. Requisito obrigatório registrado para o Incremento I4 (P3)

No **I4 (Data Recorder integrado)** será obrigatório:
- Preservar o **PTS efetivo decodificável** do arquivo `session.mp4` (extraído via `ffprobe` na timebase real do stream, `1/1000000`) **e** sua **correspondência individual 1:1** com o timestamp de aquisição de origem (`showinfo` / `x11grab`), validando contagem exata e erro relativo `|(PTS_mp4 - PTS_mp4[0]) - (PTS_si - PTS_si[0])|` antes de liberar `frames.parquet` para `sync.py`.

### 6. Limitações e riscos remanescentes

- **Sincronização física ponta a ponta NÃO está comprovada por testes sintéticos:** a correspondência temporal real entre vídeo do FPV Drone Simulator e movimentos físicos do ThrustMaster permanece pendente de validação experimental em I5.
- A precisão aritmética (exata em inteiros/racionais) não se confunde com a confiabilidade física da conversão `CLOCK_REALTIME → CLOCK_MONOTONIC`, que depende de amostragem periódica (1 Hz) sem saltos NTP acima de `2 ms` e extrapolação `<= 5 s`.
- Em caso de perda irrecuperável tardia (invalidação além do horizonte de reordenação, overflow ou lacuna de `action_id`), a estratégia adotada é **rejeição explícita da sessão inteira** (`metrics.session_valid = False`), exigindo que o validador do I4 verifique obrigatoriamente `metrics.session_valid` (e não apenas `sample.valid` individual).





---

## I4-A — Pendências e contrato (2026-12-12)

**Situação:** implementado; aguarda auditoria independente e aprovação. Plano: `docs/i4_implementation_plan.md`.

| Item | Implementação |
|---|---|
| Teto de interpolação | `ClockMapper(max_interpolation_gap_ns=5 s)`, limite inclusivo, motivo `clock_interpolation_gap_exceeded`; resumo expõe `max_sample_gap_ns` e `sample_gap_exceeded` |
| Incerteza final | Acima de 2 ms: `clock_uncertainty_exceeded`, em todos os caminhos de conversão |
| `integrity_loss_events` | Primeiras 100 evidências; total, contagem por tipo e truncamento preservados (`IntegrityLedger`) |
| `_critical_records` | Teto `max_critical_records` (256); excedente é contado e vira marcador `queue_overflow`; desconexão sempre retida |
| Indicador persistente | `stats()["integrity"]` no recorder (`SYN_DROPPED`, overflow, saturação); `SyncMetrics` não permite reverter a rejeição |
| `SYN_DROPPED` | Rejeita a sessão (`syn_dropped_detected`); controle ressincroniza normalmente |
| Contrato | DATASET.md 1.1, seção 7 |
| Interfaces | `contracts.py` |

**Testes:** 56 antes, 71 depois (15 novos em `tests/test_i4a.py`), 71 aprovados. Um ajuste em teste antigo: `test_p2_4` passa `max_interpolation_gap_ns=10 s`, pois usa amostras a cada 10 s; asserções inalteradas. Somente dados sintéticos e dispositivo simulado.

**Limitações:**
- Salto menor que a tolerância de deriva (até 0,5 ms em 5 s) não é detectável e a incerteza interpolada pode subestimá-lo.
- Instante exatamente sobre uma amostra vizinha de lacuna longa é rejeitado (conservador).
- Lacuna de amostragem invalida os frames do intervalo, mas não rejeita a sessão.
- Listas de distribuição (`delta_ns_values` e afins, com `collect_distributions=True`) continuam crescendo com a sessão.
- Desconexão invalida os frames seguintes, mas não entra no indicador de perda.
- Elegibilidade ainda não é aplicada por nenhum gravador; isso depende da integração.

### Complementação documental (2026-12-12)

DATASET.md 1.1 completado (colunas, metadados, elegibilidade) e plano com I4-B, I4-C e I4-D. Sem mudança de código. Divergências D1–D4 registradas em `docs/i4_implementation_plan.md`; a principal é D4: **hoje uma desconexão não reprova a sessão em `evaluate_session_eligibility()`**, embora o contrato exija.

---

## I4-A-R1 — Correções da auditoria independente (2026-12-12)

**Situação:** auditoria do I4-A reprovou (1 P0, 1 P1, 4 P2, 1 P3). Correções implementadas; aguardam reauditoria.

| Achado | Correção |
|---|---|
| A1 (P0) `stop()` retornava com produtor ativo | Verifica `is_alive()`, lança `ControllerShutdownError`, registra `shutdown_timeout`; `close()` não libera recursos em uso; `stop_requested`/`stop_confirmed`; elegibilidade exige `producers_stopped` |
| A2 (P1) limites acima do contrato | Máximos de 2 ms e 5 s validados em `ClockMapper` e `ClockSamplingConfig` |
| A3 (P2) canal crítico ia a 257 | Desconexão desloca o registro mais recente, contado no overflow agregado |
| A4 (P2) valores sentinela | Estado não observado é null; `SYN_DROPPED` sem estado inicial não lança mais `KeyError` |
| A5 (P2) evidência contraditória aprovava | Validação fail-closed das invariantes do ledger |
| A6 (P2) perda de precisão no JSONL | Somente int JSON dentro de int64 |
| A7 (P3) documentação | D1–D3 aprovadas no contrato; D4 mantida para o I4-C |

**Testes:** 71 antes, 84 depois (`tests/test_i4a_r1.py`: A1 2, A2 2, A3 2, A4 2, A5 3, A6 2), 84 aprovados; nenhum teste antigo alterado. Somente dublês e dados sintéticos.

**Limitações:**
- Produtor travado sem retorno mantém o recorder sem encerramento; threads não são finalizadas à força.
- `scripts/validate_controller_i2.py` usa `drain_queue()`; não alterado. O recorder integrado (I4-C) deve usar exclusivamente `drain_records()`.

### A1-B — Morte silenciosa de produtor (complementação autorizada do A1)

Ausência de threads ativas não comprova captura correta. Os dois produtores (`events`, `snapshots`) passam por `_run_producer`. Uma exceção inesperada:

- registra `producer_failure` no ledger (produtor, timestamp monotônico, tipo da exceção) e em `producer_failures` (uma entrada por produtor, independente das filas e do limite do ledger);
- invalida o estado, solicita o encerramento do outro produtor e registra o traceback no log;
- reprova a sessão com `capture_producer_failure`, sem possibilidade de reversão por `stop()`/`close()`.

`termination_status` distingue `stopped`, `shutdown_pending` e `producer_failed`; timeout também fica no ledger como `shutdown_timeout`. Nenhum marcador novo é emitido na fila.

**Testes:** 84 antes, 88 depois (`A1BProducerFailureTest`), 88 aprovados.

### Reauditoria do Codex: R1-01 e R1-02

O Codex confirmou A1–A7 e A1-B e apontou dois achados, corrigidos:

| Achado | Correção |
|---|---|
| R1-01 (P1): ppm inválidos geravam frames válidos com incerteza negativa ou NaN; deriva de 10000 ppm aceitava salto de 10 ms | `max_gradual_drift_ppm` int 0–100; `unmodeled_slew_ppm` int ≥ 0; conversão fail-closed para int64 |
| R1-02 (P2): ressincronização em andamento restaurava `state_valid` após falha terminal | Falha registrada, verificada e resync emitido sob o mesmo lock |

**Testes:** 88 antes, 93 depois (`R101ClockParameterTest` 3, `R102ResyncRaceTest` 2), 93 aprovados. Somente dublês e dados sintéticos.

**Limitação:** `bracket_*` e `offset_*` do `ClockMapper` seguem sem validação de tipo/faixa (fora do R1-01); a incerteza final continua limitada a 2 ms.

---

## I4-A — Aprovação definitiva (2026-12-12)

Verificação independente final do Codex: 93/93 testes em 8,466 s, zero falhas e erros, 88 testes anteriores preservados, R1-01 e R1-02 aprovadas, todos os achados anteriores corrigidos, sem bloqueador material para o I4-B no escopo auditado.

**O responsável pelo projeto declarou o I4-A oficialmente aprovado.** Substitui as situações "aguardando reauditoria" registradas acima. I4-B ainda não autorizado.

---

## I4-B — Vídeo e persistência (2026-12-12)

| Módulo | Conteúdo |
|---|---|
| `window.py` | Região X11 somente leitura: explícita, `window_id` ou nome único |
| `video.py` | Comando do I1, `VideoCapture`, `ClockSampler`, `VideoFrameSource` (showinfo ↔ ffprobe, 10 µs) |
| `storage.py` | Schemas Parquet explícitos, escrita por lotes atômica, leitura em streaming, `clock_samples.jsonl`, feedback, metadados, espaço livre |

**Testes:** 93 antes, 109 depois (16 em `tests/test_i4b.py`), 109 aprovados. Round-trip de registros reais com nulos; `2**53+1` e `2**63-1` exatos; 1006 linhas em lotes de 100 (11 row groups, buffer limitado); falha de escrita sem publicação.

**Vídeo:** FFmpeg real com fonte `lavfi` e `libx264` validou parsing de `showinfo`, encerramento por `q` e pareamento (erro máximo 0 ns). Não houve captura de tela, NVENC, simulador nem barcode.

**Dependência:** `pyarrow 18.1.0` já estava instalado no `.venv` (pip, 02:20 de 2026-12-12) ao iniciar o I4-B; wheel binário, `pip check` sem erros. Nada foi reinstalado.

**Limitações:**
- `showinfo` → arquivo comprova contagem e PTS, não identidade visual dos frames.
- `actions.parquet` e demais Parquet só são legíveis após `close()`.
- Escritores não monitoram espaço em disco por conta própria.
- Feedback ainda não é recebido do produtor (I4-C).

### Protocolo proposto para validação com barcode (aguarda autorização)

1. Janela Tkinter do `scripts/diagnose_video_timing.py` (modo `dynamic_irregular`), sem simulador.
2. Capturar 10 s com `VideoCapture` + `build_ffmpeg_command` (`x11grab`, `h264_nvenc`) e `ClockSampler`, região da janela via `resolve_region`; saída em `data/sessions/_diagnostics/i4b/` (ignorada pelo Git).
3. Aceite: `VideoResult.ok`; contagem 1:1; erro de PTS ≤ 10 µs; CRC do barcode em todos os frames; zero violações com deslocamento 0 e violações com ±1; `clock_reliable` em todos os frames.

### Validação real com barcode (I4-B) — 2026-12-12: INCONCLUSIVA / não aprovada

Captura de 10 s (x11grab + h264_nvenc, perfil do I1, preset `p2`, 1920×1080), janela própria `dynamic_irregular`, pelos módulos I4-B (`resolve_region`, `build_ffmpeg_command`, `VideoCapture`, `ClockSampler`, `VideoFrameSource`, `build_frame_records`, Parquet). Artefatos: `data/sessions/_diagnostics/i4b/20261212-172043/` (não versionados).

**Condição não controlada:** o FPV Drone Simulator já estava aberto (não foi aberto nem comandado pelo teste). GPU em 100 % medida logo após a captura.

| Métrica | Resultado |
|---|---|
| showinfo / pareados / decodificados / Parquet | 282 / 282 / 282 / 282 |
| Duração / FPS efetivo | 10,06 s / **27,98** (alvo 60) |
| Intervalos mediana / P95 / P99 / máx | 35,53 / 36,83 / 38,08 / 41,14 ms |
| Regressões / intervalos zero / avisos DTS na captura | 0 / 0 / 0 |
| Barcode CRC | 282/282; 237 sequências; 0 regressões; 1 salto |
| Frames repetidos | 45, todos repetição da fonte; 0 duplicações do pipeline |
| Violações por deslocamento −2 / −1 / 0 / +1 / +2 | 280 / 194 / **1** / **0** / 236 |
| Erro PTS relativo | 0 ns (limite 10 µs) |
| Incerteza temporal | 5,5–11,5 µs; 12 amostras, antes e depois; 0 frames não confiáveis |
| Arquivo | H.264, sem B-frames, decodificação completa sem erros |

- Violação em `shift=0`: frame 165 mostra conteúdo desenhado 1,23 ms **depois** do `capture_ns`. `shift=+1` sem violações: o teste não discriminou deslocamento de um frame. Critério do protocolo não atendido.
- Causa provável (não isolada): GPU saturada pelo simulador. O renderizador de teste também caiu para mediana de 35,7 ms por atualização. O `x11grab` carimba o tempo antes de ler a tela, então uma leitura lenta pode conter pixels posteriores ao timestamp.
- `VideoResult` (método de encerramento) e consumo de recursos **não foram preservados**: o harness temporário falhou no pós-processamento (nome de método errado, fora do código do projeto) antes de persisti-los. Métricas acima vêm da análise posterior dos arquivos, sem recaptura.
- `ffmpeg -f null` sem `-fps_mode passthrough` emite avisos de DTS do muxer nulo; com passthrough, nenhum.
- Pendente: repetir com o simulador fechado. Para o I4-C: o limiar de lacuna (100 ms) não detecta queda para 28 FPS; avaliar gate por FPS efetivo / P95 de intervalo.

**Decisão preliminar para o I4-C:** avaliar diário incremental `actions.jsonl` para preservar eventos brutos em interrupção abrupta. Não implementado.

### Repetição ociosa autorizada — 17:25: APROVADA (condições controladas)

Simulador encerrado pelo responsável e ausente; sem processos residuais antes ou depois. Mesmo protocolo, janela, região, comando e módulos. No harness temporário, corrigida a chamada ao writer e a gravação do resultado antes da análise. Artefatos: `data/sessions/_diagnostics/i4b/20261212-172501/`.

Base: GPU 11 %, NVENC 0 %, VRAM 626 MiB, CPU ~3 %, 10,6 GiB disponíveis (Steam, VS Code e navegador abertos).

| Métrica | 1ª (simulador aberto) | 2ª (ociosa) |
|---|---|---|
| Frames (showinfo = decodificados = Parquet) | 282 | 605 |
| FPS efetivo | 27,98 | 59,999 |
| Intervalo mediana / P95 / P99 / máx (ms) | 35,53 / 36,83 / 38,08 / 41,14 | 16,667 / 16,678 / 17,052 / 17,53 |
| Regressões / zero / DTS | 0 / 0 / 0 | 0 / 0 / 0 |
| CRC barcode | 282/282 | 605/605 |
| Ordem invertida / sequências saltadas | 0 / 1 | 0 / 0 |
| Violações shift −1 / 0 / +1 | 194 / 1 / 0 | 323 / 0 / 323 |
| Repetições da fonte | 45 | 281 |
| Duplicações do pipeline | 0 | 0 |
| Erro PTS relativo máx | 0 ns | 0 ns |
| Incerteza temporal (µs) | 5,5–11,5 | 4,3–11,2 |
| GPU / NVENC méd (máx) | não preservado | 20 % (58 %) / 5,9 % (9 %) |
| CPU FFmpeg méd (máx), 1 núcleo = 100 % | não preservado | 135 % (201 %) |
| RSS FFmpeg / VRAM máx | não preservado | 307 MB / 768 MiB |
| CPU sistema (`vmstat`, us+sy) | não preservado | ~13–26 % |
| Encerramento | não preservado | `q`, retorno 0, `ok`, sem erros de parse |

As repetições da fonte são maiores na 2ª porque o renderizador de teste atualiza em cadência irregular (324 sequências em 10 s) e a captura roda a 60 FPS. Identidade e ordem visual não comprovam latência física ponta a ponta. A 1ª execução é mantida como observação sob carga concorrente não controlada; a causa (GPU saturada) segue provável, não isolada.

## I4-C — Orquestração e CLI (2026-12-12)

I4-B aprovado pelo responsável (condições controladas) e I4-C autorizado.

### Uso
```bash
.venv/bin/python scripts/record_session.py devices
.venv/bin/python scripts/record_session.py check [--region X,Y,L,A | --window-id ID | --window-name T]
.venv/bin/python scripts/record_session.py record --name NOME --duration 60 [--region ...] [--countdown 5] [--output-dir DIR]
.venv/bin/python scripts/record_session.py validate data/sessions/NOME   # provisório
.venv/bin/python scripts/record_session.py report data/sessions/NOME     # provisório
```
Códigos de saída: 0 `completed`; 1 erro de pré-condição ou configuração; 2 argumentos; 3 `rejected`; 4 `failed`; 5 `interrupted`.

### Encerramento e estados
Ordem: vídeo, controle, drenagem final, relógio. Depois: frames, sincronização, avaliação e publicação.

| Situação | Estado |
|---|---|
| Duração atingida, sem falhas | `completed` (inelegível até o I4-D) |
| Overflow, `SYN_DROPPED`, lacuna de `action_id`, relógio não confiável | `rejected` |
| Desconexão, morte de produtor, falha ou travamento do vídeo, escrita, processamento, encerramento não confirmado | `failed` |
| SIGINT, SIGTERM, disco abaixo de 5 GiB | `interrupted` |

Perda de integridade encerra a gravação na hora. Encerramento não confirmado: uma segunda tentativa; persistindo, o dispositivo não é liberado, nenhuma thread é morta à força e não há processamento.

### Verificado
- 134/134 testes (109 anteriores + 25), três execuções; `pip check` limpo. Controle e vídeo simulados; um teste usa FFmpeg real com fonte sintética e `libx264`.
- `devices` e `check` no hardware real (somente leitura): controle reconhecido, `h264_nvenc` presente; região falhou como esperado com o simulador fechado.

### Limitações
- Nenhuma sessão real completa (controle físico + x11grab/NVENC) foi gravada.
- `EV_FF` real não foi exercitado por este código; queda abrupta perde `feedback.parquet`.
- Ctrl+C sem `--duration` marca a sessão como `interrupted`; use duração para sessões completas.
- Com o diário, uma queda abrupta deixa `metadata.json` em `recording`; não há recuperação.
- Falha ao publicar o `metadata.json` final deixa o estado anterior (inelegível).
- Desempenho sob carga permanece no I5.

---

## I4-C — Primeira sessão integrada real e aprovação (2026-12-12)

Sessão `teste02` (gravada pelo responsável): 60,17 s, 3610 frames, 59,999 FPS, 7248 snapshots a 119,96 Hz, 11.154 eventos nativos, 31 eventos de Force Feedback, sem perdas. **I4-C aprovado pelo responsável.** A sessão é evidência experimental, não demonstração aprovada para treinamento. A tentativa anterior (`teste01`) capturou o monitor errado e não é evidência do jogo.

## I4-D — Validador definitivo (2026-12-12)

Critérios e contrato: DATASET.md, seção 10.

### Uso

```bash
python scripts/record_session.py validate data/sessions/<id>
python scripts/record_session.py validate data/sessions/<id> --annotations notas.jsonl --output-dir saida
python scripts/record_session.py report data/sessions/<id>
```

Saída de `validate`: 0 elegível; 6 tecnicamente aprovada e não elegível; 3 rejeitada; 1 erro. Sem `--output-dir` e sem `--annotations`, sessão 1.4 tem `quality_report.json` e a elegibilidade de `metadata.json` atualizados; sessão legada nunca é alterada. `record` executa o validador ao final.

### Testes

147 testes (134 anteriores e 13 novos) com `-W error::ResourceWarning`, aprovados em três execuções ociosas; `pip check` sem problemas; nenhuma dependência nova. Dois testes do I4-C tiveram as asserções atualizadas porque o comportamento provisório que afirmavam (`awaiting_i4d_validation`, relatório provisório) foi removido; os testes do I4-C passaram a usar limites temporais folgados, pois medem orquestração e os limites são exercitados no `test_i4d.py`.

Com CPU saturada artificialmente, `test_22_scalability_streaming_large_volume` (anterior, limite de 15 s) excede o tempo (17,5 s; 5,7 s ocioso). Não foi alterado.

Durante o desenvolvimento, sob essa carga os critérios de controle reprovaram sessões simuladas por frequência baixa e deadlines perdidos: comportamento esperado do validador.

### Validação de `teste02` (sem nova captura)

Os 11 arquivos da sessão têm o mesmo SHA-256 antes e depois. Saídas em `data/sessions/teste02_validation/` (ignorada pelo Git).

| Item | Resultado |
|---|---|
| Estrutural | Aprovado: frames e dataset reproduzidos sem divergência; PTS com erro máximo 0 ns; `action_id` contíguo; diário igual ao Parquet |
| Temporal | Aprovado: 59,999 FPS; mínimo em janela de 1 s 60; P95 16,70 ms; P99 17,08 ms; máximo 38,84 ms |
| Controle | Aprovado: 119,97 Hz; jitter P95 0,137 ms; 2 deadlines perdidos; latência P95 0,202 ms |
| `delta_ns` | Mínimo −8,31 ms; mediana −2,85 ms; nenhum positivo |
| Marcador candidato | `BTN_WEST` aos 10,04 s |
| Exclusão experimental | Frames 606–819 (10,10 a 13,67 s), 214 frames: 3610 → 3396 candidatos |
| Revisão semântica | `pending` |
| Elegibilidade | Não: `semantic_review_pending`, `legacy_session_without_checksums` |

O intervalo veio de inspeção visual só desse trecho; a sessão não foi revisada por inteiro. O chat do jogo, com nome de usuário, segue visível nas imagens.

### Memória

- Distribuições de `SyncMetrics`, do controlador e dos frames: histogramas de tamanho limitado.
- `synchronize_stream`: pico de 0,09 MB com 5 mil frames, 0,08 MB com 40 mil e com 216 mil (1 h).
- `validate` de `teste02`: pico de 89 MB de RSS (inclui bibliotecas), cerca de 33 s.
- Crescem linearmente, e pouco: mapa de `action_id` (1 byte por ação). Anotações limitadas a 10 mil registros; marcadores de reinício a mil.

### Limitações

- Latência física controle→imagem, carga de GPU/NVENC/CPU e adequação visual do conteúdo não são medidas.
- SHA-256 detecta alteração acidental; quem editar artefatos e evidência juntos não é detectado.
- Jitter e deadlines perdidos vêm da evidência do recorder; não são recalculáveis pelas ações.
- `_showinfo_frames.jsonl` passa a ser necessário para revalidar.
- A revalidação relê e redecodifica o vídeo; `record` demora mais ao final.
- Os limites são preliminares. O validador novo não foi exercitado em uma gravação real 1.4.

### Pendências do I5

- Gravação real 1.4 de ponta a ponta, com simulador e controle.
- GPU, NVENC, CPU e memória durante a pilotagem; cadência sob carga.
- Atraso entre timestamp de captura e conteúdo visual; latência física.
- Revisar os limites com dados de várias sessões.
- Desativar o chat do jogo antes da coleta definitiva.

---

## I4-R1 — Correções da auditoria integrada (2026-12-12)

Auditoria do Codex sobre o I4-D: 147/147 e `teste02` reproduzidos; 1 P0, 5 P1, 1 P2. Contrato: DATASET.md, seção 11. Aguarda reauditoria; I5 bloqueado.

| ID | Correção | Arquivos | Regressão (`tests/test_i4r1.py`) | Contraexemplo agora |
|---|---|---|---|---|
| P0-01 | Aprovação exige digest do conteúdo revisado | `annotations.py`, `validator.py`, `cli.py` | `SemanticBindingTest` | 121 frames, 111 aprovados, exclusão removida: `pending`, inelegível |
| P1-01 | Publicação única; marcador terminal | `validator.py`, `session.py`, `cli.py`, `config.py`, `video.py` | `TerminalRejectionTest` | Diário restaurado: continua rejeitada |
| P1-02 | Evidência e hashes obrigatórios; log selado; 1.3 inelegível | `validator.py`, `session.py` | `EvidenceTest` | Cada ausência ou contradição bloqueia |
| P1-03 | Cobertura e cadência do relógio | `validator.py` | `ClockCoverageTest` | Uma amostra no meio: `rejected` |
| P1-04 | Grupo sem `SYN_REPORT` é perda de integridade | `controller.py` | `IncompleteGroupTest` | `EV_ABS` antes do `stop()`: `rejected` |
| P1-05 | Decisão em ns; domínios e teto dos limites | `config.py`, `validator.py`, `controller.py`, `stats.py` | `NumericTest`, `NumericEvidenceTest` | 2.000.001 ns, NaN, gap infinito e razão 1,5 bloqueiam |
| P2-01 | Force Feedback contraditório vira `compromised` | `validator.py` | `FeedbackCoherenceTest` | Marcado, sem bloquear |
| Memória | Janela interrompida em intervalo <= 0 e com teto | `stats.py` | `BoundedWindowTest` | PTS iguais não crescem |

### Resultados

`.venv/bin/python -B -W error::ResourceWarning -m unittest discover -s tests -p 'test_*.py' -v`: **164/164** em três execuções (~93 s). `pip check` sem problemas. Nenhuma dependência nova.

`ProductionCycleTest`: ciclo 1.4 com `configs/recorder_default.json` e limites de produção, controle simulado em threads reais e vídeo simulado a 60 FPS: técnico aprovado, revisão `pending`, aprovação com digest, elegível.

`teste02` (saída em `data/sessions/teste02_validation/r1_*`): 11 arquivos com o mesmo SHA-256; técnico aprovado; 3610 → 3396 com a exclusão experimental; inelegível (`semantic_review_pending`, `legacy_session_without_checksums`).

### Mudanças em testes anteriores (nenhuma asserção alterada)

- `test_i4c.py`: o afrouxamento de limites, agora proibido em produção, virou patch explícito de `PRODUCTION_BOUNDS` só nos testes; o vídeo falso grava `_showinfo_frames.jsonl`, agora obrigatório.
- `test_i4c.py`, fonte FFmpeg sintética: os timestamps nasciam no futuro (`-re` adianta o PTS nominal) e a nova cobertura os rejeitava. Passou a usar `RTCTIME` e `-enc_time_base 1/1000000`.
- `test_i4d.py`: a aprovação de revisão leva `content_digest`; o teste de limites injeta jitter em ns e contagem de deadlines.

### Limitações

- Não há assinatura: apagar as três cópias do marcador, ou editar métricas da evidência de forma coerente, não é detectado. O digest vincula conteúdo, não identifica o revisor.
- Jitter e deadlines perdidos não são recalculáveis pelos artefatos.
- Eventos ainda no buffer do kernel no `stop()` não são vistos; um grupo cortado nesse instante rejeita a sessão. A lista de eventos pendentes sem `SYN_REPORT` não tem teto até o encerramento.
- Crescem com a duração: série de relógios no ClockMapper (1 amostra/s) e mapa de `action_id` (1 byte/ação).
- Os testes com threads reais e limites de produção podem reprovar em máquina saturada; não rodei esta suíte sob carga.
- Nenhuma gravação real 1.4; pendências do I5 inalteradas.

### I4-R2 — Correção final do P1-01

Reauditoria: seis achados e a robustez de memória confirmados; restou o P1-01. A CLI exportava para `--output-dir` antes de publicar, e não atualizava o `quality_report.json` local.

- Publicação local antes da exportação; falha de exportação sai com código 1.
- Rejeição terminal grava os três registros (`rejection.json` primeiro), mesmo com falha parcial; o recorder não a apaga ao regravar o metadata.
- `report` e `iter_training_frames` recusam registros inconsistentes ou rejeitados.

Testes: 5 novos em `tests/test_i4r1.py`; 169/169; `pip check` limpo. `teste02` não foi revalidado nem modificado. Limitação: se a gravação do `metadata.json` falhar, ele permanece desatualizado; quem o ler isoladamente, sem o marcador, não verá a rejeição. Aguarda confirmação do Codex.

## Aprovação do I4 (2026-12-12)

I4 aprovado oficialmente pelo responsável. Auditoria independente: 169/169, sete achados corrigidos, P1-01 aprovado, zero bloqueadores conhecidos, `pip check` limpo, schema 1.4.

## I5 — Validação experimental no FPV Drone Simulator

Preparação (2026-12-12): 146,6 GiB livres; ThrustMaster XB1 em `/dev/input/event9`; janela do simulador 1920×1080+1920+0 (DP-2); nenhum processo residual do recorder; configuração de produção `configs/recorder_default.json` sem alteração. O único gamepad virtual presente é o `Microsoft X-Box 360 pad 0` do Steam Input, criado pelo processo `steam`. Recursos amostrados a 1 Hz em `data/sessions/_i5_monitor/`.

### I5-A — `i5_a_idle` (2026-12-12): rejeitada; repouso não cumprido

- Resultado: `completed`, técnico `rejected` (`frame_interval_p95_exceeded`, `frame_interval_p99_exceeded`), revisão pendente. Artefatos preservados.
- Protocolo: houve movimento (yaw e roll até ±1,00; pitch até 1,00; imagem em deslocamento). Não vale como teste de repouso.
- Vídeo: 604 frames, 10,14 s, 59,45 FPS (mínimo local 55), P50/P95/P99/máx 16,67/22,35/28,36/31,27 ms; sem lacunas, regressões, intervalos zero ou duplicados; erro de PTS 0 ns.
- Intervalos > 20 ms agrupados: 0–0,43 s (partida) e 9,83–10,12 s (causa não identificada). Sem os primeiros 0,5 s, P95 e P99 ficariam dentro dos limites. `teste02` tem o mesmo agrupamento na partida, diluído em 60 s. Hipótese não comprovada: aquecimento de x11grab/NVENC.
- Controle: 2082 eventos, 1255 snapshots, 120,00 Hz, jitter P95/P99 0,113/0,84 ms, 0 deadlines perdidos, latência P95/P99 0,103/0,77 ms, sem perdas.
- Sincronização: 604/604 válidos, `delta_ns` de −7,83 a −0,11 ms, idade P95 2,69 ms, 0 violações causais.
- Force Feedback: `available_no_events`.
- Recursos (10 amostras, média/máx): GPU 84,5/94 %, NVENC 7,1/8 %, VRAM 1691 MiB, CPU sistema 32/37 %, FFmpeg 105/145 % de um núcleo, recorder 5,7/8,4 %, RSS 280 e 63 MiB; 50,4 MB (297,8 MB/min). Nenhum processo residual.
- O chat do jogo, com nomes de usuários, continua visível.

### I5-A — `i5_a_idle_r2` (2026-12-12): repouso, técnico aprovado

- Repetição sem alterar código, configuração ou critérios; imagem estática do início ao fim.
- `completed`, técnico `approved`; única razão de inelegibilidade: `semantic_review_pending`.
- Vídeo: 604 frames, 10,05 s, 60,00 FPS, P50/P95/P99/máx 16,67/16,70/16,97/20,27 ms; 2 intervalos > 20 ms, na partida; sem lacunas, regressões, intervalos zero ou duplicados; erro de PTS 0 ns.
- Controle: 900 eventos, 1253 snapshots, 120,00 Hz, jitter P95/P99 0,136/0,70 ms, latência P95/P99 0,174/0,75 ms, sem perdas. 604/604 válidos, 0 violações causais, idade P95 8,14 ms.
- Estado em repouso: throttle 0,500 (centro do stick), yaw ≈ 0,000, pitch 0,000, roll −0,018 (desvio do stick). Os 900 eventos são ruído dos sticks.
- Force Feedback: `available_no_events`.
- Recursos (média/máx): GPU 77,7/78 %, NVENC 6,9/8 %, VRAM 1637/1656 MiB, CPU sistema 31,5/39,9 %, FFmpeg 104/138 % de um núcleo, recorder 4,5/5,7 %, RSS 301 e 61 MiB; 8,8 MB (52,4 MB/min, cena estática). Nenhum processo residual.
- O agrupamento de intervalos longos de `i5_a_idle` não se repetiu nesta magnitude. A diferença entre as duas execuções inclui o movimento da cena; a causa continua não comprovada.

### I5-B — `i5_b_axes` (2026-12-12): técnico aprovado; roll não exercitado

- `completed`, técnico `approved`, revisão pendente. 910 frames, 15,15 s, 60,00 FPS, P95/P99/máx 16,69/16,74/20,42 ms; 1 intervalo > 20 ms na partida.
- Controle: 2091 eventos, 1849 snapshots, 120,00 Hz, jitter P95/P99 0,276/0,74 ms, sem perdas. 910/910 válidos, 0 violações causais, idade P95 6,02 ms.
- Sinais e amplitudes: throttle cima = 1,000 (bruto −32768), baixo = 0,000; yaw esquerda = −1, direita = +1; pitch frente = +1 (bruto −32768), trás = −1. Cruzamento máximo entre eixos: yaw 0,30 durante throttle; roll 0,15 durante pitch.
- **Roll não foi movido** (máximo 0,149, só cruzamento): a sequência terminou em pitch aos 14,9 s. Verificação dos quatro eixos incompleta.
- Imagem só responde nos primeiros ~4 s (throttle); depois o drone fica parado. Resposta visual de yaw e pitch não verificada nesta sessão.
- Force Feedback: `captured_events`, 3 comandos `EV_FF` (efeito 0, valor 1) entre 3,54 e 3,84 s, 0 perdas.
- Recursos (média/máx): GPU 77/79 %, NVENC 8,4/9 %, VRAM 1707/1709 MiB, CPU sistema 31/38 %, FFmpeg 107/138 % de um núcleo, recorder 5,3/6,6 %, RSS 315 e 64 MiB; 31,1 MB (123 MB/min). Nenhum processo residual.

### I5-B — `i5_b_axes_r2` (2026-12-12): técnico aprovado; falta roll à direita

- 20 s (protocolo previa 15; ampliado com autorização). `completed`, técnico `approved`, revisão pendente. 1209 frames, 60,00 FPS, P95/P99/máx 16,70/16,76/21,85 ms; 1 intervalo > 20 ms na partida; 1 frame com conteúdo repetido já na fonte (checksum anterior ao encoder).
- Controle: 2049 eventos, 2449 snapshots, 120,00 Hz, jitter P95/P99 0,227/0,65 ms, sem perdas. 1209/1209 válidos, 0 violações causais, idade P95 4,48 ms.
- Throttle 1,000/0,000, yaw −1/+1, pitch +1/−1 confirmados com os mesmos sinais. Roll esquerda = −1 nos últimos 0,4 s; **roll à direita não exercitado** (máximo +0,42, cruzamento durante pitch).
- Force Feedback: 2 comandos `EV_FF` (efeito 0) em 6,01 e 6,31 s.
- Recursos (média/máx): GPU 77/79 %, NVENC 6,9/8 %, VRAM 1702 MiB, CPU sistema 30/38 %, FFmpeg 107/136 % de um núcleo, recorder 4,9/6,6 %; 45,7 MB (136 MB/min). Nenhum processo residual.

### I5-B — `i5_b_roll` (2026-12-12): complemento de roll, técnico aprovado

- 10 s, só stick direito. `completed`, técnico `approved`, revisão pendente. 607 frames, 60,00 FPS, P95/P99/máx 16,70/16,72/17,15 ms, nenhum intervalo > 20 ms.
- Roll: −1,000 (bruto −32768, 0,61–4,23 s) e +1,000 (bruto 32767, 6,62–10,27 s); cruzamento máximo em pitch 0,17. O piloto confirmou: esquerda, centro, direita. Portanto roll esquerda = −1 e direita = +1; verificação dos quatro eixos concluída.
- Controle: 1097 eventos, 1241 snapshots, 120,00 Hz, sem perdas. 607/607 válidos, 0 violações causais. Force Feedback `available_no_events`.
- Recursos (média/máx): GPU 42/47 % (outro mapa), NVENC 5,4/6 %, VRAM 1654 MiB, FFmpeg 103/131 % de um núcleo; 6,5 MB (38 MB/min). Nenhum processo residual.

Force Feedback em I5-B: o piloto relatou vibração quando o drone atingiu o teto do galpão. Os comandos `EV_FF` (3 em `i5_b_axes`, 2 em `i5_b_axes_r2`) chegaram com o stick de throttle já embaixo e, pela imagem, próximos ao retorno do drone ao chão; podem vir do teto ou do impacto no piso, o registro não distingue. A correspondência é apenas qualitativa.

### I5-C — `i5_c_controlled` (2026-12-12): técnico aprovado

- `completed`, técnico `approved`, revisão pendente. 1804 frames, 30,05 s, 60,00 FPS (mínimo local 60,0), P50/P95/P99/máx 16,67/16,69/16,71/17,57 ms; nenhum intervalo > 20 ms, lacuna, regressão, intervalo zero ou duplicado; erro de PTS 0 ns.
- Controle: 4970 eventos, 3640 snapshots, 119,97 Hz, jitter P95/P99 0,533/0,92 ms, 1 deadline perdido, latência P95/P99 0,101/0,71 ms (máx 8,59), sem overflow, `SYN_DROPPED` ou desconexão.
- Sincronização: 32 amostras de relógio, lacuna máxima 1,0005 s, incerteza máxima 16,7 µs; 1804/1804 válidos, `delta_ns` de −8,70 a 0,00 ms, idade P95 8,20 ms, 0 violações causais, 4 eventos recebidos após o frame e associados.
- Uso dos eixos: dois ou mais eixos ativos em 793 dos 1804 frames, os quatro em 25; yaw quase só para a direita (mínimo −0,16).
- Imagem (1 quadro/s): voo contínuo, sem menus ou reinícios. Nenhum intervalo candidato à exclusão identificado nessa amostragem; a revisão semântica segue pendente.
- Force Feedback: `available_no_events`.
- Recursos (29 amostras, média/máx): GPU 39,9/56 %, NVENC 6,6/7 %, VRAM 1651/1654 MiB, CPU sistema 27,4/50,2 %, FFmpeg 111/139 % de um núcleo, recorder 5,5/8,5 %, RSS 293 e 65 MiB; 69,1 MB (138 MB/min). Nenhum processo residual.

### I5-D — `i5_d_freeflight` (2026-12-12): técnico aprovado

- `completed`, técnico `approved`, revisão pendente. 3608 frames, 60,12 s, 60,00 FPS (mínimo local 60,0), P50/P95/P99/máx 16,67/16,70/16,72/20,12 ms; 1 intervalo > 20 ms na partida; sem lacunas, regressões, intervalos zero ou duplicados; erro de PTS 0 ns.
- Controle: 10993 eventos, 7248 snapshots, 119,96 Hz, jitter P95/P99 0,484/1,00 ms, 3 deadlines perdidos, latência P95/P99 0,205/0,96 ms (máx 18,95), sem perdas. Quatro eixos até os extremos (throttle 0,43–1,00, sem uso abaixo do centro).
- Sincronização: 62 amostras de relógio, lacuna máxima 1,0016 s; 3608/3608 válidos, idade P95 7,85 ms, 0 violações causais, 15 eventos associados após o frame.
- Force Feedback: `captured_events`, 30 comandos `EV_FF` (efeito 0), 0 perdas, em quatro grupos: 14,3–14,6 s; 18,8–19,8 s; 37,1–37,6 s; 56,6–60,3 s. Na amostragem de 1 quadro/s, os grupos coincidem com contato ou proximidade imediata de obstáculos (arcos, paredes); é correspondência qualitativa.
- Imagem: voo contínuo, sem menus; perto de 19–21 s o drone fica invertido (botão A pressionado em 20,1 s). Nenhum marcador de reinício. Intervalos a revisar pelo piloto: ~18,8–21 s e ~56,6–60,1 s. Nada anotado sem confirmação.
- Mapa de blocos (não o galpão): GPU 44,6/67 % (média/máx).
- Recursos (57 amostras): NVENC 7,2/8 %, VRAM 1654/1684 MiB, CPU sistema 36,4/69 %, FFmpeg 115/153 % de um núcleo, recorder 6,3/10,3 %, RSS 319 e 68 MiB (máx); 258,2 MB (258 MB/min). Nenhum processo residual.

### I5-E — `i5_e_interrupt` (2026-12-12): interrupção conforme

- Ctrl+C após ~23 s (previsto ~15 s). `interrupted`, saída 5, técnico `rejected`, inelegível: `interrupted_by_sigint`, `session_not_completed`, `semantic_review_pending`. Sem rejeição terminal.
- Drenagem completa (`sync_consumed_fully`), FFmpeg encerrado por `q`, produtores parados, 9 SHA-256 conferem, nenhum processo ou temporário residual.
- 1416 frames válidos, 0 violações causais. 56 frames com conteúdo repetido na fonte nos últimos 1,2 s e um intervalo de 42,11 ms em 22,3 s, coincidindo com a saída do foco do jogo para o terminal (inferência pelo momento, não registrada).

### I5 — Consolidado

| Sessão | Técnico | Duração s | Frames | P95/P99/máx ms | Controle Hz | Jitter P95 ms | Deadlines perdidos | Idade P95 ms | EV_FF | GPU % méd/máx | MB/min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a_idle | rejected | 10,1 | 604 | 22,35/28,36/31,27 | 120,00 | 0,11 | 0 | 2,69 | 0 | 85/94 | 298 |
| a_idle_r2 | approved | 10,1 | 604 | 16,70/16,97/20,27 | 120,00 | 0,14 | 0 | 8,14 | 0 | 78/78 | 52 |
| b_axes | approved | 15,2 | 910 | 16,69/16,74/20,42 | 120,00 | 0,28 | 0 | 6,02 | 3 | 77/79 | 123 |
| b_axes_r2 | approved | 20,1 | 1209 | 16,70/16,76/21,85 | 120,00 | 0,23 | 0 | 4,48 | 2 | 77/79 | 136 |
| b_roll | approved | 10,1 | 607 | 16,70/16,72/17,15 | 120,00 | 0,15 | 0 | 6,97 | 0 | 42/47 | 38 |
| c_controlled | approved | 30,1 | 1804 | 16,69/16,71/17,57 | 119,97 | 0,53 | 1 | 8,20 | 0 | 40/56 | 138 |
| d_freeflight | approved | 60,1 | 3608 | 16,70/16,72/20,12 | 119,96 | 0,48 | 3 | 7,85 | 30 | 45/67 | 258 |
| e_interrupt | rejected (interrompida) | 23,6 | 1416 | 16,69/16,71/42,11 | 119,92 | 0,21 | 2 | 1,31 | 2 | 39/53 | 225 |

Em todas: mediana 16,667 ms, sem lacunas, regressões, intervalos zero, overflow, `SYN_DROPPED`, grupos incompletos ou desconexão; erro de PTS 0 ns; todos os frames válidos; 0 violações causais; lacuna de relógio <= 1,0016 s, incerteza de relógio < 20 µs.

Recursos (média por sessão; máximo entre parênteses): NVENC 5–8 % (9 %), VRAM 1,6–1,7 GiB, CPU do sistema 25–36 % (69 %), FFmpeg 103–115 % de um núcleo (153 %), recorder 4–6 % (10 %), RSS do FFmpeg até 322 MiB, do recorder até 68 MiB. GPU, NVENC, VRAM, CPU e RAM do sistema incluem o jogo e o desktop; CPU e RSS por processo são só do FFmpeg e do recorder.

Validação definitiva repetida nas oito sessões (`validate --output-dir`): relatórios idênticos aos gravados.

Verificação final: 169/169 testes, `pip check` limpo, `teste02` idêntico por SHA-256.

**Limitações.**
- Causa dos intervalos longos de `a_idle` (partida e fim) não comprovada.
- Movimento com GPU acima de 75 % foi pouco exercitado no I5: só `a_idle` (rejeitada) e os primeiros segundos das sessões de eixos.
- Atraso físico entre renderização e captura não medido. Protocolo possível, não executado: repetir o teste de código de barras do I4-B com o jogo carregando a GPU; mede desenho na tela até `capture_ns`, não a renderização do jogo.
- O vídeo registra o chat do jogo, com nomes de usuários.
- Sair do foco do jogo durante a gravação repete frames.
- Nenhuma sessão elegível: revisão semântica pendente. Intervalos candidatos em `d_freeflight`: ~18,8–21 s e ~56,6–60,1 s.

**Parecer.** Os critérios da seção 9 do I5 são atendidos com as ressalvas acima; o gate da Etapa 03 (partida humana com vídeo e eventos sincronizados, sem perdas inexplicadas) tem evidência. Aguarda decisão do responsável. Sem publicação da v0.3.0 e sem Etapa 04.

## Aprovação do I5 e conclusão da Etapa 03 (2026-12-12)

O responsável aprovou oficialmente o I5 e a conclusão da Etapa 03, com as ressalvas documentadas. A sessão adicional no galpão não é obrigatória.

I1 a I5 concluídos; 169/169 testes; sete achados da auditoria independente corrigidos e confirmados; schema 1.4; oito sessões experimentais; zero violações causais reportadas; interrupção controlada validada; nenhuma sessão experimental elegível para treinamento. A latência física não foi medida, e o Force Feedback não identifica inequivocamente colisões. Não houve confirmação do piloto sobre as vibrações do I5-D. O script de amostragem de recursos fica em `data/sessions/_i5_monitor/`, fora do versionamento.

### Pendências transferidas (não implementadas)

- Validação adicional sob carga gráfica elevada antes da coleta extensa.
- Investigação da desativação do chat.
- Revisão de intervalos com perda de foco, carregamento e reinícios.
- Revisão semântica das demonstrações.
- Limitação conhecida da latência física.
- Uso obrigatório dos mecanismos oficiais de elegibilidade pelos futuros consumidores do dataset.

## Parada pelo operador e trava compartilhada (E4-I1.1, 2026-12-13)

Alteração autorizada do recorder. Schema e critérios de qualidade inalterados. Substitui, para gravações sem duração, a orientação do I4-C de usar `--duration` para obter sessões completas.

| Encerramento | `stop_reason` | Estado |
|---|---|---|
| Duração atingida | `duration_reached` | Segue a validação |
| SIGUSR1 | `operator_stop` | Segue a validação |
| SIGINT, SIGTERM | `signal` | `interrupted` |

- SIGUSR1 só é atendido depois do primeiro frame e após as verificações de falha e disco. Sinais repetidos são ignorados; na contagem regressiva, cancela sem gravar. SIGINT tem precedência sobre SIGUSR1.
- Sessão curta demais ou sem eventos de controle continua reprovada pelo validador.
- `record` adquire `flock` em `data/.recorder.lock` (módulo `lock.py`); o dashboard não adquire a mesma trava, apenas consulta. `NEUROPILOT_RECORDER_LOCK` troca o caminho e serve para os testes.

Verificação: `tests/test_operator_stop.py` e `tests/explorer/test_management.py`; suíte com 199 testes aprovada. O responsável testou a gravação real pelo dashboard e aprovou o incremento.
