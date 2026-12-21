# NeuroPilot — Limitações Operacionais e Científicas (E06-I1 / E06-I2)

---

## 1. Ausência de atuação autônoma nesta etapa

- A entrega E06-I1 / E06-I2 implementa **exclusivamente** inferência visual em tempo real e Shadow Mode.
- O sistema **não** cria dispositivos virtuais, **não** escreve em `/dev/uinput` e **não** controla o drone no simulador.
- Qualquer atuação em malha fechada depende da etapa futura **E06-I3** (watchdog independente, parada de emergência e validação rigorosa de retomada humana) e de aprovação explícita do pesquisador.

---

## 2. Limitações científicas dos modelos atuais (herdadas da Etapa 05 / E05-I7)

- **Não comprovação de capacidade de voo autônomo:** desempenho offline e desempenho em Shadow Mode (malha aberta) não comprovam estabilidade em malha fechada (onde erros cumulativos causam *covariate shift*).
- **Redução do throttle ausente nos holdouts:** nenhum dos cinco candidatos previu `throttle <= 0.05` nos conjuntos protegidos da E05-I7. Em pouso ou descida controlada, o modelo pode manter potência excessiva.
- **Colapso de amplitude em pitch e roll:** todos os modelos subestimam variações de `pitch` e `roll`, limitando controle fino de inclinação e desvios laterais.
- **Saturação de throttle:** especialmente em `BC-01 V4-C` e `BC-01 V5-B`, há fração relevante de previsões próximas a `1.0`.
- **Falha fora do domínio (Warehouse OOD):** todos os cinco candidatos degradam severamente fora do mapa Freestyle; os testes iniciais devem ser restritos ao mapa Freestyle.
- **Semente única nos candidatos finais:** os modelos V4, V5 e BC-03 foram avaliados com `seed 42`, limitando conclusões sobre variância entre sementes.
- **Ponto médio do throttle (`0.5`):** `throttle = 0.5` é apenas a metade do intervalo calibrado `[0, 1]` e não representa condição garantida de voo estacionário (hover).

---

## 3. Limitações de medição temporal e telemetria

- **Latência física de renderização não mensurada:** todas as latências registradas por `TelemetryTracker` medem o pipeline observável em software (`CLOCK_MONOTONIC`: disponibilidade do frame na captura -> pré-processamento -> transferência H2D -> inferência -> pós-processamento -> previsão disponível). A latência interna entre a física do simulador FPV, a renderização na GPU e a disponibilidade no servidor X11 **não** é mensurada por este software.
- **Frequência de preview da interface web:** o preview visual no navegador é propositalmente limitado (`ui_preview_hz = 5 Hz`) para evitar sobrecarga de codificação JPEG/rede sobre o loop de inferência a `20 Hz`. A gravação e as métricas operam na taxa integral do loop de inferência.
- **Ausência de telemetria física do simulador:** o simulador não fornece altitude, velocidade, posição 3D ou sinal inequívoco de colisão. O Shadow Mode **nunca** fabrica essas grandezas nem interpreta Force Feedback como detector de colisão; qualquer ocorrência de manobra ou colisão é registrada apenas por anotação manual do pesquisador.

---

## 4. Limitações operacionais e dependências de validação humana

- Os testes automatizados (Testes A, B e E) validam equivalência numérica, desempenho computacional em GPU, causalidade, filas limitadas, persistência, recuperação de falhas e ausência de atuação.
- Os testes interativos com o simulador aberto e pilotagem humana (**Testes C, D e F**) dependem da execução presencial pelo pesquisador com o simulador FPV e o controle físico ThrustMaster. Portanto, os gates **E06-I1** e **E06-I2** **não** devem ser declarados integralmente aprovados antes da conclusão dessas validações reais.
