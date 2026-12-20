# NeuroPilot — E05-I4.1: Protocolo Experimental `BC-01 V2.1` (Expansão Incremental do Dataset)

**Data:** 2026-12-15  
**Etapa / Incremento:** E05-I4.1 (`BC-01 V2.1 — Incremental Dataset Expansion`)  
**Estado técnico da infraestrutura:** **Pronta e validada funcionalmente** (snapshot V2.1 materializado e verificado, configurações das 3 sementes criadas, análise comparativa V1 vs V2.1 concluída, scripts de avaliação e comparação testados).  
**Estado experimental / científico:** **Pendente de execução manual dos 3 treinamentos pelo responsável** via Seção **H** de [`training.txt`](../../training.txt). Nenhum resultado de treinamento V2.1 foi fabricado ou executado automaticamente.

---

## 1. Pergunta Experimental

Mantendo **exatamente a mesma arquitetura** (`CompactCNN`, `879.844` parâmetros, inicializada do zero), a mesma resolução (`RGB 224 × 126`), frequência (`20 Hz`), contexto temporal (`T = 1`) e os mesmos hiperparâmetros da V1, a expansão incremental do conjunto de treinamento Freestyle de **`7.207` para `13.209` amostras (`+83,28%`)** pela incorporação da nova sessão oficialmente elegível `v2_takeoff_landing_01`:

1. Reduz o *overfitting* severo observado na V1 (melhor checkpoint na época 1 nas 3 sementes)?
2. Melhora MAE, RMSE, Active-MAE, $R^2$ e Pearson $r$ na validação histórica `i5_c_controlled`?
3. Atenua o colapso de variabilidade (`Std Ratio < 0,25` em `yaw`/`pitch`/`roll`) em todas as 3 sementes (`42`, `123`, `2026`)?
4. Que evidências o comparativo V1 vs V2.1 fornece para orientar a próxima coleta de dados?

---

## 2. Snapshots Versionados e Separação Estrita

| Versão | Snapshot ID | Digest (prefixo) | Tamanho | Treino (20 Hz, `T=1`) | Batches/época (`B=64`) | Validação | Test / OOD |
|---|---|---|---:|---:|---:|---|---|
| **V1 (preservado)** | `bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249` | `3404fa0eac47d2c8` | `768,36 MiB` | `7.207` (`demo_002_freestyle`, `i5_d_freeflight`) | `113` | `i5_c_controlled` (`602`) | Bloqueados (`863` / `838`) |
| **V2.1 (novo)** | `bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f` | `15f1866ae3db43b9` | `1.253,25 MiB` | `13.209` (`demo_002_freestyle`, `i5_d_freeflight`, `v2_takeoff_landing_01`) | `207` | `i5_c_controlled` (`602`) | Bloqueados (`863` / `838`) |

- **Normalização RGB (calculada exclusivamente em cada treino):**
  - V1: `mean = [0.565069, 0.652071, 0.675048]`, `std = [0.268657, 0.176919, 0.242664]` (inalterada).
  - V2.1: `mean = [0.555162, 0.653373, 0.684334]`, `std = [0.259143, 0.172951, 0.243476]`.
- **Variáveis acopladas documentadas explicitamente:** a ampliação de `7.207` para `13.209` amostras altera inevitavelmente **(1)** o número de atualizações do otimizador por época (`113 → 207` steps/época com `batch_size = 64`) e **(2)** as estatísticas de normalização RGB do conjunto de treino. Por isso, o trainer e o comparador registram explicitamente `batches_per_epoch` e `optimizer_steps_to_best` para cada semente.

---

## 3. Sessões Novas e Decisão sobre Validação Complementar

Ver inventário completo e análise quantitativa em [`bc01_v2_1_dataset_comparison.md`](bc01_v2_1_dataset_comparison.md):

- **`v2_takeoff_landing_01`** (Freestyle, `300,06 s`, `18.004` fr / `6.002` amostras @ 20 Hz): **incluída no treino V2.1** (`technical_status = approved`, `semantic_review = approved`, `eligible_for_training = true`).
- **`v2_takeoff_landing_02`** (mapa visual **Forest/Nature**, `60,08 s`, `3.606` fr / `1.202` @ 20 Hz): **excluída** por revisão semântica pendente (`semantic_review_pending`, `eligible_for_training = false`) e por pertencer a outro domínio visual fora do Freestyle-first.
- **`v2_takeoff_landing_03_warehouse`** (mapa **Warehouse**, `120,11 s`, `7.207` fr / `2.400` @ 20 Hz): **excluída** por reprovação técnica (`local_fps_below_minimum`: janela mínima `33,0 FPS < 54 FPS`), revisão semântica pendente e domínio Warehouse fora do experimento Freestyle-first.
- **Limitação de validação complementar:** não existem sessões Freestyle elegíveis adicionais além de `v2_takeoff_landing_01` para compor uma validação complementar independente sem retirar dados do treino. Assim, V1 e V2.1 são comparados na mesma validação histórica (`i5_c_controlled`, `N = 602`). Para uma avaliação futura específica de manobras (ex.: decolagem/pouso), recomenda-se gravar 1–2 sessões curtas independentes no Freestyle (45–60 s cada), aprová-las no fluxo oficial existente e opcionalmente manter um arquivo auxiliar externo (sem cortes físicos e sem alterar o Dataset Explorer) com os intervalos temporais identificados pelo pesquisador.

---

## 4. Hiperparâmetros Congelados (`V2.1 = V1`)

Configurações em `configs/bc/bc01_v2_1_full_seed{42,123,2026}.json`:
- `CompactCNN` (`879.844` parâmetros), inicialização do zero (sem reaproveitar pesos da V1).
- `AdamW(lr = 3e-4, weight_decay = 1e-4)`, `SmoothL1Loss(beta = 0.10, pesos iguais [1,1,1,1])`.
- `batch_size = 64`, `dropout = 0.1`, `AMP FP16`, `num_workers = 4`, `pin_memory = False`, `epochs = 100`, `early_stopping_patience = 15`, `ReduceLROnPlateau(factor = 0.5, patience = 5)`, sem data augmentation, sem oversampling, sem ponderação de loss.

---

## 5. Geração dos Relatórios Finais Após Execução Manual

Após concluir os treinamentos da **Seção H** de [`training.txt`](../../training.txt), executar:

1. Benchmark de inferência V2.1 (`scripts/benchmark_bc_inference.py`).
2. Comparação completa V1 vs V2.1 + decisão de coleta (`scripts/compare_bc01_v1_v2_1.py --export-md docs/behavioral_cloning/bc01_v2_1_results.md`).
3. Consolidação isolada V2.1 (`scripts/consolidate_bc01.py --regime v2_1_full_train ...`).

Os resultados finais serão gravados em:
- `experiments/behavioral_cloning/BC-01/comparison_v1_vs_v2_1/bc01_v1_vs_v2_1_comparison.{md,txt,json}`
- `experiments/behavioral_cloning/BC-01/comparison_v1_vs_v2_1/plots/*.svg`
- `docs/behavioral_cloning/bc01_v2_1_results.md`
