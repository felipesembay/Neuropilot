# Configurações Experimentais de Behavioral Cloning (`configs/bc/`)

Armazena arquivos de configuração declarativos, versionáveis e reproduzíveis para preparação de snapshots, divisão de sessões e parâmetros dos experimentos `BC-00` a `BC-05`.

## Regras

- Nenhuma nova sessão em `data/sessions/` entra automaticamente em um experimento existente: todas as sessões de `train`, `val`, `test`, `ood` e `excluded` devem estar declaradas explicitamente na configuração.
- Alterações de divisão experimental, frequência ou resolução devem gerar uma nova versão de configuração (ex.: `experiment_v1.json`) para preservar a rastreabilidade.
