# Calibracao de Rosenzweig-MacArthur

O trabalho usa tres etapas separadas: gerar dados, calibrar parametros e analisar os resultados.

## 1. Gerar um dataset

Execute a partir deste diretorio:

```bash
python3 codigo/gerar_dados.py
```

O comando cria, por padrao:

```text
dados/datasets/rosenzweig_piloto_trajectories.npz
dados/datasets/rosenzweig_piloto_metadata.csv
```

Use `--name`, `--output-dir`, `--candidates`, `--observations`, `--noise-fractions`,
`--noise-replicates` e `--seed` para definir um novo dataset. O arquivo NPZ contem
as trajetorias e observacoes; o CSV contem os metadados por cenario.

## 2. Calibrar um dataset

Cada metodo recebe um NPZ previamente gerado e grava os resultados no mesmo formato:

```bash
python3 codigo/executar_calibracao.py \
  --method genetic_algorithm \
  --dataset dados/datasets/rosenzweig_piloto_trajectories.npz \
  --case-start 0 \
  --case-stop 10
```

O algoritmo genetico aceita ainda `--workers`, `--population-size`, `--generations`,
`--noise-fractions`, `--noise-replicates` e `--optimizer-seeds`. Execucoes ja
registradas com a mesma configuracao sao ignoradas.

As saidas padrao sao:

```text
dados/resultados/metricas.csv
dados/resultados/lotes/
dados/resultados/historicos/
```

Todo novo metodo deve usar `experiment_metrics.py` para montar e salvar suas
metricas. Dessa forma, os resultados de AG, redes neurais e PINNs podem ser
comparados no mesmo arquivo.

## 3. Inspecionar e analisar

- `codigo/data_rosenzweig.ipynb` carrega e visualiza um dataset ja criado.
- `codigo/visualizar_resultados.ipynb` le somente os resultados consolidados.
- `codigo/otimizacao_genetica.ipynb` e uma alternativa interativa ao comando de
  calibracao para o algoritmo genetico.

## Substituto MIMO para a calibração do notebook

Use o mesmo ambiente Python do notebook. A geração da base usa Joblib e
threadpoolctl. O treino, o teste e o modo `surrogate` também precisam de PyTorch.
A opção `numerical` funciona sem PyTorch.

A partir de `trabalhofinal/codigo`:

```bash
python -m pip install -r requirements-paralelo.txt torch
python executar_substituto.py ../dados/substituto_mimo gerar --simulacoes 5000 --n-jobs 32
python executar_substituto.py ../dados/substituto_mimo treinar --dispositivo cpu
python executar_substituto.py ../dados/substituto_mimo avaliar --dispositivo cpu
```

`gerar` usa os limites, as condições iniciais, os tempos e a configuração de
inversão numérica da primeira célula de `calibracao_ag.ipynb`. Salva
`base.npz`, com os parâmetros, as trajetórias sem ruído e os índices dos pontos
cuja integração falhou. `treinar` reutiliza a base e salva `modelo.pt`, com os
pesos da melhor época pela validação, as escalas ajustadas no treino e os índices
da divisão treino/validação/teste. As opções de arquitetura e treino estão em
`python executar_substituto.py PASTA treinar --help`. Use `--dispositivo cuda`
para treino ou avaliação em uma GPU compatível.

`avaliar` escreve `avaliacao_teste.json` e as figuras em `figuras_teste/`. O
NRMSE é o RMSE dividido pela amplitude de cada população no conjunto de teste.
O relatório também conta populações negativas, trajetórias de presa acima de
`max(N(0), K)` e o erro na condição inicial. As medições de inferência incluem
a transferência dos resultados para CPU quando a rede roda em GPU.

Para comparar campanhas, rode `calibracao_ag.ipynb` em `optimize` duas vezes,
com as mesmas configurações científicas e diferentes `PASTA_RESULTADOS`:

1. Use `MODELO_DIRETO = "numerical"` e uma pasta como `ag_numerico`.
2. Use `MODELO_DIRETO = "surrogate"`, aponte `ARQUIVO_MLP` para o checkpoint
   e selecione `DISPOSITIVO_MLP`. Use uma pasta como `ag_mimo`.
   `N_JOBS_SUBSTITUTO` controla a concorrência em CPU e começa em 1 para limitar
   a memória e o custo de carregar a rede. Em CUDA a campanha usa um processo.
   Para medir o efeito da troca do modelo com os mesmos recursos de CPU,
   use `n_jobs` e `N_JOBS_SUBSTITUTO` iguais nas duas campanhas.

Cada avaliação em lote inclui a população inicial ou os descendentes da geração.
O AG reaproveita os custos da elite. O custo penaliza trajetórias inválidas,
inclusive predições negativas da rede. A trajetória da MLP permanece na escala
física. Cada vencedor do AG com MLP é reavaliado pela EDO e tem os dois valores
de objetivo e as duas trajetórias gravados no JSON. Nos gráficos de ajuste, a
curva numérica e a curva da MLP podem ser comparadas com as observações.
Para carregar uma campanha MIMO, mantenha o checkpoint no caminho registrado.
O SHAP com MLP é opcional (`CALCULAR_SHAP_SUBSTITUTO`) e requer que os vetores
híbridos avaliados produzam trajetórias válidas.

```bash
python comparar_calibracoes.py ../dados/resultados/ag_numerico ../dados/resultados/ag_mimo \
    --saida ../dados/resultados/comparacao_mimo.json
```

O comparador confere configurações, sementes e observações. Reporta o custo
numérico dos vencedores, o ajuste das trajetórias, o erro dos parâmetros e a taxa
de sucesso por ruído e no total. Os tempos distinguem a campanha, a criação
da base e o treino. A amortização usa a economia observada por calibração e
supõe que ela se mantenha nas campanhas seguintes.
