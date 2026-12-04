# Classificadores Lineares e Não Lineares - Wine Quality (UCI)

**Disciplina:** Inteligência Computacional Aplicada

---

## 1. Descrição do Projeto

Este repositório contém o código e o artigo do HW3, que compara um classificador linear com dois classificadores não lineares na tarefa de prever a qualidade de vinhos tintos e brancos a partir de 11 atributos físico-químicos do dataset *Wine Quality* (UCI).

A nota sensorial foi transformada em duas classes: classe 0 para notas até 5 e classe 1 para notas a partir de 6. As duas bases são tratadas separadamente e as duplicatas exatas são removidas antes da divisão em treino (70%) e teste (30%).

Os modelos avaliados são:

1. **Regressão Logística**, usada como referência linear e para escolher a quantidade de atributos (5, 8 ou 11).
2. **KNN (k vizinhos mais próximos)**, com busca do número de vizinhos.
3. **SVM com kernel RBF**, com busca dos parâmetros `C` e `gamma`.

O pré-processamento (transformação logarítmica dos atributos assimétricos, padronização e seleção de atributos pelo teste F) é ajustado apenas com os dados de treino, dentro de cada fold da validação cruzada estratificada de 5 folds. Os modelos são comparados pela acurácia no teste, pelas matrizes de confusão e pelo teste exato de McNemar, com correção de Holm para as seis comparações.

O artigo com a descrição completa e a discussão dos resultados está no arquivo `WH3-ICA.pdf`.

---

## 2. Autores e Contribuições

| Autor | Contribuição Principal |
| :---- | :--------------------- |
| **Jonas Albuquerque Araújo** | Preparação dos dados: remoção de duplicatas, criação das classes, divisão treino/teste e pré-processamento (`preparacao.py`). Escrita da introdução, pesquisa de referências e revisão final do artigo. |
| **João Otávio Brasil Nascimento** | Implementação da regressão logística e da escolha do número de atributos (`regressao_logistica.py`). Descrição dos métodos no artigo. |
| **Danilo Bezerra Vieira** | Implementação do KNN e do SVM-RBF e ajuste dos hiperparâmetros (`classificadores_nao_lineares.py`). Análise das matrizes de confusão e revisão final do artigo. |
| **Iuri Fernandes Bastos** | Comparação estatística com o teste de McNemar e correção de Holm (`comparacao_estatistica.py`). Geração das tabelas e figuras (`consolidar_resultados.py` e `gerar_graficos_hw3.py`) e discussão dos resultados. |

> **Nota:** Todos os autores participaram da revisão dos resultados e da redação final do artigo IEEE.

---

## 3. Dependências e Instalação

O código foi escrito em Python 3.11+ (testado com Python 3.13). As dependências e suas versões estão definidas em `codigo/requirements.txt`.

Para instalar todas as dependências de uma vez, execute na raiz do repositório:

```bash
pip install -r codigo/requirements.txt
```

## 4. Execução

Os arquivos `winequality-red.csv` e `winequality-white.csv` já estão na pasta `codigo/dados`, então não é preciso baixar nada.

Os scripts devem ser executados de dentro da pasta `codigo`, nesta ordem, porque cada etapa usa os arquivos gerados pela anterior:

```bash
cd codigo
python preparacao.py
python regressao_logistica.py
python classificadores_nao_lineares.py
python comparacao_estatistica.py
python consolidar_resultados.py
python gerar_graficos_hw3.py
```

Como a semente aleatória é fixa (42) e as versões das bibliotecas estão definidas em `codigo/requirements.txt`, os resultados obtidos com essas versões são os mesmos que estão no repositório e no artigo.

**Fonte dos dados:** Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality*. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T (licença CC BY 4.0).
