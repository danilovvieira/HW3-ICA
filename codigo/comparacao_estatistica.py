from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

SAIDA = Path(__file__).resolve().parent / 'resultados'
MODELOS = {'logistica': '', 'knn': '_knn', 'svm': '_svm'}


def comparar(tipo):
    dados = {
        nome: pd.read_csv(SAIDA / f'previsoes{sufixo}_{tipo}.csv')
        .set_index('indice_original', verify_integrity=True)
        for nome, sufixo in MODELOS.items()
    }
    real = dados['logistica']['classe_real']
    acertos = {}
    for nome, tabela in dados.items():
        # Conferir pareamento antes de comparar os erros.
        assert tabela.index.equals(real.index), 'Indices de teste diferentes'
        assert tabela['classe_real'].equals(real), 'Rotulos reais diferentes'
        assert tabela['classe_prevista'].isin([0, 1]).all()
        acertos[nome] = tabela['classe_prevista'].eq(real)
    linhas = []
    for a, b in combinations(MODELOS, 2):
        x, y = acertos[a], acertos[b]
        n11 = int((x & y).sum())
        n10 = int((x & ~y).sum())
        n01 = int((~x & y).sum())
        n00 = int((~x & ~y).sum())
        p = binomtest(n10, n10 + n01, p=0.5).pvalue if n10+n01 else 1.0
        linhas.append({'vinho': tipo, 'modelo_A': a, 'modelo_B': b,
                       'ambos_acertam': n11, 'so_A_acerta': n10,
                       'so_B_acerta': n01, 'ambos_erram': n00,
                       'n_teste': len(real), 'acuracia_A': x.mean(),
                       'acuracia_B': y.mean(), 'p_mcnemar': p})
    return linhas


def holm(p):
    p = np.asarray(p, dtype=float)
    ordem = np.argsort(p)
    ajustado = np.minimum(1, np.maximum.accumulate(
        (len(p) - np.arange(len(p))) * p[ordem]))
    resultado = np.empty_like(p)
    resultado[ordem] = ajustado
    return resultado


if __name__ == '__main__':
    resultados = pd.DataFrame(comparar('red') + comparar('white'))
    resultados['p_holm_6'] = holm(resultados['p_mcnemar'])
    resultados['significativo_bruto_5pct'] = resultados['p_mcnemar'] < 0.05
    resultados['significativo_holm_5pct'] = resultados['p_holm_6'] < 0.05
    resultados.to_csv(SAIDA / 'comparacao_estatistica.csv', index=False)
    print(resultados.to_string(index=False))
