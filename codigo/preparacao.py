from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PASTA = Path(__file__).resolve().parent / 'dados'
SEMENTE = 42


class LogAssimetria(BaseEstimator, TransformerMixin):
    """Identifica os atributos assimétricos apenas no conjunto recebido em fit."""

    def __init__(self, limite=0.75):
        self.limite = limite

    def fit(self, X, y=None):
        assimetria = X.skew()
        self.colunas_ = assimetria[assimetria.abs() > self.limite].index.tolist()
        return self

    def transform(self, X):
        X = X.copy()
        for coluna in self.colunas_:
            X[coluna] = np.log1p(X[coluna])
        return X


def pre_processamento():
    # Incluir esta etapa no Pipeline de cada classificador, antes do ajuste.
    return Pipeline([
        ('log', LogAssimetria()),
        ('escala', StandardScaler())
    ])


def carregar(tipo):
    dados = pd.read_csv(PASTA / f'winequality-{tipo}.csv', sep=';')
    if dados.isna().any().any():
        raise ValueError('Existem valores ausentes; revisar a base antes de prosseguir.')
    limpos = dados.drop_duplicates().copy()
    X = limpos.drop(columns='quality')
    y = (limpos['quality'] >= 6).astype(int)
    if X.duplicated().any():
        raise ValueError('Existem preditores repetidos; revisar a divisão dos dados.')
    return dados, X, y


def dividir(X, y):
    return train_test_split(X, y, test_size=0.30, random_state=SEMENTE,
                            stratify=y)


def inspecionar(tipo):
    dados, X, y = carregar(tipo)
    Xtr, Xts, ytr, yts = dividir(X, y)
    assert Xtr.merge(Xts, on=list(X.columns)).empty
    print(f'\nVinho {tipo}')
    print(f'Observacoes originais: {len(dados)}')
    print(f'Duplicatas: {len(dados) - len(X)}')
    print(f'Valores ausentes: {dados.isna().sum().sum()}')
    print(f'Preditores: {X.shape[1]}')
    print(f'Observacoes apos limpeza: {len(X)}')
    print('Classes:', y.value_counts().sort_index().to_dict())
    print('Treino:', len(Xtr), ytr.value_counts().sort_index().to_dict())
    print('Teste:', len(Xts), yts.value_counts().sort_index().to_dict())
    # Diagnóstico da partição de treino; no ajuste de modelos, o fit deve
    # ser repetido dentro de cada fold da validação cruzada.
    log = LogAssimetria().fit(Xtr)
    print('Atributos para log no treino completo:', ', '.join(log.colunas_))
    print('Sem sobreposicao de preditores entre treino e teste.')


if __name__ == '__main__':
    for tipo in ('red', 'white'):
        inspecionar(tipo)
