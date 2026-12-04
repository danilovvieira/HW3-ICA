from pathlib import Path

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preparacao import carregar, dividir, pre_processamento, SEMENTE

SAIDA = Path(__file__).resolve().parent / 'resultados'


def avaliar(tipo):
    _, X, y = carregar(tipo)
    Xtr, Xts, ytr, yts = dividir(X, y)
    # Recupera a quantidade de atributos escolhida pela validacao do modelo linear.
    validacao = pd.read_csv(SAIDA / f'validacao_{tipo}.csv')
    k_atributos = int(validacao.loc[validacao.acuracia_cv.idxmax(), 'preditores'])
    anterior = pd.read_csv(SAIDA / f'previsoes_{tipo}.csv')
    assert anterior.indice_original.tolist() == Xts.index.tolist()
    assert anterior.classe_real.tolist() == yts.tolist()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    modelos = {
        'knn': (KNeighborsClassifier(weights='uniform', metric='euclidean'),
                {'classificador__n_neighbors': [3, 5, 7, 9, 11, 15, 21, 31]}),
        'svm': (SVC(kernel='rbf'),
                {'classificador__C': [0.1, 1, 10, 100],
                 'classificador__gamma': [0.01, 0.1, 1]})
    }
    for nome, (classificador, grade) in modelos.items():
        modelo = Pipeline([
            ('pre', pre_processamento()),
            ('selecao', SelectKBest(f_classif, k=k_atributos)),
            ('classificador', classificador)
        ])
        busca = GridSearchCV(modelo, grade, cv=cv, scoring='accuracy',
                             error_score='raise')
        busca.fit(Xtr, ytr)
        resultados = pd.DataFrame(busca.cv_results_)
        colunas = [c for c in resultados.columns if c.startswith('param_')]
        tabela = resultados[colunas + ['mean_test_score', 'std_test_score']]
        tabela.to_csv(SAIDA / f'validacao_{nome}_{tipo}.csv', index=False)
        pred = busca.predict(Xts)
        pd.DataFrame({'indice_original': Xts.index,
                      'classe_real': yts.to_numpy(),
                      'classe_prevista': pred}).to_csv(
                          SAIDA / f'previsoes_{nome}_{tipo}.csv', index=False)
        atributos = X.columns[busca.best_estimator_.named_steps['selecao'].get_support()]
        print(f'\n{tipo} - {nome}', flush=True)
        print(tabela.to_string(index=False), flush=True)
        print('Melhores parametros:', busca.best_params_, flush=True)
        print('Atributos:', ', '.join(atributos), flush=True)
        print('Melhor acuracia CV:', busca.best_score_, flush=True)
        print('Acuracia teste:', accuracy_score(yts, pred), flush=True)
        print('Matriz de confusao (real x prevista):\n',
              confusion_matrix(yts, pred, labels=[0, 1]), flush=True)


if __name__ == '__main__':
    for tipo in ('red', 'white'):
        avaliar(tipo)
