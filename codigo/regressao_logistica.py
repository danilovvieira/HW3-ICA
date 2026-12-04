from pathlib import Path
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
from preparacao import carregar, dividir, pre_processamento, SEMENTE

SAIDA = Path(__file__).resolve().parent / 'resultados'


def avaliar(tipo):
    _, X, y = carregar(tipo)
    Xtr, Xts, ytr, yts = dividir(X, y)
    modelo = Pipeline([
        ('pre', pre_processamento()),
        ('selecao', SelectKBest(score_func=f_classif)),
        ('classificador', LogisticRegression(C=1.0, max_iter=1000))
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    busca = GridSearchCV(modelo, {'selecao__k': [5, 8, 11]}, cv=cv,
                         scoring='accuracy', return_train_score=False)
    busca.fit(Xtr, ytr)
    tabela = pd.DataFrame(busca.cv_results_)[['param_selecao__k', 'mean_test_score', 'std_test_score']]
    tabela.columns = ['preditores', 'acuracia_cv', 'desvio_cv']
    tabela.to_csv(SAIDA / f'validacao_{tipo}.csv', index=False)
    melhor = busca.best_estimator_
    nomes = X.columns[melhor.named_steps['selecao'].get_support()].tolist()
    pred = melhor.predict(Xts)
    matriz = confusion_matrix(yts, pred, labels=[0, 1])
    pd.DataFrame({'indice_original': Xts.index, 'classe_real': yts.to_numpy(),
                  'classe_prevista': pred}).to_csv(SAIDA / f'previsoes_{tipo}.csv', index=False)
    print(f'\n{tipo}:\n{tabela.to_string(index=False)}')
    print('Quantidade escolhida:', busca.best_params_['selecao__k'])
    print('Preditores:', ', '.join(nomes))
    print('Acuracia teste:', accuracy_score(yts, pred))
    print('Matriz (linhas: real; colunas: prevista):\n', matriz)
    print('Baseline majoritaria (classe do treino):', (yts == ytr.mode().iloc[0]).mean())


if __name__ == '__main__':
    SAIDA.mkdir(exist_ok=True)
    for tipo in ('red', 'white'):
        avaliar(tipo)
