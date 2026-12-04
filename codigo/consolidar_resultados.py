from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from preparacao import carregar, dividir
from comparacao_estatistica import comparar, holm

BASE = Path(__file__).resolve().parent
R = BASE / 'resultados'
F = BASE / 'figuras'
T = BASE / 'tabelas'
F.mkdir(exist_ok=True)
T.mkdir(exist_ok=True)
TIPOS = {'red': 'Tinto', 'white': 'Branco'}
MODELOS = {'': 'Logística', '_knn': 'KNN', '_svm': 'SVM-RBF'}

# Arquivos de apoio, não um artigo final. Todos os valores vêm dos CSVs.
def pct(x):
    return f'{100*x:.2f}'.replace('.', ',')

def inteiro(x):
    return f'{int(x):,}'.replace(',', '.')

def tabela_tex(nome, caption, label, headers, linhas, alinhamento, larga=False):
    env = 'table*' if larga else 'table'
    texto = [rf'\begin{{{env}}}[t]', r'\centering', rf'\caption{{{caption}}}',
             rf'\label{{{label}}}', r'\footnotesize',
             rf'\begin{{tabular}}{{{alinhamento}}}', r'\hline',
             ' & '.join(headers) + r' \\', r'\hline']
    texto += [' & '.join(map(str, linha)) + r' \\' for linha in linhas]
    texto += [r'\hline', r'\end{tabular}', rf'\end{{{env}}}']
    (T / nome).write_text('\n'.join(texto) + '\n', encoding='utf-8')

caracteristicas = {}
selecao = {}
desempenho = []
matrizes = []
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 3, figsize=(7.05, 4.65), layout='constrained')
for i, (tipo, vinho) in enumerate(TIPOS.items()):
    dados, X, y = carregar(tipo)
    Xtr, Xts, ytr, yts = dividir(X, y)
    caracteristicas[vinho] = [len(dados), len(dados)-len(X), len(X), X.shape[1], int((y==0).sum()), int((y==1).sum()), len(Xtr), len(Xts)]
    val_linear = pd.read_csv(R / f'validacao_{tipo}.csv')
    selecao[vinho] = val_linear.set_index('preditores')['acuracia_cv']
    for j, (sufixo, modelo) in enumerate(MODELOS.items()):
        p = pd.read_csv(R / f'previsoes{sufixo}_{tipo}.csv')
        assert p.indice_original.tolist() == Xts.index.tolist()
        assert p.classe_real.tolist() == yts.tolist()
        m = confusion_matrix(p.classe_real, p.classe_prevista, labels=[0,1])
        acc = np.trace(m)/m.sum()
        if not sufixo:
            v = val_linear.loc[val_linear.acuracia_cv.idxmax()]
            cv, sd = v.acuracia_cv, v.desvio_cv
            config = '$C=1$'
        else:
            v = pd.read_csv(R / f'validacao{sufixo}_{tipo}.csv')
            v = v.loc[v.mean_test_score.idxmax()]
            cv, sd = v.mean_test_score, v.std_test_score
            if sufixo == '_knn':
                config = f'$k={int(v.param_classificador__n_neighbors)}$'
            else:
                c = f'{v.param_classificador__C:g}'.replace('.', '{,}')
                g = f'{v.param_classificador__gamma:g}'.replace('.', '{,}')
                config = f'$C={c},\\ \\gamma={g}$'
        desempenho.append({'vinho': vinho, 'modelo': modelo, 'configuracao': config, 'cv': cv, 'desvio_cv': sd, 'teste': acc, 'TN': m[0,0], 'FP': m[0,1], 'FN': m[1,0], 'TP': m[1,1], 'recall_0':m[0,0]/m[0].sum(), 'recall_1':m[1,1]/m[1].sum()})
        norm = m / m.sum(axis=1, keepdims=True)
        ax = axes[i,j]
        im = ax.imshow(norm, vmin=0, vmax=1, cmap='Blues')
        ax.set_title(f'({chr(97+i*3+j)}) {vinho} — {modelo}', fontsize=9)
        ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.tick_params(length=0)
        ax.set_xlabel('Classe prevista')
        if j == 0: ax.set_ylabel('Classe real')
        for a in range(2):
            for b in range(2):
                ax.text(b,a, f'{m[a,b]}\n({100*norm[a,b]:.1f}%)'.replace('.',','), ha='center', va='center', color='white' if norm[a,b]>.57 else '#172634', fontsize=9)
        for spine in ax.spines.values(): spine.set_visible(False)
cb = fig.colorbar(im, ax=axes, shrink=.83, pad=.025, ticks=[0,.25,.5,.75,1])
cb.ax.set_yticklabels(['0%','25%','50%','75%','100%'])
cb.set_label('Proporção na classe real', fontsize=8)
fig.savefig(F/'matrizes_confusao.pdf')
fig.savefig(F/'matrizes_confusao.png', dpi=300)
plt.close(fig)

nomes = ['Amostras originais','Duplicatas removidas','Amostras utilizadas','Preditores disponíveis','Classe 0','Classe 1','Treinamento','Teste']
linhas = [[n, inteiro(caracteristicas['Tinto'][i]), inteiro(caracteristicas['Branco'][i])] for i,n in enumerate(nomes)]
tabela_tex('01_dados.tex','Caracterização dos conjuntos de dados.','tab:dados',['Característica','Tinto','Branco'],linhas,'lrr')
pd.DataFrame(caracteristicas,index=nomes).to_csv(T/'01_dados.csv',index_label='caracteristica')
linhas=[]
for k in [5,8,11]:
    row=[str(k)]
    for vinho in TIPOS.values():
        v=selecao[vinho][k]; s=pct(v)
        row.append(r'\textbf{'+s+'}' if k==selecao[vinho].idxmax() else s)
    linhas.append(row)
tabela_tex('02_preditores.tex','Acurácia média na validação cruzada por número de preditores (\\%).','tab:preditores',['Preditores','Tinto','Branco'],linhas,'rrr')
pd.DataFrame(selecao).to_csv(T/'02_preditores.csv',index_label='preditores')
df=pd.DataFrame(desempenho)
df.to_csv(T/'03_desempenho.csv',index=False)
linhas=[]
for d in desempenho:
    acc=pct(d['teste'])
    if d['teste']==df.loc[df.vinho==d['vinho'],'teste'].max(): acc=r'\textbf{'+acc+'}'
    linhas.append([d['vinho'],d['modelo'],d['configuracao'],pct(d['cv']),acc])
tabela_tex('03_desempenho.tex','Configuração selecionada e acurácia média de validação cruzada (CV) e teste (\\%).','tab:desempenho',['Vinho','Modelo','Configuração','CV','Teste'],linhas,'lllrr',larga=True)
est=pd.DataFrame(comparar('red')+comparar('white'))
est['p_holm_6']=holm(est.p_mcnemar)
original=pd.read_csv(R/'comparacao_estatistica.csv')
assert np.allclose(est.p_mcnemar, original.p_mcnemar)
assert np.allclose(est.p_holm_6, original.p_holm_6)
est.to_csv(T/'04_mcnemar.csv',index=False)
nom={'logistica':'RL','knn':'KNN','svm':'SVM'}
linhas=[]
for d in est.itertuples():
    p=f'{d.p_mcnemar:.4f}'.replace('.',',')
    linhas.append([TIPOS[d.vinho],nom[d.modelo_A]+'--'+nom[d.modelo_B],p,f'{d.p_holm_6:.4f}'.replace('.',',')])
tabela_tex('04_mcnemar.tex','Teste exato de McNemar: valores brutos e ajustados por Holm para seis comparações. RL: regressão logística.','tab:mcnemar',['Vinho','Comparação','$p$ bruto','$p$ ajust.'],linhas,'llrr')
print(df[['vinho','modelo','cv','teste','TN','FP','FN','TP']].to_string(index=False))
print('Consolidação concluída; previsões e valores de McNemar conferidos.')
