from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import Normalize
import argparse
p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,default=Path('.')); p.add_argument('--saida',type=Path,default=Path('figuras')); args=p.parse_args(); base=args.base; out=args.saida; out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors=['#9b4155','#bb8a2a']; labels=['Tinto','Branco']; wines=['red','white']
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.04); plt.close(fig)
# Class distribution (relative to the corresponding dataset)
fig,ax=plt.subplots(figsize=(3.42,2.0),layout='constrained'); scores=np.arange(3,10)
for i,w in enumerate(wines):
    df=pd.read_csv(base/'dados'/f'winequality-{w}.csv',sep=';').drop_duplicates(); counts=df.quality.value_counts(normalize=True).reindex(scores,fill_value=0)*100
    ax.bar(scores+(i-.5)*.36,counts,width=.34,color=colors[i],label=labels[i],edgecolor='white',linewidth=.25)
ax.axvline(5.5,color='.3',linestyle='--',linewidth=.9); ax.set(xlabel='Nota de qualidade',ylabel='Frequência relativa (%)',xticks=scores,ylim=(0,52)); ax.text(5.38,49,'Classe 0',ha='right',va='top',fontsize=7); ax.text(5.62,49,'Classe 1',ha='left',va='top',fontsize=7); ax.legend(loc='upper right',bbox_to_anchor=(1, .79),frameon=False); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); save(fig,'distribuicao_qualidade')
# Tuning: shared line panel and two SVM panels; common color scale.
fig=plt.figure(figsize=(7.05,2.35),layout='constrained'); gs=fig.add_gridspec(1,4,width_ratios=[1.25,1,1,.055]); a=fig.add_subplot(gs[0,0]); mats=[]
for i,w in enumerate(wines):
    d=pd.read_csv(base/'resultados'/f'validacao_knn_{w}.csv'); x=d.param_classificador__n_neighbors.to_numpy(); y=d.mean_test_score.to_numpy()*100; j=y.argmax(); a.plot(x,y,marker=['o','s'][i],color=colors[i],linewidth=1.15,markersize=3,label=labels[i]); a.scatter(x[j],y[j],marker='*',s=80,color=colors[i],edgecolor='black',linewidth=.45,zorder=4)
    s=pd.read_csv(base/'resultados'/f'validacao_svm_{w}.csv'); mats.append(s.pivot(index='param_classificador__gamma',columns='param_classificador__C',values='mean_test_score')*100)
a.set(title='(a) KNN',xlabel='Número de vizinhos ($k$)',ylabel='Acurácia CV (%)',xticks=[3,7,11,15,21,31],ylim=(69.8,77.0)); a.legend(frameon=False,loc='lower right'); a.grid(alpha=.18)
norm=Normalize(vmin=50,vmax=80)
for i,mat in enumerate(mats):
    a=fig.add_subplot(gs[0,i+1]); im=a.imshow(mat.values,origin='lower',aspect='auto',cmap='viridis',norm=norm); a.set(title=f'({chr(98+i)}) SVM-RBF — {labels[i].lower()}',xlabel='$C$',ylabel='$\\gamma$',xticks=range(4),yticks=range(3)); a.set_xticklabels(['0,1','1','10','100']); a.set_yticklabels(['0,01','0,1','1']); j,k=np.unravel_index(np.argmax(mat.values),mat.shape); a.add_patch(Rectangle((k-.48,j-.48),.96,.96,fill=False,edgecolor='white',linewidth=2)); a.add_patch(Rectangle((k-.45,j-.45),.90,.90,fill=False,edgecolor='black',linewidth=.9));
    for r in range(3):
        for c in range(4):
            v=mat.iloc[r,c]; rgb=im.cmap(norm(v)); luminance=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]; a.text(c,r,f'{v:.1f}'.replace('.',','),ha='center',va='center',color='black' if luminance>.53 else 'white',fontsize=7,weight='bold' if (r,c)==(j,k) else 'normal')
    for spine in a.spines.values(): spine.set_visible(True); spine.set_linewidth(.5)
cb=fig.colorbar(im,cax=fig.add_subplot(gs[0,3]),ticks=[50,60,70,80]); cb.set_label('Acurácia CV (%)'); save(fig,'ajuste_modelos')
# Test accuracies, compared with the majority-class baseline in each dataset.
fig,ax=plt.subplots(figsize=(3.42,2.10),layout='constrained'); methods=['Maioria','Logística','KNN','SVM-RBF']; y=np.arange(4); 
for i,w in enumerate(wines):
    files=[f'previsoes_{w}.csv',f'previsoes_knn_{w}.csv',f'previsoes_svm_{w}.csv']; ds=[pd.read_csv(base/'resultados'/f) for f in files]; vals=[100*ds[0].classe_real.mean()]+[100*(d.classe_real==d.classe_prevista).mean() for d in ds]; ax.scatter(vals,y+(.14 if i else -.14),color=colors[i],marker=['o','s'][i],s=20,label=labels[i],zorder=3); 
ax.set(xlabel='Acurácia no teste (%)',yticks=y,yticklabels=methods,xlim=(50,81),xticks=[50,55,60,65,70,75,80]); ax.invert_yaxis(); ax.grid(axis='x',alpha=.2); ax.legend(frameon=False,loc='upper right'); save(fig,'acuracia_modelos')
