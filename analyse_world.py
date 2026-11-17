"""Diagnostic uniquement : aucune modification des poids ou selection de modele."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from neural_pipeline import features
from modele_mlp import SatelliteMLP
from features_ftl import H


def main():
    out=Path('experiments/world_model');out.mkdir(parents=True,exist_ok=True)
    directory=Path('validation/test')
    hours=pd.read_csv(directory/'heures_a_predire.csv').ut_ms.to_numpy()
    # Ablation a poids apparies : les trois MLP exacts, sans leur correction GRU.
    bases=[]
    for seed in [42,43,44]:
        saved=torch.load(f'models/world_model/seed_{seed}/base.pt',weights_only=True,map_location='cpu')
        xf=features(directory,hours,saved['modes'],'ftl')
        model=SatelliteMLP(len(saved['columns']),33)
        model.load_state_dict(saved['state_dict']);model.eval()
        with torch.no_grad():
            x=(torch.tensor(xf.to_numpy(dtype=np.float32))-saved['mean'])/saved['scale']
            bases.append(model(x).clamp_min(0).numpy())
    baseline=pd.DataFrame(np.mean(bases,axis=0),columns=saved['circuits']);baseline.insert(0,'ut_ms',hours)
    baseline.to_csv('validation/pred_world_without_memory.csv',index=False)
    truth=pd.read_csv('validation/verite_horaire.csv').set_index('ut_ms')
    truth=truth.reindex(hours)
    cols=truth.columns.tolist()
    names={'MLP v1':'pred_neural_v1.csv','GRU v1':'pred_gru_v1.csv',
           'GRU residuel':'pred_gru_residual.csv','Ensemble sans memoire':'pred_world_without_memory.csv',
           'Ensemble GRU':'pred_world.csv'}
    scores=[];per=[];drift=[]
    for name,file in names.items():
        p=pd.read_csv(Path('validation')/file).set_index('ut_ms').reindex(hours)[cols]
        e=(p-truth).to_numpy()**2;mask=np.isfinite(truth.to_numpy())
        scores.append(dict(model=name,rmse=float(np.sqrt(e[mask].mean())),n=int(mask.sum())))
        for c,rmse,bias in zip(cols,np.sqrt(np.nanmean(e,axis=0)),(p-truth).mean()):
            per.append(dict(model=name,circuit=c,rmse=float(rmse),bias=float(bias)))
        # 30 jours calendaires, sans supprimer les heures dont la verite manque.
        for a in range(0,len(hours),720):
            block=e[a:a+720];n=int(np.isfinite(block).sum())
            drift.append(dict(model=name,day=a/24,n=n,rmse=float(np.sqrt(np.nanmean(block))) if n else None))
    pd.DataFrame(scores).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(per).to_csv(out/'circuits.csv',index=False)
    pd.DataFrame(drift).to_csv(out/'drift.csv',index=False)
    (out/'scores.json').write_text(json.dumps(scores,indent=2),encoding='utf-8')
    print(pd.DataFrame(scores).to_string(index=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    pred=pd.read_csv('validation/pred_world.csv').set_index('ut_ms').reindex(hours)
    spread=pd.read_csv('validation/spread_world.csv').set_index('ut_ms').reindex(hours)
    dates=pd.to_datetime(hours[:336],unit='ms',utc=True)
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True,layout='constrained')
    for ax,c in zip(axes,['NPWD2551','NPWD2451','NPWD2851']):
        y=pred[c].iloc[:336].to_numpy();s=spread[c].iloc[:336].to_numpy()
        ax.fill_between(dates,np.maximum(0,y-2*s),y+2*s,color='#168aad',alpha=.2,label='Moyenne ± 2 ecarts-types (non calibre)')
        ax.plot(dates,truth[c].iloc[:336],color='#343a40',lw=1,label='Courant reel')
        ax.plot(dates,y,color='#0077b6',lw=1.2,label='Reve autonome')
        ax.set_ylabel(c+'\nCourant (unites du kit)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=3)
    fig.suptitle('14 premiers jours simules — ensemble GRU, sans recalage sur la verite')
    fig.savefig(out/'reve_realite.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained')
    df=pd.DataFrame(drift)
    for name in ['GRU v1','Ensemble sans memoire','Ensemble GRU']:
        a=df[df.model==name];ax.plot(a.day,a.rmse,marker='.',label=name)
    ax.set(xlabel='Jours depuis le debut des predictions',ylabel='RMSE horaire sur chaque bloc de 30 jours',
           title='Erreur a long terme : variations de regime et derive possibles')
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(out/'derive.png',dpi=140);plt.close(fig)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
