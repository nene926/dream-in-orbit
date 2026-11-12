"""Essai fixe de regression neuronale du contexte, sans consommation future.
Sources et limites : experiments/RECHERCHE_THERMIQUE.md.
Ne remplace pas le world model ; ce reseau est un candidat composant.
"""
import argparse, copy, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from dense_candidate import inputs
from neural_pipeline import targets, modes_before
from features_ftl import H


def vocabulaire(directory,cutoff):
    d=pd.read_csv(Path(directory)/'dmop.csv')
    counts=d.loc[d.ut_ms<cutoff,'subsystem'].value_counts()
    return sorted(counts[counts>=10].head(128).index.tolist())


def enrichir(directory,hours,modes,vocab):
    hours=np.asarray(hours,dtype=np.int64)
    x=inputs(directory,hours,modes)
    d=pd.read_csv(Path(directory)/'dmop.csv').sort_values('ut_ms')
    extra={}
    # Le planning de l'heure cible est connu. Aucune cible n'est utilisee ici.
    for command in vocab:
        t=d.loc[d.subsystem==command,'ut_ms'].to_numpy()
        idx=np.searchsorted(t,hours+H,side='left')-1
        age=np.where(idx>=0,(hours+H-t[np.maximum(idx,0)])/H,720.) if len(t) else np.full(len(hours),720.)
        extra['age_'+command]=np.log1p(np.clip(age,0,720))
        extra['count_'+command]=np.log1p(np.searchsorted(t,hours+H,side='left')-np.searchsorted(t,hours,side='left'))
    # Etat de la derniere commande par sous-systeme, echantillonne a la demi-heure.
    for prefix in sorted(set(c[:4] for c in vocab)):
        subset=d.loc[d.subsystem.str.startswith(prefix)]
        t=subset.ut_ms.to_numpy();commands=subset.subsystem.to_numpy()
        idx=np.searchsorted(t,hours+H//2,side='right')-1
        active=np.where(idx>=0,commands[np.maximum(idx,0)],'') if len(t) else np.full(len(hours),'')
        for c in vocab:
            if c.startswith(prefix):extra['last_'+c]=(active==c).astype(float)
    e=pd.read_csv(Path(directory)/'evtf.csv').sort_values('ut_ms')
    for kind in ['MAR_UMBRA','MAR_PENUMBRA']:
        z=e[e.description.isin([kind+'_START',kind+'_END'])]
        times=z.ut_ms.to_numpy();states=z.description.str.endswith('_START').to_numpy()
        samples=(hours[:,None]+np.arange(30_000,H,60_000)[None,:]).ravel()
        idx=np.searchsorted(times,samples,side='right')-1
        # Avant le premier evenement, l'etat est infere du type du premier bord.
        initial=bool(len(states) and not states[0])
        status=np.where(idx>=0,states[np.maximum(idx,0)],initial) if len(times) else np.zeros(len(samples),bool)
        extra[kind]=status.reshape(len(hours),60).mean(1)
    x=x.join(pd.DataFrame(extra,index=hours))
    # Approximation horaire du flux corrige de l'ombre, pas une integration minute exacte.
    for c in [c for c in x if c.startswith('soleil_') and c.endswith('_brut')]:
        x[c+'_ombre']=x[c]*(1-x.MAR_UMBRA)
    temporal=['MAR_UMBRA','MAR_PENUMBRA']+[c for c in x if c.endswith('_ombre')]
    # Reconstruction reguliere pour des fenetres en heures, meme avec cibles absentes.
    grid=np.arange(hours.min(),hours.max()+H,H)
    for c in temporal:
        s=x[c].reindex(grid)
        for w in [6,24,72]:
            x[f'{c}_passe_{w}h']=s.shift(1).rolling(w,min_periods=1).mean().reindex(hours)
    return x


def modele(n,k):
    m=nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,k))
    nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    return m


def fit(x,y,seed,epochs,xval=None,yval=None):
    torch.manual_seed(seed)
    med=x.median().fillna(0);a=x.fillna(med).to_numpy(dtype=np.float32)
    mean=a.mean(0);scale=a.std(0);keep=scale>1e-6
    a=np.clip((a[:,keep]-mean[keep])/scale[keep],-20,20)
    ym=np.nanmean(y,axis=0);ys=np.maximum(np.nanstd(y,axis=0),.01)
    xt=torch.tensor(a);yt=torch.tensor(np.nan_to_num(y),dtype=torch.float32);mask=torch.tensor(np.isfinite(y))
    mu=torch.tensor(ym);sd=torch.tensor(ys)
    m=modele(a.shape[1],y.shape[1]);opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.001)
    rng=torch.Generator().manual_seed(seed)
    xv=None
    if xval is not None:
        b=xval.fillna(med).to_numpy(dtype=np.float32)
        xv=torch.tensor(np.clip((b[:,keep]-mean[keep])/scale[keep],-20,20))
    def pred(xx):
        m.eval()
        with torch.no_grad():return np.maximum(0,(m(xx)*sd+mu).numpy())
    history=[];best=float('inf');state=None;chosen=epochs;stale=0
    for epoch in range(epochs+1):
        if epoch:
            m.train()
            for idx in torch.randperm(len(xt),generator=rng).split(256):
                opt.zero_grad();pr=m(xt[idx])*sd+mu
                loss=(pr-yt[idx]).square()[mask[idx]].mean()
                loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        train=float(np.sqrt(np.nanmean((pred(xt)-y)**2)))
        score=float(np.sqrt(np.nanmean((pred(xv)-yval)**2))) if xv is not None else None
        history.append({'epoch':epoch,'train':train,'validation':score})
        if epoch%10==0:print(history[-1],flush=True)
        if score is not None:
            if score<best:
                best=score;chosen=epoch;state=copy.deepcopy(m.state_dict());stale=0
            else:stale+=1
            if stale>=12:break
    if state is not None:m.load_state_dict(state)
    checkpoint=dict(state=m.state_dict(),columns=list(x),median=med.tolist(),mean=mean.tolist(),scale=scale.tolist(),keep=keep.tolist(),ym=ym.tolist(),ys=ys.tolist(),seed=seed,epochs=chosen)
    return checkpoint,history,pred(xv) if xv is not None else None


def infer(ck,x):
    a=x.reindex(columns=ck['columns']).fillna(pd.Series(ck['median'],index=ck['columns'])).to_numpy(dtype=np.float32)
    keep=np.array(ck['keep'],dtype=bool)
    a=np.clip((a[:,keep]-np.array(ck['mean'],np.float32)[keep])/np.array(ck['scale'],np.float32)[keep],-20,20)
    m=modele(int(keep.sum()),len(ck['ym']));m.load_state_dict(ck['state']);m.eval()
    with torch.no_grad():p=m(torch.tensor(a)).numpy()*np.array(ck['ys'])+np.array(ck['ym'])
    if not np.isfinite(p).all():raise ValueError('Prediction non finie')
    return p.clip(min=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--train_dir',default='data/annee1');p.add_argument('--out_dir',default='experiments/recherche_thermique_dmop');p.add_argument('--test_dir',default='validation/test');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();out=Path(a.out_dir)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    y=targets(Path(a.train_dir)/'power.csv');rows=[];chosen=[]
    for f,end in [(.6,.8),(.8,1.)]:
        h=y.index[:int(len(y)*end)];cut=int(y.index[int(len(y)*f)])
        modes=modes_before(a.train_dir,cut);v=vocabulaire(a.train_dir,cut)
        print(f'Construction bloc {f}, commandes={len(v)}',flush=True)
        x=enrichir(a.train_dir,h,modes,v);tr=h<cut;va=h>=cut+169*H
        ck,hist,pr=fit(x.loc[tr],y.loc[h[tr]].to_numpy(np.float32),a.seed,60,x.loc[va],y.loc[h[va]].to_numpy(np.float32))
        truth=y.loc[h[va]].to_numpy();err=(pr-truth)**2
        row=dict(bloc=f,epoch=ck['epochs'],rmse=float(np.sqrt(np.nanmean(err))),sse=float(np.nansum(err)),n=int(np.isfinite(err).sum()))
        rows.append(row);chosen.append(ck['epochs']);print('BLOC',row,flush=True)
        pd.DataFrame(hist).to_csv(out/f'history_{f}.csv',index=False)
        pd.DataFrame({'circuit':y.columns,'rmse':np.sqrt(np.nanmean(err,axis=0))}).to_csv(out/f'circuits_{f}.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'interne.csv',index=False)
    # Regle fixee avant annee2 : nombre d'epoques du bloc interne le plus recent.
    cutoff=int(y.index.max())+H;modes=modes_before(a.train_dir,cutoff);v=vocabulaire(a.train_dir,cutoff)
    x=enrichir(a.train_dir,y.index,modes,v)
    ck,hist,_=fit(x,y.to_numpy(np.float32),a.seed,chosen[-1]);ck.update(modes=modes,vocab=v,targets=list(y.columns))
    torch.save(ck,out/'model.pt')
    hours=pd.read_csv(Path(a.test_dir)/'heures_a_predire.csv').ut_ms.to_numpy()
    x=enrichir(a.test_dir,hours,modes,v);pr=infer(ck,x)
    frame=pd.DataFrame(pr,columns=y.columns);frame.insert(0,'ut_ms',hours);frame.to_csv(out/'pred.csv',index=False)
    (out/'protocole.json').write_text(json.dumps(vars(a)|{'selected_epochs':chosen[-1],'internal':rows,'baseline_external':.099301,'target_30pct':.0695107},indent=2))
    print('Prediction terminee ; aucun changement au modele final.',flush=True)

if __name__=='__main__':main()
