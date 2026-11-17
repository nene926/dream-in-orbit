"""Refit fixe des specialistes solaires ; aucune selection sur annee2."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features_ftl import H
from neural_pipeline import targets, features, modes_before
from experiments.scripts.dense_specialise import construire


def physique(directory):
    s=pd.read_csv(Path(directory)/'saaf.csv').sort_values('ut_ms')
    lt=pd.read_csv(Path(directory)/'ltdata.csv')
    if s.ut_ms.duplicated().any() or lt.ut_ms.duplicated().any():
        raise ValueError('Dates dupliquees dans le contexte.')
    start=int(s.ut_ms.min())//H*H;stop=(int(s.ut_ms.max())//H+1)*H
    grid=pd.DataFrame({'ut_ms':np.arange(start+30000,stop,60000,dtype=np.int64)})
    z=pd.merge_asof(grid,s.rename(columns={'ut_ms':'observation'}),left_on='ut_ms',right_on='observation',direction='backward',tolerance=120000)
    daily=lt.set_index(lt.ut_ms//(24*H)*(24*H)).solarconstantmars
    solar=z.ut_ms.floordiv(24*H).mul(24*H).map(daily)
    f=pd.DataFrame({'ut_ms':z.ut_ms//H*H})
    f['soleil_panneaux_brut']=solar*np.maximum(0,np.cos(np.deg2rad(z.sa)))
    for axis in 'xyz':
        c=np.cos(np.deg2rad(z['s'+axis]))
        for sign,factor in [('plus',1),('moins',-1)]:
            f[f'soleil_{axis}_{sign}_brut']=solar*np.maximum(0,factor*c)
    f['intensite_solaire']=solar
    f['couverture_saaf']=z[['sa','sx','sy','sz']].notna().all(axis=1).astype(float)
    f=f.groupby('ut_ms').mean()
    cols=[c for c in f if c.startswith('soleil_')]
    for window in [2,6,12,24]:
        for c in cols:
            f[f'{c}_moy_{window}h']=f[c].shift(1).rolling(window,min_periods=1).mean()
    return f.join(f.isna().astype(float).add_suffix('_absent'))


def inputs(directory,hours,modes):
    p=physique(directory)
    if not pd.Index(hours).isin(p.index).all():
        raise ValueError('Contexte solaire hors couverture temporelle.')
    return features(directory,hours,modes,'ftl').join(p.reindex(hours))


def refit(train_dir,base_dir,out_dir):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out=Path(out_dir)
    if out.exists():
        raise FileExistsError('Choisir un dossier candidat inexistant pour conserver les poids precedents.')
    base=Path(base_dir);manifest=json.loads((base/'ensemble.json').read_text())
    y=targets(Path(train_dir)/'power.csv')
    modes=modes_before(train_dir,int(y.index.max())+H)
    print('Preparation du contexte solaire...',flush=True)
    x=inputs(train_dir,y.index,modes)
    shutil.copytree(base,out)
    specialists={}
    for circuit,epochs in [('NPWD2451',13),('NPWD2851',21)]:
        mask=np.isfinite(y[circuit].to_numpy())
        a=x.loc[mask];v=y.loc[mask,circuit].to_numpy(dtype=np.float32)
        median=a.median().fillna(0);a=a.fillna(median).to_numpy(dtype=np.float32)
        mean=a.mean(0);scale=a.std(0);keep=scale>1e-6
        if not keep.any() or not np.isfinite(a).all():
            raise ValueError('Entrees non exploitables.')
        xt=torch.tensor((a[:,keep]-mean[keep])/scale[keep])
        ym=float(v.mean());ys=max(float(v.std()),.01)
        yt=torch.tensor((v-ym)/ys).reshape(-1,1)
        specialists[circuit]=[]
        for seed in [42,43,44]:
            torch.manual_seed(seed)
            model=construire(int(keep.sum()),circuit,'inspire_3e')
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
            rng=torch.Generator().manual_seed(seed)
            for epoch in range(1,epochs+1):
                model.train()
                for idx in torch.randperm(len(xt),generator=rng).split(128):
                    opt.zero_grad();loss=(model(xt[idx])-yt[idx]).square().mean()
                    if not torch.isfinite(loss):raise ValueError('Perte non finie.')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                print(f'{circuit} graine {seed} epoque {epoch}/{epochs}',flush=True)
            name=f'dense_{circuit}_{seed}.pt'
            torch.save(dict(state=model.state_dict(),columns=list(x),median=median.tolist(),mean=mean.tolist(),scale=scale.tolist(),keep=keep.tolist(),ym=ym,ys=ys,modes=modes,circuit=circuit,seed=seed,epochs=epochs),out/name)
            specialists[circuit].append(name)
    manifest['specialists']=specialists
    manifest['dense_protocol']='Architecture inspire_3e ; 2451:13 epoques, 2851:21 ; graines 42/43/44 ; pas de selection annee2.'
    (out/'ensemble.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Candidat sauvegarde : {out}',flush=True)


def predict_specialists(directory,test_dir,hours,mapping):
    result={};cache={}
    for circuit,paths in mapping.items():
        predictions=[]
        for path in paths:
            ck=torch.load(Path(directory)/path,map_location='cpu',weights_only=True)
            if ck['circuit']!=circuit:raise ValueError('Circuit du checkpoint incorrect.')
            key=tuple(ck['modes'])
            if key not in cache:cache[key]=inputs(test_dir,hours,ck['modes'])
            x=cache[key].reindex(columns=ck['columns'])
            a=x.fillna(pd.Series(ck['median'],index=ck['columns'])).to_numpy(dtype=np.float32)
            keep=np.array(ck['keep'],dtype=bool)
            a=(a[:,keep]-np.array(ck['mean'],dtype=np.float32)[keep])/np.array(ck['scale'],dtype=np.float32)[keep]
            if not np.isfinite(a).all():raise ValueError('Entrees non finies.')
            model=construire(int(keep.sum()),circuit,'inspire_3e');model.load_state_dict(ck['state']);model.eval()
            with torch.no_grad():p=(model(torch.tensor(a)).squeeze(1).numpy()*ck['ys']+ck['ym']).clip(min=0)
            if not np.isfinite(p).all():raise ValueError('Predictions non finies.')
            predictions.append(p)
        result[circuit]=(np.mean(predictions,axis=0),np.std(predictions,axis=0))
    return result


def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--train_dir',default='data/annee1');p.add_argument('--base_dir',default='models/world_model');p.add_argument('--out_dir',default='models/world_dense')
    a=p.parse_args();refit(a.train_dir,a.base_dir,a.out_dir)

if __name__=='__main__':cli()
