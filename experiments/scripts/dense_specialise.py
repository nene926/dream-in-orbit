"""Adaptation des largeurs/dropout de shelfwise, pas une reproduction complete.

Source : https://github.com/shelfwise/Mars-Express-Challenge/blob/master/nn_models_2451_2851.py
Implementation independante : PReLU remplace SReLU, cibles standardisees,
AdamW et arret precoce chronologique. Aucun poids ou jeu externe importe.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from neural_pipeline import targets, features, modes_before
from features_ftl import H


def construire(n, circuit, architecture):
    if architecture=='petit':
        largeurs,dropout=[64,64],.2
    elif circuit=='NPWD2451':
        largeurs,dropout=[64,128,128,256,256,256],.2
    else:
        largeurs,dropout=[128,128,128],.5
    couches=[]
    for largeur in largeurs:
        couches.extend([nn.Linear(n,largeur),nn.PReLU(largeur),nn.Dropout(dropout)])
        n=largeur
    sortie=nn.Linear(n,1)
    nn.init.zeros_(sortie.weight);nn.init.zeros_(sortie.bias)
    return nn.Sequential(*couches,sortie)


def apprendre(xtrain,ytrain,xval,yval,circuit,architecture,args):
    torch.manual_seed(args.seed)
    # Tout le pretraitement est ajuste sur le bloc passe uniquement.
    mediane=xtrain.median().fillna(0)
    a=xtrain.fillna(mediane).to_numpy(dtype=np.float32)
    b=xval.fillna(mediane).to_numpy(dtype=np.float32)
    moyenne=a.mean(0);ecart=a.std(0);garder=ecart>1e-6
    if not garder.any():
        raise ValueError('Aucune variable exploitable.')
    a=(a[:,garder]-moyenne[garder])/ecart[garder]
    b=(b[:,garder]-moyenne[garder])/ecart[garder]
    ym=float(np.mean(ytrain));ys=max(float(np.std(ytrain)),.01)
    xt=torch.tensor(a);xv=torch.tensor(b)
    yt=torch.tensor((ytrain-ym)/ys,dtype=torch.float32).reshape(-1,1)
    modele=construire(a.shape[1],circuit,architecture)
    optim=torch.optim.AdamW(modele.parameters(),lr=3e-4,weight_decay=1e-4)
    rng=torch.Generator().manual_seed(args.seed)

    def mesurer(x,y):
        modele.eval()
        with torch.no_grad():
            pred=(modele(x).squeeze(1).numpy()*ys+ym).clip(min=0)
        return float(np.sqrt(np.mean((pred-y)**2))),pred

    best,_=mesurer(xv,yval);best_epoch=0;stale=0
    state=copy.deepcopy(modele.state_dict());history=[]
    train_score,_=mesurer(xt,ytrain)
    history.append(dict(epoch=0,rmse_train=train_score,rmse_validation=best))
    for epoch in range(1,args.max_epochs+1):
        modele.train()
        for indices in torch.randperm(len(xt),generator=rng).split(128):
            optim.zero_grad()
            loss=(modele(xt[indices])-yt[indices]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Perte non finie.')
            loss.backward();torch.nn.utils.clip_grad_norm_(modele.parameters(),1.)
            optim.step()
        score,_=mesurer(xv,yval)
        tr,_=mesurer(xt,ytrain)
        history.append(dict(epoch=epoch,rmse_train=tr,rmse_validation=score))
        if score<best:
            best,best_epoch,stale=score,epoch,0
            state=copy.deepcopy(modele.state_dict())
        else:
            stale+=1
        if epoch==1 or epoch%10==0:
            print(f'  epoque {epoch}: train={tr:.6f}, val={score:.6f}',flush=True)
        if stale>=12:
            break
    modele.load_state_dict(state)
    score,pred=mesurer(xv,yval)
    train_score,_=mesurer(xt,ytrain)
    return dict(rmse=score,rmse_train=train_score,epoch=best_epoch,
                sse=float(np.sum((pred.astype(float)-yval)**2)),n=len(yval)),history


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train_dir',default='data/annee1')
    p.add_argument('--physics',default='data/processed/physique_train.csv')
    p.add_argument('--features',choices=['ftl','solaire'],default='solaire')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max_epochs',type=int,default=80)
    p.add_argument('--out_dir',default=None)
    args=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out=Path(args.out_dir or f'experiments/dense_specialise/{args.features}_seed_{args.seed}')
    if (out/'resultats.csv').exists():
        raise FileExistsError(f'Experience deja terminee dans {out}. Choisir --out_dir pour un nouvel essai.')
    out.mkdir(parents=True,exist_ok=True)
    y=targets(Path(args.train_dir)/'power.csv')
    physique=None
    if args.features=='solaire':
        physique=pd.read_csv(args.physics).set_index('ut_ms').sort_index()
        if physique.index.duplicated().any() or (np.diff(physique.index)!=H).any():
            raise ValueError('Grille physique dupliquee ou non reguliere.')
        cols=[c for c in physique if c.startswith('soleil_')]
        if len(cols)!=7:
            raise ValueError('Sept indicateurs solaires attendus.')
        # Historique du contexte seulement ; aucune consommation future utilisee.
        for fenetre in [2,6,12,24]:
            for c in cols:
                physique[f'{c}_moy_{fenetre}h']=physique[c].shift(1).rolling(fenetre,min_periods=1).mean()
        physique=physique.join(physique.isna().astype(float).add_suffix('_absent'))
    lignes=[]
    for fraction,stop in [(.6,.8),(.8,1.)]:
        split=int(len(y)*fraction);end=int(len(y)*stop)
        heures=y.index[:end];cutoff=int(heures[split])
        xf=features(args.train_dir,heures,modes_before(args.train_dir,cutoff),'ftl')
        if physique is not None:
            if not pd.Index(heures).isin(physique.index).all():
                raise ValueError('Heures absentes de la grille physique.')
            xf=xf.join(physique.reindex(heures))
        bloc=f'{int(fraction*100)}_{int(stop*100)}'
        for circuit in ['NPWD2451','NPWD2851']:
            valeurs=y.loc[heures,circuit].to_numpy(dtype=np.float32)
            train=(heures<cutoff)&np.isfinite(valeurs)
            val=(heures>=cutoff+169*H)&np.isfinite(valeurs)
            constante=float(np.sqrt(np.mean((valeurs[val]-valeurs[train].mean())**2)))
            for arch in ['petit','inspire_3e']:
                print(f'\n{bloc} | {circuit} | {arch} | constante={constante:.6f}',flush=True)
                score,hist=apprendre(xf.loc[train],valeurs[train],xf.loc[val],valeurs[val],circuit,arch,args)
                lignes.append(dict(bloc=bloc,circuit=circuit,architecture=arch,features=args.features,
                                   seed=args.seed,rmse_constante=constante,**score))
                pd.DataFrame(hist).to_csv(out/f'{bloc}_{circuit}_{arch}_courbe.csv',index=False)
                print(f'Retenu : {score}',flush=True)
    table=pd.DataFrame(lignes);table.to_csv(out/'resultats.csv',index=False)
    resume=table.groupby(['circuit','architecture'])[['sse','n']].sum()
    resume['rmse']=np.sqrt(resume.sse/resume.n)
    resume.to_csv(out/'classement.csv')
    (out/'protocole.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    print('\nRESULTATS DETAILLES\n'+table.to_string(index=False))
    print('\nCLASSEMENT INTERNE\n'+resume.to_string())
    print('\nAucune lecture d annee2 ; aucun remplacement du modele final.')


if __name__=='__main__':
    main()
