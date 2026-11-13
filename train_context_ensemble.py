"""Trois graines fixes du MLP de contexte : aucun choix sur la validation externe."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import torch
from neural_pipeline import targets,modes_before
from features_ftl import H
from experiments.scripts.recherche_thermique_dmop import vocabulaire,enrichir,fit


def train(train_dir,out_dir,reuse_seed42=None):
    out=Path(out_dir)
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    y=targets(Path(train_dir)/'power.csv');cut=int(y.index.max())+H
    modes=modes_before(train_dir,cut);vocab=vocabulaire(train_dir,cut)
    print('Construction des entrees communes...',flush=True)
    x=enrichir(train_dir,y.index,modes,vocab);out.mkdir(parents=True)
    for seed in [42,43,44]:
        name=f'seed_{seed}.pt'
        if seed==42 and reuse_seed42:
            ck=torch.load(reuse_seed42,map_location='cpu',weights_only=True)
            if ck['seed']!=42 or ck['epochs']!=30 or ck['modes']!=modes or ck['vocab']!=vocab or ck['columns']!=list(x) or ck['targets']!=list(y):raise ValueError('Reference incompatible')
            shutil.copy2(reuse_seed42,out/name)
            print('Graine 42 reutilisee explicitement.',flush=True)
            continue
        print(f'Entrainement graine {seed}',flush=True)
        ck,hist,_=fit(x,y.to_numpy(np.float32),seed,30)
        ck.update(modes=modes,vocab=vocab,targets=list(y.columns));torch.save(ck,out/name)
    (out/'ensemble.json').write_text(json.dumps({'members':[f'seed_{s}.pt' for s in [42,43,44]],'seeds':[42,43,44],'epochs':30,'calibration':'biais_entier_par_membre','aggregation':'moyenne uniforme, aucune selection de graine'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train_dir',default='data/annee1');p.add_argument('--out_dir',default='models/context_ensemble');p.add_argument('--reuse_seed42');a=p.parse_args();train(a.train_dir,a.out_dir,a.reuse_seed42)
