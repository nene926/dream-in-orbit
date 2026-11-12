"""Refit du MLP de contexte aux parametres fixes retenus sur annee1."""
import argparse
from pathlib import Path
import torch
import numpy as np
from neural_pipeline import targets,modes_before
from features_ftl import H
from experiments.scripts.recherche_thermique_dmop import vocabulaire,enrichir,fit


def train(train_dir,out):
    if Path(out).exists():raise FileExistsError(out)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    y=targets(Path(train_dir)/'power.csv');cutoff=int(y.index.max())+H
    modes=modes_before(train_dir,cutoff);vocab=vocabulaire(train_dir,cutoff)
    x=enrichir(train_dir,y.index,modes,vocab)
    ck,_,_=fit(x,y.to_numpy(np.float32),42,30)
    ck.update(modes=modes,vocab=vocab,targets=list(y.columns))
    Path(out).parent.mkdir(parents=True,exist_ok=True);torch.save(ck,out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train_dir',default='data/annee1');p.add_argument('--out',default='models/context_calibrated/model.pt');a=p.parse_args();train(a.train_dir,a.out)
