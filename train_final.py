"""Reentrainement complet aux hyperparametres figes, sans lire annee2."""
import argparse,json,tempfile
from pathlib import Path
import torch
from experience_gru_residuel import refit as refit_gru
from dense_candidate import refit as refit_dense
from train_context_ensemble import train as train_context


def train(train_dir,out_dir):
    out=Path(out_dir)
    if out.exists():raise FileExistsError(f'{out} existe ; utiliser un nouveau dossier.')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    # Selection interne deja effectuee : MLP 5 epoques, GRU 3, horizon 168 h.
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)/'base';base.mkdir()
        for seed in [42,43,44]:refit_gru(train_dir,base/f'seed_{seed}',seed,5,3,168)
        (base/'ensemble.json').write_text(json.dumps({'members':[f'seed_{s}/model.pt' for s in [42,43,44]],'seeds':[42,43,44],'selection':{'base_epoch':5,'residual_epoch':3,'horizon':168,'rule':'parametres figes de la selection annee1'}}))
        out.mkdir(parents=True)
        refit_dense(train_dir,base,out/'world')
    train_context(train_dir,out/'context')
    (out/'ensemble.json').write_text(json.dumps({'architecture':'diversified_neural','world_dir':'world','context_manifest':'context/ensemble.json','weights':[.5,.5],'seeds':[42,43,44],'uncertainty':'Ecart-type des 9 combinaisons croisees, non calibre.'},indent=2))
    print(f'Reentrainement complet termine : {out}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train_dir',default='data/annee1');p.add_argument('--out_dir',default='models/final_retrained');a=p.parse_args();train(a.train_dir,a.out_dir)
