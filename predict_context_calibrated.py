"""Inference du MLP de recherche avec calibration sur les sept jours autorises."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features_ftl import H
from experiments.scripts.recherche_thermique_dmop import enrichir,infer
from experiments.scripts.calibration_sept_jours import calibrer


def predict_one(test_dir,out,model='models/context_calibrated/model.pt'):
    directory=Path(test_dir);ck=torch.load(model,map_location='cpu',weights_only=True)
    raw=pd.read_csv(directory/'power_init.csv')
    if raw.empty:raise ValueError('Initialisation vide')
    start=int(raw.ut_ms.min())
    if raw.ut_ms.max()>=start+168*H:raise ValueError('Initialisation invalide')
    init=raw.groupby(raw.ut_ms//H*H)[ck['targets']].mean()
    requested=pd.read_csv(directory/'heures_a_predire.csv').ut_ms.to_numpy()
    if not len(requested) or len(np.unique(requested))!=len(requested) or (requested%H!=0).any():raise ValueError('Grille demandee invalide')
    if requested.min()<((start+168*H)//H+1)*H:raise ValueError('Prediction dans initialisation')
    if not np.isfinite(init.to_numpy()).any(axis=0).all():raise ValueError('Circuit initial sans observation')
    h=np.arange(int(init.index.min()),int(requested.max())+H,H)
    x=enrichir(directory,h,ck['modes'],ck['vocab']);pr=infer(ck,x)
    ip=pr[pd.Index(h).get_indexer(init.index)];output=pr[pd.Index(h).get_indexer(requested)]
    output=calibrer(output,ip,init.to_numpy(),ck['ym'],ck['ys'],'biais_entier')
    frame=pd.DataFrame(output,columns=ck['targets']);frame.insert(0,'ut_ms',requested)
    Path(out).parent.mkdir(parents=True,exist_ok=True);frame.to_csv(out,index=False)
    return frame

def predict(test_dir,out,model='models/context_calibrated/model.pt',uncertainty_out=None):
    path=Path(model)
    if path.suffix!='.json':
        if uncertainty_out:raise ValueError('Dispersion non disponible pour un seul modele.')
        return predict_one(test_dir,out,path)
    manifest=json.loads(path.read_text());members=manifest['members']
    if not members:raise ValueError('Ensemble contexte vide')
    frames=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i,member in enumerate(members):
            frame=predict_one(test_dir,Path(tmp)/f'{i}.csv',path.parent/member)
            if frames and (list(frame)!=list(frames[0]) or not frame.ut_ms.equals(frames[0].ut_ms)):raise ValueError('Membres contexte desalignees')
            frames.append(frame)
    cols=[c for c in frames[0] if c.startswith('NPWD')]
    result=frames[0].copy();result[cols]=np.mean([f[cols].to_numpy() for f in frames],axis=0)
    Path(out).parent.mkdir(parents=True,exist_ok=True);result.to_csv(out,index=False)
    if uncertainty_out:
        spread=result.copy();spread[cols]=np.std([f[cols].to_numpy() for f in frames],axis=0)
        Path(uncertainty_out).parent.mkdir(parents=True,exist_ok=True);spread.to_csv(uncertainty_out,index=False)
    print(f'Contexte calibre : {len(frames)} membres.',flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--test_dir',required=True);p.add_argument('--out',required=True);p.add_argument('--model',default='models/context_calibrated/model.pt')
    a=p.parse_args();torch.set_num_threads(2);predict(a.test_dir,a.out,a.model)
