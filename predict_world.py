"""Moyenne de trois reves autonomes ; desaccord optionnel dans un CSV separe."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import torch
from predict_gru import predict_gru


def predict(test_dir,out,model_dir='models/world_model',uncertainty_out=None):
    directory=Path(model_dir)
    manifest=json.loads((directory/'ensemble.json').read_text())
    if not manifest['members']:
        raise ValueError('Ensemble vide.')
    frames=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i,member in enumerate(manifest['members']):
            target=Path(tmp)/f'member_{i}.csv'
            predict_gru(test_dir,target,directory/member)
            frame=pd.read_csv(target)
            if frames and (frame.columns.tolist()!=frames[0].columns.tolist() or
                           not frame.ut_ms.equals(frames[0].ut_ms)):
                raise ValueError('Membres desalignes.')
            frames.append(frame)
    cols=[c for c in frames[0] if c.startswith('NPWD')]
    predictions=np.stack([f[cols].to_numpy() for f in frames])
    result=frames[0].copy();result[cols]=predictions.mean(0)
    spread=frames[0].copy();spread[cols]=predictions.std(0)
    if manifest.get('specialists'):
        from dense_candidate import predict_specialists
        values=predict_specialists(directory,test_dir,result.ut_ms.to_numpy(),manifest['specialists'])
        for circuit,(mean,std) in values.items():
            if circuit not in cols:raise ValueError('Circuit specialiste inconnu.')
            result[circuit]=mean;spread[circuit]=std
        print('Specialistes denses : '+', '.join(values),flush=True)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(out,index=False)
    if uncertainty_out:
        Path(uncertainty_out).parent.mkdir(parents=True,exist_ok=True)
        spread.to_csv(uncertainty_out,index=False)
    print(f'Ensemble : {len(frames)} membres, {len(result)} heures.',flush=True)


def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--test_dir',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--model_dir',default='models/world_model')
    p.add_argument('--uncertainty_out')
    a=p.parse_args();torch.set_num_threads(2)
    predict(a.test_dir,a.out,a.model_dir,a.uncertainty_out)


if __name__=='__main__':
    cli()
