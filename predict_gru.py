"""Simulation horaire autonome depuis power_init et le planning fourni."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features_ftl import H
from modele_gru import SatelliteGRU, reve
from neural_pipeline import features


def predict_gru(test_dir,out,checkpoint):
    directory=Path(test_dir)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    requested=pd.read_csv(directory/'heures_a_predire.csv')['ut_ms'].to_numpy()
    if not len(requested) or len(np.unique(requested))!=len(requested) or (requested%H!=0).any():
        raise ValueError('Heures demandees vides, dupliquees ou non horaires.')
    raw=pd.read_csv(directory/'power_init.csv')
    if raw.empty or not np.isfinite(raw.ut_ms.to_numpy()).all():
        raise ValueError('Initialisation vide ou dates invalides.')
    # Le fichier doit exclusivement contenir les sept premiers jours autorises.
    debut=int(raw.ut_ms.min())
    if raw.ut_ms.max() >= debut+168*H:
        raise ValueError('Initialisation depassant les sept jours autorises.')
    if requested.min() < ((debut+168*H)//H+1)*H:
        raise ValueError('Prediction demandee avant la fin de l initialisation officielle.')
    raw.ut_ms=(raw.ut_ms//H)*H
    initial=raw.groupby('ut_ms')[saved['circuits']].mean().sort_index()
    hours=np.arange(int(initial.index.min()),int(requested.max())+H,H,dtype=np.int64)
    init_hours=np.arange(hours[0],int(initial.index.max())+H,H,dtype=np.int64)
    init=initial.reindex(init_hours).to_numpy(dtype=np.float32)
    if not np.isfinite(init).any(axis=0).all():
        raise ValueError('Circuit sans observation initiale.')
    xf=features(directory,hours,saved['modes'],'ftl')
    if xf.columns.tolist()!=saved['columns']:
        raise ValueError('Schema d entrees incompatible.')
    x=torch.tensor(xf.to_numpy(dtype=np.float32))
    x=(x-saved['xmean'])/saved['xscale']
    if saved.get('architecture') == 'residual_gru':
        from modele_gru_residuel import ResidualGRU
        model=ResidualGRU(len(saved['columns']),saved['ymean'],saved['yscale'],
                          saved['hidden_size'],saved['amplitude'])
    else:
        model=SatelliteGRU(len(saved['columns']),saved['ymean'],saved['yscale'],saved['hidden_size'])
    model.load_state_dict(saved['state_dict'])
    output=reve(model,x,torch.tensor(init)).numpy()
    positions=((requested-hours[0])//H).astype(np.int64)
    pred=output[positions]
    if not np.isfinite(pred).all():
        raise ValueError('Simulation non finie.')
    result=pd.DataFrame(pred,columns=saved['circuits'])
    result.insert(0,'ut_ms',requested)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(out,index=False)
    print(f'{len(result)} heures simulees ; minimum={pred.min():.8f}')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test_dir',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--model',default='experiments/gru_v1/model.pt')
    a=p.parse_args()
    torch.set_num_threads(2)
    predict_gru(a.test_dir,a.out,a.model)
