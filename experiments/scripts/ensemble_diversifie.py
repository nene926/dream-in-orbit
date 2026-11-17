"""Moyenne 50/50 fixee avant evaluation : candidat precedent et MLP DMOP calibre."""
import argparse,tempfile,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from predict_world import predict as predict_world
from predict_context_calibrated import predict as predict_context


def main():
    p=argparse.ArgumentParser();p.add_argument('--test_dir',default='validation/test');p.add_argument('--world_dir',default='models/world_dense');p.add_argument('--context_model',default='models/context_calibrated/model.pt');p.add_argument('--out',default='validation/pred_diversifie.csv')
    a=p.parse_args();torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        predict_world(a.test_dir,Path(tmp)/'world.csv',a.world_dir)
        w=pd.read_csv(Path(tmp)/'world.csv');c=predict_context(a.test_dir,Path(tmp)/'context.csv',a.context_model)
    if not w.ut_ms.equals(c.ut_ms) or list(w)!=list(c):raise ValueError('Predictions desalignees')
    cols=[x for x in w if x.startswith('NPWD')];w[cols]=(w[cols]+c[cols])/2
    if not np.isfinite(w[cols].to_numpy()).all():raise ValueError('Prediction non finie')
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);w.to_csv(a.out,index=False)
    print(f'{len(w)} heures ; moyenne fixe 50/50 ; aucune verite future lue.',flush=True)

if __name__=='__main__':main()
