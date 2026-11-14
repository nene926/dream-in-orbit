"""Interface de livraison : moyenne fixe du world model et du contexte calibre."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from predict_world import predict as world_predict
from predict_context_calibrated import predict as context_predict

DEFAULT_MODEL=Path(__file__).resolve().parent/'models'/'final'


def predict(test_dir,out,model_dir=DEFAULT_MODEL,uncertainty_out=None):
    directory=Path(model_dir);manifest=json.loads((directory/'ensemble.json').read_text())
    if manifest.get('architecture')!='diversified_neural':
        return world_predict(test_dir,out,directory,uncertainty_out)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        world_predict(test_dir,tmp/'world.csv',directory/manifest['world_dir'],tmp/'world_spread.csv' if uncertainty_out else None)
        c=context_predict(test_dir,tmp/'context.csv',directory/manifest['context_manifest'],tmp/'context_spread.csv' if uncertainty_out else None)
        w=pd.read_csv(tmp/'world.csv')
        if list(w)!=list(c) or not w.ut_ms.equals(c.ut_ms):raise ValueError('Branches desalignees')
        cols=[col for col in w if col.startswith('NPWD')]
        if len(cols)!=33:raise ValueError('33 circuits attendus')
        result=w.copy();result[cols]=(w[cols]+c[cols])/2
        if not np.isfinite(result[cols].to_numpy()).all():raise ValueError('Predictions non finies')
        Path(out).parent.mkdir(parents=True,exist_ok=True);result.to_csv(out,index=False)
        if uncertainty_out:
            sw=pd.read_csv(tmp/'world_spread.csv');sc=pd.read_csv(tmp/'context_spread.csv')
            spread=result.copy();spread[cols]=.5*np.sqrt(sw[cols].to_numpy()**2+sc[cols].to_numpy()**2)
            Path(uncertainty_out).parent.mkdir(parents=True,exist_ok=True);spread.to_csv(uncertainty_out,index=False)
    print(f'Final : {len(result)} heures, 33 circuits, melange fixe 50/50.',flush=True)


def cli():
    p=argparse.ArgumentParser();p.add_argument('--test_dir',required=True);p.add_argument('--out',required=True);p.add_argument('--model_dir',default=str(DEFAULT_MODEL));p.add_argument('--uncertainty_out')
    a=p.parse_args();torch.set_num_threads(2);predict(a.test_dir,a.out,a.model_dir,a.uncertainty_out)

if __name__=='__main__':cli()
