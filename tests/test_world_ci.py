"""Le contrat du rendu : checkpoint, ordre, moyenne et dispersion de l'ensemble."""
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import numpy as np
import pandas as pd
import torch
from features_ftl import H
from neural_pipeline import features
from modele_gru_residuel import ResidualGRU


class WorldTests(unittest.TestCase):
    def test_ensemble_mean_and_spread_without_future_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);test=root/'test';test.mkdir();models=root/'models';models.mkdir()
            cols=[f'NPWD{i:04}' for i in range(33)]
            pd.DataFrame([[0,200*H,'EARTH',True]],columns=['utb_ms','ute_ms','type','flagcomms']).to_csv(test/'ftl.csv',index=False)
            raw=pd.DataFrame(np.full((168,33),.2),columns=cols);raw.insert(0,'ut_ms',np.arange(168)*H)
            raw.to_csv(test/'power_init.csv',index=False)
            requested=[175*H,169*H]
            pd.DataFrame({'ut_ms':requested}).to_csv(test/'heures_a_predire.csv',index=False)
            xf=features(test,np.arange(176)*H,['EARTH'],'ftl')
            for i in [1,2]:
                model=ResidualGRU(len(xf.columns),torch.ones(33),torch.ones(33))
                with torch.no_grad():
                    model.base.reseau[-1].weight.zero_();model.base.reseau[-1].bias.fill_(i)
                torch.save(dict(architecture='residual_gru',state_dict=model.state_dict(),
                                columns=xf.columns.tolist(),circuits=cols,modes=['EARTH'],
                                xmean=torch.zeros(len(xf.columns)),xscale=torch.ones(len(xf.columns)),
                                ymean=model.moyenne_y,yscale=model.echelle_y,hidden_size=32,amplitude=.5),
                           models/f'{i}.pt')
            (models/'ensemble.json').write_text(json.dumps(dict(members=['1.pt','2.pt'])))
            subprocess.run([sys.executable,'predict.py','--test_dir',str(test),
                            '--out',str(root/'prediction.csv'),'--model_dir',str(models),
                            '--uncertainty_out',str(root/'spread.csv')],check=True,capture_output=True,text=True)
            pred=pd.read_csv(root/'prediction.csv');spread=pd.read_csv(root/'spread.csv')
            self.assertEqual(pred.ut_ms.tolist(),requested)
            self.assertEqual(pred.shape,(2,34))
            np.testing.assert_allclose(pred[cols],1.5)
            np.testing.assert_allclose(spread[cols],.5)


if __name__=='__main__':
    unittest.main()
