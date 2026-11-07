"""Tests techniques synthetiques, sans mesure de performance scientifique."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from features_ftl import H, construire_ftl
from neural_pipeline import train, predict, modes_before


class NeuralContractTests(unittest.TestCase):
    def test_overlap_and_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ftl.csv'
            pd.DataFrame([
                [0, H, 'EARTH', True],
                [H//2, H, 'RADIO', False],
            ], columns=['utb_ms','ute_ms','type','flagcomms']).to_csv(path,index=False)
            x = construire_ftl(path, [0,H], ['EARTH'])
            self.assertAlmostEqual(x.loc[0,'mode_EARTH'],1)
            self.assertAlmostEqual(x.loc[0,'mode_inconnu'],.5)
            self.assertAlmostEqual(x.loc[0,'comms_conflit'],.5)
            self.assertAlmostEqual(x.loc[1,'sans_couverture'],1)

    def test_training_prediction_and_official_evaluator(self):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); raw=root/'train'; raw.mkdir()
            out=root/'output'; test=root/'test'; test.mkdir()
            hours=np.arange(120,dtype=np.int64)*H
            power=pd.DataFrame({'ut_ms':hours})
            circuits=[f'NPWD{i:04}' for i in range(33)]
            for i,c in enumerate(circuits):
                power[c]=.1+i*.001+.02*np.sin(np.arange(120)/5)
            power.loc[3,circuits[0]]=np.nan
            power.to_csv(raw/'power.csv',index=False)
            pd.DataFrame([[0,96*H,'EARTH',True],[96*H,120*H,'NEW',False]],
                         columns=['utb_ms','ute_ms','type','flagcomms']).to_csv(raw/'ftl.csv',index=False)
            self.assertEqual(modes_before(raw,96*H),['EARTH'])
            with contextlib.redirect_stdout(io.StringIO()):
                train(argparse.Namespace(train_dir=str(raw),out_dir=str(out),
                                         contexts=['ftl'],seed=42,max_epochs=2))
            ckpt=torch.load(out/'model.pt',weights_only=True,map_location='cpu')
            self.assertEqual(ckpt['circuits'],circuits)
            self.assertEqual(len(ckpt['columns']),7)  # 2 modes + inconnu + 4 couvertures
            self.assertTrue(torch.isfinite(ckpt['mean']).all())
            report=json.loads((out/'selection.json').read_text())
            self.assertEqual(report['cutoff_ut_ms'],96*H)
            # Test_dir ne contient aucune consommation reelle.
            (test/'ftl.csv').write_bytes((raw/'ftl.csv').read_bytes())
            requested=[110*H,100*H,105*H]
            pd.DataFrame({'ut_ms':requested}).to_csv(test/'heures_a_predire.csv',index=False)
            prediction=root/'prediction.csv'
            predict(test,prediction,out/'model.pt')
            p=pd.read_csv(prediction)
            self.assertEqual(p.ut_ms.tolist(),requested)
            self.assertEqual(p.columns.tolist(),['ut_ms']+circuits)
            self.assertTrue(np.isfinite(p.to_numpy()).all())
            # Deuxieme prediction identique, avec le meme checkpoint.
            predict(test,root/'repeat.csv',out/'model.pt')
            pd.testing.assert_frame_equal(p,pd.read_csv(root/'repeat.csv'))
            truth=root/'truth.csv'
            power[power.ut_ms.isin(requested)].to_csv(truth,index=False)
            result=subprocess.run([sys.executable,'evaluate.py','--pred',str(prediction),
                                   '--verite',str(truth),'--heures',str(test/'heures_a_predire.csv')],
                                   capture_output=True,text=True,check=True)
            self.assertIn('99 valeurs',result.stdout)
            pd.DataFrame({'ut_ms':[0,0]}).to_csv(test/'heures_a_predire.csv',index=False)
            with self.assertRaises(ValueError):
                predict(test,root/'invalid.csv',out/'model.pt')


if __name__=='__main__':
    unittest.main()
