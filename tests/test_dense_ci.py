import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dense_candidate import physique, inputs, predict_specialists
from experiments.scripts.dense_specialise import construire
from features_ftl import H

class DenseTests(unittest.TestCase):
    def test_solar_history_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            pd.DataFrame({'ut_ms':np.arange(0,3*H,60000),'sa':0.,'sx':0.,'sy':90.,'sz':90.}).to_csv(d/'saaf.csv',index=False)
            pd.DataFrame({'ut_ms':[0],'solarconstantmars':[500.]}).to_csv(d/'ltdata.csv',index=False)
            pd.DataFrame({'utb_ms':[0],'ute_ms':[3*H],'type':['EARTH'],'flagcomms':[False]}).to_csv(d/'ftl.csv',index=False)
            p=physique(d)
            self.assertAlmostEqual(p.loc[H,'soleil_x_plus_brut'],500.)
            self.assertAlmostEqual(p.loc[H,'soleil_x_plus_brut_moy_2h'],500.)
            self.assertEqual(p.loc[0,'soleil_x_plus_brut_moy_2h_absent'],1.)
            hours=np.array([2*H,H]);x=inputs(d,hours,['EARTH'])
            model=construire(len(x.columns),'NPWD2451','inspire_3e')
            ck=dict(state=model.state_dict(),columns=list(x),median=[0.]*len(x.columns),mean=[0.]*len(x.columns),scale=[1.]*len(x.columns),keep=[True]*len(x.columns),ym=.25,ys=1.,modes=['EARTH'],circuit='NPWD2451')
            torch.save(ck,d/'test.pt')
            mean,std=predict_specialists(d,d,hours,{'NPWD2451':['test.pt']})['NPWD2451']
            np.testing.assert_allclose(mean,[.25,.25]);np.testing.assert_allclose(std,0.)
