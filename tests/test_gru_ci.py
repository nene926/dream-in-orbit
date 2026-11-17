"""Contrats du reve autonome : les fixtures ne servent pas au modele scientifique."""
import argparse
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from modele_gru import SatelliteGRU, reve
from train_gru import main
from predict_gru import predict_gru
from features_ftl import H


class GRUTests(unittest.TestCase):
    def test_recycling_and_causality(self):
        torch.manual_seed(42)
        model=SatelliteGRU(2,[.2,.3],[.1,.1],hidden_size=4)
        with torch.no_grad():
            model.output.weight.normal_(0,.1)
        x=torch.randn(10,2)
        init=torch.tensor([[.1,.2],[.3,float('nan')],[.4,.5]])
        previous=[]
        handle=model.register_forward_pre_hook(lambda module,args:previous.append(args[1].clone()))
        p=reve(model,x,init)
        handle.remove()
        # t=3 utilise encore le dernier courant observe ; t=4 recycle la prediction t=3.
        torch.testing.assert_close(previous[3],init[2:3])
        torch.testing.assert_close(previous[4],p[3:4])
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue((p>=0).all())
        altered=x.clone();altered[6:]+=100
        p2=reve(model,altered,init)
        torch.testing.assert_close(p[:6],p2[:6],rtol=0,atol=0)
        # L'initialisation doit avoir un effet sur le parcours.
        changed=init.clone();changed[2]+=1
        self.assertFalse(torch.allclose(p[3],reve(model,x,changed)[3]))

    def test_end_to_end_with_missing_hour(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/'raw';raw.mkdir();out=root/'out';test=root/'test';test.mkdir()
            hours=np.arange(1000,dtype=np.int64)*H
            circuits=[f'NPWD{i:04}' for i in range(33)]
            power=pd.DataFrame({'ut_ms':hours})
            for i,c in enumerate(circuits):
                power[c]=.1+.001*i+.02*np.sin(np.arange(1000)/20)
            power=power.drop(index=200)  # heure absente a simuler sans comprimer le temps
            power.to_csv(raw/'power.csv',index=False)
            ftl=pd.DataFrame([[0,1000*H,'EARTH',True]],columns=['utb_ms','ute_ms','type','flagcomms'])
            ftl.to_csv(raw/'ftl.csv',index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                main(argparse.Namespace(train_dir=str(raw),out_dir=str(out),seed=42,max_epochs=1))
            ftl.to_csv(test/'ftl.csv',index=False)
            power.loc[power.ut_ms<168*H].to_csv(test/'power_init.csv',index=False)
            requested=[205*H,169*H,201*H]
            pd.DataFrame({'ut_ms':requested}).to_csv(test/'heures_a_predire.csv',index=False)
            predict_gru(test,root/'pred.csv',out/'model.pt')
            p=pd.read_csv(root/'pred.csv')
            self.assertEqual(p.ut_ms.tolist(),requested)
            self.assertEqual(p.shape,(3,34))
            self.assertTrue(np.isfinite(p.to_numpy()).all())
            self.assertTrue((p[circuits].to_numpy()>=0).all())
            truth=power.loc[power.ut_ms.isin(requested)]
            truth.to_csv(root/'truth.csv',index=False)
            result=subprocess.run([sys.executable,'evaluate.py','--pred',str(root/'pred.csv'),
                                   '--verite',str(root/'truth.csv'),'--heures',str(test/'heures_a_predire.csv')],
                                   check=True,capture_output=True,text=True)
            self.assertIn('99 valeurs',result.stdout)
            # Ajouter une fausse verite future ne doit avoir aucun effet : ce fichier n'est pas lu.
            pd.DataFrame({'ut_ms':[169*H],**{c:[999.] for c in circuits}}).to_csv(test/'power.csv',index=False)
            predict_gru(test,root/'pred2.csv',out/'model.pt')
            pd.testing.assert_frame_equal(p,pd.read_csv(root/'pred2.csv'))
            # Refuser explicitement une initialisation debordant les sept jours.
            power.loc[power.ut_ms<=168*H].to_csv(test/'power_init.csv',index=False)
            with self.assertRaises(ValueError):
                predict_gru(test,root/'bad.csv',out/'model.pt')


if __name__=='__main__':
    unittest.main()
