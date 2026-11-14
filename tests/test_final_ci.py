import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from predict_final import predict

class FinalTests(unittest.TestCase):
    def test_mean_and_cross_product_spread(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'ensemble.json').write_text(json.dumps({'architecture':'diversified_neural','world_dir':'world','context_manifest':'context/ensemble.json'}))
            cols=[f'NPWD{i:04}' for i in range(33)]
            def frame(value):
                f=pd.DataFrame(np.full((2,33),value),columns=cols);f.insert(0,'ut_ms',[7200000,3600000]);return f
            def world(test_dir,out,model_dir,uncertainty_out):
                frame(2.).to_csv(out,index=False);frame(.4).to_csv(uncertainty_out,index=False)
            def context(test_dir,out,model,uncertainty_out):
                f=frame(4.);f.to_csv(out,index=False);frame(.3).to_csv(uncertainty_out,index=False);return f
            with patch('predict_final.world_predict',side_effect=world),patch('predict_final.context_predict',side_effect=context):
                predict(root,root/'pred.csv',root,root/'spread.csv')
            p=pd.read_csv(root/'pred.csv');s=pd.read_csv(root/'spread.csv')
            self.assertEqual(p.ut_ms.tolist(),[7200000,3600000]);np.testing.assert_allclose(p[cols],3.);np.testing.assert_allclose(s[cols],.25)
