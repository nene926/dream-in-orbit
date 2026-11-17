import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from predict_context_calibrated import predict

class ContextEnsembleTests(unittest.TestCase):
    def test_mean_keeps_all_members_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);manifest=d/'ensemble.json'
            manifest.write_text(json.dumps({'members':['a.pt','b.pt','c.pt']}))
            values={'a.pt':1.,'b.pt':2.,'c.pt':6.}
            def fake(test_dir,out,model):
                return pd.DataFrame({'ut_ms':[7200000,3600000],'NPWD2451':[values[Path(model).name]]*2})
            with patch('predict_context_calibrated.predict_one',side_effect=fake) as mocked:
                result=predict(d,d/'result.csv',manifest)
                self.assertEqual(mocked.call_count,3)
            np.testing.assert_allclose(result.NPWD2451,[3.,3.])
            self.assertEqual(result.ut_ms.tolist(),[7200000,3600000])
            self.assertTrue((d/'result.csv').exists())
