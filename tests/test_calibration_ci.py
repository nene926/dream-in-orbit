import unittest
import numpy as np
from experiments.scripts.calibration_sept_jours import calibrer

class CalibrationTests(unittest.TestCase):
    def test_initial_observations_only_and_nonnegative(self):
        future=np.array([[.4,.2],[.8,.1]])
        pred=np.array([[.5,.2],[.5,.2]])
        obs=np.array([[.2,np.nan],[.2,np.nan]])
        out=calibrer(future,pred,obs,[0.,0.],[1.,1.],'biais_entier')
        np.testing.assert_allclose(out,[[.1,.2],[.5,.1]])
        np.testing.assert_allclose(future,[[.4,.2],[.8,.1]])
        zero=calibrer(np.zeros((2,2)),pred,obs,[0.,0.],[1.,1.],'biais_entier')
        self.assertTrue((zero>=0).all())
    def test_affine_prior_preserves_correct_predictions(self):
        init=np.array([[.2],[.6],[.4]])
        out=calibrer(init,init,init,[.3],[.1],'affine_reg')
        np.testing.assert_allclose(out,init)
