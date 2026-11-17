"""Verification des garanties ajoutees au modele recurrent."""
import unittest
import torch
from modele_gru_residuel import ResidualGRU
from modele_gru import reve


class ResidualTests(unittest.TestCase):
    def test_bounded_correction_and_frozen_reference(self):
        torch.manual_seed(42)
        model = ResidualGRU(2, [.2,.3], [.1,.2], hidden_size=4)
        x = torch.randn(12,2)
        init = torch.tensor([[.1,.2],[.3,.4]])
        with torch.no_grad():
            reference = model.base(x).clamp_min(0)
        torch.testing.assert_close(reve(model,x,init),reference, atol=1e-7, rtol=1e-6)
        before = {k:v.clone() for k,v in model.base.state_dict().items()}
        optimizer = torch.optim.AdamW(model.parameters(),lr=.1)
        p,_=model(x[:2],init)
        (p-2).square().mean().backward(); optimizer.step()
        for k,v in model.base.state_dict().items():
            torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        # Meme une correction saturee respecte l'amplitude, et reste positive.
        with torch.no_grad():
            model.output.weight.fill_(1000)
            model.output.bias.fill_(1000)
        prediction = reve(model,x,init)
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertTrue((prediction>=0).all())
        self.assertTrue(((prediction-reference).abs()<=.5*model.echelle_y+1e-6).all())


if __name__=='__main__':
    unittest.main()
