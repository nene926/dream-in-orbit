"""Un MLP fixe donne le niveau de reference ; le GRU apprend une correction bornee."""
import torch
from torch import nn
from modele_gru import SatelliteGRU
from modele_mlp import SatelliteMLP


class ResidualGRU(SatelliteGRU):
    def __init__(self, nb_entrees, moyenne_y, echelle_y, hidden_size=32, amplitude=.5):
        super().__init__(nb_entrees, moyenne_y, echelle_y, hidden_size)
        self.base = SatelliteMLP(nb_entrees, len(moyenne_y))
        self.base.requires_grad_(False)
        self.amplitude = amplitude
        # Correction nulle au depart : on retrouve exactement le MLP positif.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, contexte, precedent, memoire=None):
        entree = torch.cat([contexte, (precedent-self.moyenne_y)/self.echelle_y], dim=-1)
        memoire = self.cell(entree, memoire)
        reference = self.base(contexte).clamp_min(0)
        correction = self.amplitude*self.echelle_y*torch.tanh(self.output(memoire))
        return (reference+correction).clamp_min(0), memoire
