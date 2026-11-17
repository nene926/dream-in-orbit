"""Transition apprise : planning courant + courant precedent + memoire."""
import torch
from torch import nn


class SatelliteGRU(nn.Module):
    def __init__(self, nb_entrees, moyenne_y, echelle_y, hidden_size=32):
        super().__init__()
        moyenne_y = torch.as_tensor(moyenne_y, dtype=torch.float32)
        echelle_y = torch.as_tensor(echelle_y, dtype=torch.float32)
        self.register_buffer('moyenne_y', moyenne_y)
        self.register_buffer('echelle_y', echelle_y)
        self.cell = nn.GRUCell(nb_entrees + len(moyenne_y), hidden_size)
        self.output = nn.Linear(hidden_size, len(moyenne_y))
        self.positive = nn.Softplus()
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.copy_(torch.log(torch.expm1(moyenne_y.clamp_min(1e-6))))

    def forward(self, contexte, precedent, memoire=None):
        entree = torch.cat([contexte, (precedent-self.moyenne_y)/self.echelle_y], dim=-1)
        memoire = self.cell(entree, memoire)
        return self.positive(self.output(memoire)), memoire


def reve(model, contexte, initialisation):
    """Aucune cible future n'est acceptee. Retourne tout le parcours, init incluse.

    initialisation contient seulement les heures autorisees, NaN possibles.
    Apres son dernier index, precedent provient exclusivement du modele.
    """
    if not 0 < len(initialisation) <= len(contexte):
        raise ValueError('Longueur initialisation incompatible.')
    if torch.isinf(initialisation).any():
        raise ValueError('Initialisation infinie.')
    model.eval()
    sorties = []
    memoire = None
    precedent = model.moyenne_y.unsqueeze(0)
    with torch.no_grad():
        for t in range(len(contexte)):
            prediction, memoire = model(contexte[t:t+1], precedent, memoire)
            sorties.append(prediction.squeeze(0))
            if t < len(initialisation):
                observe = initialisation[t:t+1]
                precedent = torch.where(torch.isfinite(observe), observe, prediction)
            else:
                precedent = prediction
    return torch.stack(sorties)
