import torch
from torch import nn


class SatelliteMLP(nn.Module):
    def __init__(self, nb_entrees, nb_sorties=33):
        super().__init__()

        self.reseau = nn.Sequential(
            nn.Linear(nb_entrees, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, nb_sorties),
        )

    def forward(self, x):
        return self.reseau(x)


if __name__ == "__main__":
    torch.manual_seed(42)

    # Premier essai : 19 variables FTL.
    modele = SatelliteMLP(nb_entrees=19)

    # Quatre heures fictives pour vérifier les dimensions.
    exemple = torch.zeros(4, 19)

    with torch.no_grad():
        predictions = modele(exemple)

    print(modele)
    print("Dimensions des entrées :", tuple(exemple.shape))
    print("Dimensions des sorties :", tuple(predictions.shape))

    nb_parametres = sum(
        parametre.numel()
        for parametre in modele.parameters()
        if parametre.requires_grad
    )
    print("Paramètres à apprendre :", nb_parametres)