"""Comparer le contexte physique sur deux validations chronologiques."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neural_pipeline import features, modes_before, targets
from modele_mlp import SatelliteMLP


DOSSIER = Path("data/annee1")
SORTIE = Path("experiments/contexte_neuronal")

GRAINE = 42
MAX_EPOQUES = 60
PATIENCE = 8

PRIORITAIRES = ["NPWD2551", "NPWD2451", "NPWD2851"]

CONFIGURATIONS = {
    "FTL": [],
    "FTL_THERMIQUE": [
        "lt_solarconstantmars",
        "lt_eclipseduration_min",
    ],
    "FTL_LT_COMPLET": None,
}


class MLPPositif(SatelliteMLP):
    """Même architecture 64/64, avec des courants non négatifs."""

    def forward(self, x):
        return super().forward(x).clamp_min(0)


def erreur_moyenne(prediction, cible):
    """Ignorer les cellules dont la mesure réelle manque."""
    masque = torch.isfinite(cible)
    return ((prediction[masque] - cible[masque]) ** 2).mean()


def entrainer(x_train, y_train, x_val, y_val):
    torch.manual_seed(GRAINE)

    # Apprendre la normalisation uniquement sur le passé.
    moyenne = x_train.mean(axis=0)
    echelle = x_train.std(axis=0)
    echelle[echelle < 1e-6] = 1.0

    xt = torch.tensor((x_train - moyenne) / echelle)
    xv = torch.tensor((x_val - moyenne) / echelle)
    yt = torch.tensor(y_train)
    yv = torch.tensor(y_val)

    modele = MLPPositif(x_train.shape[1], y_train.shape[1])

    # Au départ, le réseau prédit les moyennes d'entraînement.
    with torch.no_grad():
        modele.reseau[-1].weight.zero_()
        modele.reseau[-1].bias.copy_(
            torch.tensor(np.nanmean(y_train, axis=0))
        )

    optimiseur = torch.optim.AdamW(
        modele.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    generateur = torch.Generator().manual_seed(GRAINE)

    def mesurer_validation():
        modele.eval()
        with torch.no_grad():
            return erreur_moyenne(modele(xv), yv).item()

    meilleur_score = mesurer_validation()
    meilleure_epoque = 0
    meilleurs_poids = copy.deepcopy(modele.state_dict())
    sans_progres = 0

    historique = [{
        "epoque": 0,
        "rmse_validation": meilleur_score ** 0.5,
    }]

    for epoque in range(1, MAX_EPOQUES + 1):
        modele.train()

        # Mélanger les exemples du bloc d'entraînement est permis :
        # aucune heure du bloc de validation ne rejoint l'entraînement.
        ordre = torch.randperm(len(xt), generator=generateur)

        for indices in ordre.split(256):
            cible = yt[indices]

            if not torch.isfinite(cible).any():
                continue

            optimiseur.zero_grad()
            prediction = modele(xt[indices])
            perte = erreur_moyenne(prediction, cible)

            if not torch.isfinite(perte):
                raise ValueError("Perte non finie.")

            perte.backward()
            optimiseur.step()

        score = mesurer_validation()
        historique.append({
            "epoque": epoque,
            "rmse_validation": score ** 0.5,
        })

        if score < meilleur_score:
            meilleur_score = score
            meilleure_epoque = epoque
            meilleurs_poids = copy.deepcopy(modele.state_dict())
            sans_progres = 0
        else:
            sans_progres += 1

        if sans_progres >= PATIENCE:
            break

    modele.load_state_dict(meilleurs_poids)
    modele.eval()

    with torch.no_grad():
        prediction = modele(xv).numpy()

    return prediction, meilleure_epoque, historique


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    SORTIE.mkdir(parents=True, exist_ok=True)

    print("Lecture des courants d'annee1…", flush=True)
    courants = targets(DOSSIER / "power.csv")
    resultats = []

    for debut_val, fin_val in [(0.6, 0.8), (0.8, 1.0)]:
        coupure = int(len(courants) * debut_val)
        fin = int(len(courants) * fin_val)
        nom_bloc = f"{int(debut_val * 100)}_{int(fin_val * 100)}"

        periode = courants.iloc[:fin]
        heures = periode.index.to_numpy()

        # Le vocabulaire des modes vient du bloc d'entraînement.
        modes = modes_before(DOSSIER, int(heures[coupure]))

        entrees = features(
            DOSSIER, heures, modes, context="ftl_lt"
        )

        colonnes_ftl = [
            c for c in entrees.columns
            if not c.startswith("lt_")
        ]

        y = periode.to_numpy(dtype=np.float32)

        # Même début de notation pour toutes les configurations.
        # Réserve les 169 premières cases horaires du bloc futur,
        # comme dans notre protocole récurrent.
        debut_notation = int(heures[coupure]) + 169 * 3_600_000
        masque_val = heures >= debut_notation

        print(
            f"\nBloc {nom_bloc} : "
            f"{coupure} heures d'entraînement, "
            f"{masque_val.sum()} heures de validation notées",
            flush=True,
        )

        for nom, contexte in CONFIGURATIONS.items():
            if contexte is None:
                colonnes = entrees.columns.tolist()
            else:
                colonnes = colonnes_ftl + contexte

            x = entrees[colonnes].to_numpy(dtype=np.float32)

            prediction, epoque, historique = entrainer(
                x[:coupure],
                y[:coupure],
                x[masque_val],
                y[masque_val],
            )

            verite = y[masque_val]
            masque = np.isfinite(verite)
            erreurs = (
                prediction.astype(np.float64)
                - verite.astype(np.float64)
            ) ** 2

            somme = float(erreurs[masque].sum())
            nombre = int(masque.sum())
            rmse = (somme / nombre) ** 0.5

            ligne = {
                "bloc": nom_bloc,
                "configuration": nom,
                "nb_entrees": len(colonnes),
                "epoque": epoque,
                "somme_erreurs_carrees": somme,
                "nb_valeurs": nombre,
                "rmse_global": rmse,
            }

            for circuit in PRIORITAIRES:
                indice = courants.columns.get_loc(circuit)
                ligne[f"rmse_{circuit}"] = float(
                    np.sqrt(np.nanmean(erreurs[:, indice]))
                )

            resultats.append(ligne)

            pd.DataFrame(historique).to_csv(
                SORTIE / f"historique_{nom_bloc}_{nom}.csv",
                index=False,
            )

            print(
                f"{nom:18s} | RMSE = {rmse:.6f} "
                f"| époque = {epoque}",
                flush=True,
            )

    tableau = pd.DataFrame(resultats)
    tableau.to_csv(SORTIE / "resultats.csv", index=False)

    agreges = tableau.groupby("configuration")[
        ["somme_erreurs_carrees", "nb_valeurs"]
    ].sum()

    agreges["rmse_global"] = np.sqrt(
        agreges["somme_erreurs_carrees"]
        / agreges["nb_valeurs"]
    )

    agreges = agreges.sort_values("rmse_global")
    agreges.to_csv(SORTIE / "classement.csv")

    print("\nComparaison détaillée :")
    print(tableau[
        [
            "bloc", "configuration", "epoque", "rmse_global",
            "rmse_NPWD2551", "rmse_NPWD2451", "rmse_NPWD2851",
        ]
    ].to_string(index=False))

    print("\nClassement agrégé sur les deux blocs :")
    print(agreges[["rmse_global"]].to_string())

    print(f"\nRésultats sauvegardés dans {SORTIE}")


if __name__ == "__main__":
    main()