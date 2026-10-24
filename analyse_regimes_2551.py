import numpy as np
import pandas as pd

H = 3_600_000
CIRCUIT = "NPWD2551"

print("Lecture des données d'entraînement…")

power = pd.read_csv(
    "data/annee1/power.csv",
    usecols=["ut_ms", CIRCUIT],
)
power["ut_ms"] = (power["ut_ms"] // H) * H
courant = power.groupby("ut_ms")[CIRCUIT].mean()

features = pd.read_csv(
    "data/processed/ftl_train.csv"
).set_index("ut_ms")

if not features.index.is_unique:
    raise ValueError("Plusieurs lignes FTL pour une même heure.")

tableau = features.join(courant, how="inner")
tableau = tableau.loc[np.isfinite(tableau[CIRCUIT])].copy()

# Ce seuil décrit un courant proche de zéro.
# Il ne prouve pas que le circuit est physiquement éteint.
SEUIL_BAS = 0.01

def statistiques(nom, selection):
    valeurs = tableau.loc[selection, CIRCUIT]
    return {
        "groupe": nom,
        "nb_heures": len(valeurs),
        "moyenne": valeurs.mean(),
        "mediane": valeurs.median(),
        "ecart_type": valeurs.std(),
        "pct_proche_zero": 100 * (valeurs < SEUIL_BAS).mean(),
    }

resultats = [
    statistiques(
        "Toutes les heures",
        pd.Series(True, index=tableau.index),
    )
]

# 80 % correspond à au moins 48 minutes dans l'heure.
# C'est un seuil descriptif fixé pour cette exploration.
for colonne in features.columns:
    if colonne.startswith("mode_"):
        selection = tableau[colonne] >= 0.8
        if selection.any():
            resultats.append(statistiques(colonne, selection))

# On exclut les conflits de communication pour ces deux groupes.
sans_conflit = tableau["comms_conflit"] < 1e-9

for colonne in ["comms_true", "comms_false"]:
    selection = (tableau[colonne] >= 0.8) & sans_conflit
    if selection.any():
        resultats.append(statistiques(colonne, selection))

bilan = pd.DataFrame(resultats).set_index("groupe")
print("\nCourant de NPWD2551 selon le planning :")
print(bilan.round(4).to_string())

bilan.to_csv("data/processed/regimes_2551.csv")
print("\nRésultats sauvegardés : data/processed/regimes_2551.csv")