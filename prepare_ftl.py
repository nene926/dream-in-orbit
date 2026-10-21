import json
from pathlib import Path

import pandas as pd

from features_ftl import construire_ftl

H = 3_600_000

Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("models").mkdir(exist_ok=True)

# Définir les catégories uniquement à partir de l'entraînement.
ftl_train = pd.read_csv("data/annee1/ftl.csv")
modes = sorted(ftl_train["type"].unique().tolist())

with open("models/modes_ftl.json", "w", encoding="utf-8") as fichier:
    json.dump(modes, fichier, indent=2)

# Construire les heures d'entraînement sans charger les 33 courants.
dates_train = pd.read_csv(
    "data/annee1/power.csv",
    usecols=["ut_ms"]
)

heures_train = (
    ((dates_train["ut_ms"] // H) * H)
    .drop_duplicates()
    .sort_values()
    .to_numpy()
)

heures_validation = pd.read_csv(
    "validation/test/heures_a_predire.csv"
)["ut_ms"].to_numpy()

periodes = [
    (
        "entraînement",
        "data/annee1/ftl.csv",
        heures_train,
        "data/processed/ftl_train.csv"
    ),
    (
        "validation",
        "validation/test/ftl.csv",
        heures_validation,
        "validation/ftl_validation.csv"
    )
]

for nom, chemin, heures, sortie in periodes:
    print(f"\nPréparation : {nom}…")

    features = construire_ftl(chemin, heures, modes)
    features.to_csv(sortie, index=False)

    print("Dimensions :", features.shape)
    print(
        "Heures avec une absence de couverture :",
        (features["sans_couverture"] > 1e-9).sum()
    )
    print(
        "Heures avec un conflit de communication :",
        (features["comms_conflit"] > 1e-9).sum()
    )
    print(
        "Heures avec un mode inconnu :",
        (features["mode_inconnu"] > 1e-9).sum()
    )
    print("Fichier sauvegardé :", sortie)

    print("\nTrois premières lignes :")
    print(features.head(3).round(4).to_string(index=False))