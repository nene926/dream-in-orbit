import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features_ftl import construire_ftl

parser = argparse.ArgumentParser()
parser.add_argument("--test_dir", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

test_dir = Path(args.test_dir)

with np.load("models/ridge_ftl.npz", allow_pickle=False) as modele:
    poids = modele["poids"]
    constante = modele["constante"]
    colonnes = modele["features"].tolist()
    circuits = modele["circuits"].tolist()

with open("models/modes_ftl.json", encoding="utf-8") as fichier:
    modes = json.load(fichier)

heures = pd.read_csv(test_dir / "heures_a_predire.csv")["ut_ms"]

print("Construction des variables horaires…")
features = construire_ftl(test_dir / "ftl.csv", heures, modes)

# Même ordre de colonnes qu'à l'entraînement.
X = features[colonnes].to_numpy(dtype=float)

if not np.isfinite(X).all():
    raise ValueError("Les entrées contiennent des valeurs non valides.")

predictions = X @ poids + constante

if not np.isfinite(predictions).all():
    raise ValueError("Les prédictions contiennent des valeurs non valides.")

resultat = pd.DataFrame(predictions, columns=circuits)
resultat.insert(0, "ut_ms", features["ut_ms"].to_numpy())

sortie = Path(args.out)
sortie.parent.mkdir(parents=True, exist_ok=True)
resultat.to_csv(sortie, index=False)

print(f"{len(resultat)} heures prédites.")
print(f"Prédictions sauvegardées : {sortie}")
print("Valeurs prédites négatives :", int((predictions < 0).sum()))