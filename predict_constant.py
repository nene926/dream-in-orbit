import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Lire les options données dans la commande.
parser = argparse.ArgumentParser()
parser.add_argument("--test_dir", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

# Charger les constantes calculées sur l'entraînement.
with open("models/baseline.json", encoding="utf-8") as fichier:
    moyennes = json.load(fichier)

# Lire exactement les heures demandées.
test_dir = Path(args.test_dir)
heures = pd.read_csv(test_dir / "heures_a_predire.csv")

predictions = heures[["ut_ms"]].copy()

# Répéter la moyenne de chaque circuit à toutes les heures.
for circuit, moyenne in moyennes.items():
    predictions[circuit] = moyenne

# Vérifier que toutes les prédictions sont des nombres finis.
if not np.isfinite(predictions[list(moyennes)].to_numpy()).all():
    raise ValueError("Les prédictions contiennent des valeurs invalides.")

# Sauvegarder sans ajouter de colonne d'index.
predictions.to_csv(args.out, index=False)

print(f"{len(predictions)} heures prédites.")
print(f"Prédictions sauvegardées dans {args.out}")
