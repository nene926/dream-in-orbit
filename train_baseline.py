import json
from pathlib import Path

import pandas as pd

print("Lecture des données d'entraînement…")

# Lire toute la période d'entraînement.
df = pd.read_csv("data/annee1/power.csv")

# Sélectionner uniquement les colonnes des circuits.
circuits = [
    colonne for colonne in df.columns
    if colonne.startswith("NPWD")
]

if len(circuits) != 33:
    raise ValueError("Le fichier doit contenir 33 circuits.")

# Associer chaque mesure au début de son heure UTC.
millisecondes_par_heure = 3_600_000
df["heure"] = (
    df["ut_ms"] // millisecondes_par_heure
) * millisecondes_par_heure

# Calculer les courants moyens horaires.
horaire = df.groupby("heure")[circuits].mean()

# Calculer une constante par circuit, en donnant le même poids
# à chaque heure disposant d'une mesure pour ce circuit.
moyennes = horaire.mean()

if moyennes.isna().any():
    raise ValueError("Impossible de calculer certaines moyennes.")

# Sauvegarder les 33 constantes apprises.
Path("models").mkdir(exist_ok=True)

with open("models/baseline.json", "w", encoding="utf-8") as fichier:
    json.dump(
        moyennes.to_dict(),
        fichier,
        indent=2,
        allow_nan=False
    )

print("Nombre d'heures observées :", len(horaire))
print("Nombre de circuits :", len(circuits))
print("Modèle sauvegardé dans models/baseline.json")
print(moyennes)