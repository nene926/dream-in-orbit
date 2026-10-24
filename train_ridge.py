from pathlib import Path

import numpy as np
import pandas as pd

H = 3_600_000
ALPHA = 1.0

print("Lecture des variables FTL…")
features = pd.read_csv("data/processed/ftl_train.csv")
features = features.set_index("ut_ms").sort_index()

if not features.index.is_unique:
    raise ValueError("Plusieurs lignes FTL pour une même heure.")

print("Lecture des courants d'entraînement…")
power = pd.read_csv("data/annee1/power.csv")
circuits = [col for col in power.columns if col.startswith("NPWD")]

if len(circuits) != 33:
    raise ValueError(f"33 circuits attendus, {len(circuits)} trouvés.")

power["heure"] = (power["ut_ms"] // H) * H
cibles = power.groupby("heure")[circuits].mean()

# On associe les entrées et les cibles par leur timestamp.
heures = features.index.intersection(cibles.index).sort_values()
X = features.loc[heures].to_numpy(dtype=float)
Y = cibles.loc[heures, circuits].to_numpy(dtype=float)

# Une cible absente ne doit pas être remplacée par un faux courant nul.
valides = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
print("Heures exclues pour valeurs manquantes :", int((~valides).sum()))
X = X[valides]
Y = Y[valides]

if len(X) == 0:
    raise ValueError("Aucune heure exploitable.")

# Centrer les données permet d'apprendre une constante non pénalisée.
moyenne_X = X.mean(axis=0)
moyenne_Y = Y.mean(axis=0)
X_centre = X - moyenne_X
Y_centre = Y - moyenne_Y

# Solution de la régression Ridge pour les 33 circuits simultanément.
penalite = ALPHA * np.eye(X.shape[1])
poids = np.linalg.solve(
    X_centre.T @ X_centre + penalite,
    X_centre.T @ Y_centre,
)

constante = moyenne_Y - moyenne_X @ poids

Path("models").mkdir(exist_ok=True)
np.savez(
    "models/ridge_ftl.npz",
    poids=poids,
    constante=constante,
    features=np.array(features.columns, dtype=str),
    circuits=np.array(circuits, dtype=str),
    alpha=ALPHA,
)

print("Heures utilisées :", len(X))
print("Variables d'entrée :", X.shape[1])
print("Circuits prédits :", Y.shape[1])
print("Modèle sauvegardé : models/ridge_ftl.npz")
