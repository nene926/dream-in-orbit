from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

CIRCUIT = "NPWD2551"
H = 3_600_000

print("Préparation de l'entraînement…")

features = pd.read_csv(
    "data/processed/ftl_train.csv"
).set_index("ut_ms").sort_index()

power = pd.read_csv(
    "data/annee1/power.csv",
    usecols=["ut_ms", CIRCUIT],
)
power["ut_ms"] = (power["ut_ms"] // H) * H
cible = power.groupby("ut_ms")[CIRCUIT].mean()

if not features.index.is_unique:
    raise ValueError("Heures dupliquées dans les variables FTL.")

tableau = features.join(cible, how="inner")
colonnes = features.columns.tolist()

X = tableau[colonnes].to_numpy(dtype=float)
y = tableau[CIRCUIT].to_numpy(dtype=float)

valides = np.isfinite(X).all(axis=1) & np.isfinite(y)
print("Heures exclues :", int((~valides).sum()))

X = X[valides]
y = y[valides]

if len(y) == 0:
    raise ValueError("Aucune heure exploitable.")

# Configuration A sélectionnée sur la validation interne.
# Les paramètres restent fixés avant l'évaluation sur annee2.
modele = GradientBoostingRegressor(
    loss="squared_error",
    n_estimators=37,
    learning_rate=0.05,
    max_depth=3,
    min_samples_leaf=50,
    subsample=1.0,
    max_features=1.0,
    n_iter_no_change=None,
    random_state=42,
)

print(f"Entraînement sur {len(y)} heures…")
modele.fit(X, y)

Path("models").mkdir(exist_ok=True)
with open("models/boosting_2551_selectionne.pkl", "wb") as fichier:
    pickle.dump(
        {
            "modele": modele,
            "features": colonnes,
            "circuit": CIRCUIT,
        },
        fichier,
    )

print("Prédiction de la validation…")

heures = pd.read_csv(
    "validation/test/heures_a_predire.csv"
)["ut_ms"].to_numpy()

ftl_validation = pd.read_csv(
    "validation/ftl_validation.csv"
).set_index("ut_ms")

ridge = pd.read_csv(
    "validation/pred_ridge.csv"
).set_index("ut_ms")

for nom, tableau in [
    ("FTL validation", ftl_validation),
    ("Ridge", ridge),
]:
    if not tableau.index.is_unique:
        raise ValueError(f"Heures dupliquées dans {nom}.")
    if not pd.Index(heures).isin(tableau.index).all():
        raise ValueError(f"Heures absentes dans {nom}.")

X_validation = ftl_validation.loc[
    heures, colonnes
].to_numpy(dtype=float)

if not np.isfinite(X_validation).all():
    raise ValueError("Variables de validation non valides.")

predictions = modele.predict(X_validation)

if not np.isfinite(predictions).all():
    raise ValueError("Prédictions non valides.")

# Une seule modification : le circuit NPWD2551.
resultat = ridge.loc[heures].copy()
resultat[CIRCUIT] = predictions
resultat.to_csv(
    "validation/pred_ridge_boost2551_selectionne.csv",
    index_label="ut_ms",
)

print("Prédictions négatives :", int((predictions < 0).sum()))
print("Minimum prédit :", float(predictions.min()))

# La vérité n'est chargée qu'après l'entraînement et la prédiction.
verite = pd.read_csv(
    "validation/verite_horaire.csv"
).set_index("ut_ms")

if not verite.index.is_unique:
    raise ValueError("Heures dupliquées dans la vérité.")

index = verite.index.intersection(resultat.index)
y_reel = verite.loc[index, CIRCUIT].to_numpy(dtype=float)
masque = np.isfinite(y_reel)

for nom, tableau in [
    ("Ridge", ridge),
    ("Boosting", resultat),
]:
    y_predit = tableau.loc[index, CIRCUIT].to_numpy(dtype=float)
    rmse = np.sqrt(
        np.mean((y_predit[masque] - y_reel[masque]) ** 2)
    )
    print(f"RMSE {CIRCUIT} — {nom} : {rmse:.6f}")

print("Fichier créé : validation/pred_ridge_boost2551_selectionne.csv")