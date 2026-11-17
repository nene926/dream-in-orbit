from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

H = 3_600_000
CIRCUIT = "NPWD2551"
MAX_ARBRES = 300
DOSSIER = Path("experiments/boosting_interne")
DOSSIER.mkdir(parents=True, exist_ok=True)

def rmse(reel, predit):
    return float(np.sqrt(np.mean((reel - predit) ** 2)))

print("Lecture des données d'annee1…")

features = pd.read_csv(
    "data/processed/ftl_train.csv"
).set_index("ut_ms").sort_index()

if not features.index.is_unique:
    raise ValueError("Timestamps FTL dupliqués.")

power = pd.read_csv(
    "data/annee1/power.csv",
    usecols=["ut_ms", CIRCUIT],
)
power["ut_ms"] = (power["ut_ms"] // H) * H
cible = power.groupby("ut_ms")[CIRCUIT].mean()

tableau = features.join(cible, how="inner").sort_index()
colonnes = features.columns.tolist()

# La frontière temporelle est fixée avant d'exclure les valeurs absentes.
frontiere = int(len(tableau) * 0.8)
if frontiere == 0 or frontiere == len(tableau):
    raise ValueError("Pas assez d'heures pour le découpage.")

date_coupure = tableau.index[frontiere]

def extraire(bloc):
    X = bloc[colonnes].to_numpy(dtype=float)
    y = bloc[CIRCUIT].to_numpy(dtype=float)
    valides = np.isfinite(X).all(axis=1) & np.isfinite(y)
    print("Heures exclues :", int((~valides).sum()))
    return X[valides], y[valides]

X_train, y_train = extraire(
    tableau.loc[tableau.index < date_coupure]
)
X_val, y_val = extraire(
    tableau.loc[tableau.index >= date_coupure]
)

if len(y_train) == 0 or len(y_val) == 0:
    raise ValueError("Un des deux blocs est vide.")

print("Heures d'entraînement :", len(y_train))
print("Heures de validation interne :", len(y_val))
print(
    "Début de la validation interne :",
    pd.to_datetime(date_coupure, unit="ms", utc=True),
)

# Référence constante : calculée uniquement sur le bloc d'entraînement.
constante = y_train.mean()
score_constante = rmse(y_val, np.full(len(y_val), constante))

# Ridge : même méthode et même alpha que notre première expérience.
moyenne_X = X_train.mean(axis=0)
moyenne_y = y_train.mean()

X_centre = X_train - moyenne_X
y_centre = y_train - moyenne_y

poids = np.linalg.solve(
    X_centre.T @ X_centre + np.eye(X_train.shape[1]),
    X_centre.T @ y_centre,
)

pred_train_ridge = (X_train - moyenne_X) @ poids + moyenne_y
pred_val_ridge = (X_val - moyenne_X) @ poids + moyenne_y

score_ridge = rmse(y_val, pred_val_ridge)

print(f"\nRMSE interne constante : {score_constante:.6f}")
print(f"RMSE interne Ridge : {score_ridge:.6f}")

configurations = [
    ("A_complet", 1.0, 1.0),
    ("B_lignes", 0.8, 1.0),
    ("C_lignes_variables", 0.8, 0.8),
]

courbes = []
resume = [
    {
        "modele": "Ridge",
        "arbres": 0,
        "rmse_train": rmse(y_train, pred_train_ridge),
        "rmse_validation": score_ridge,
    }
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

for axe, (nom, subsample, max_features) in zip(axes, configurations):
    print(f"\nEntraînement : {nom}…")

    modele = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=MAX_ARBRES,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=50,
        subsample=subsample,
        max_features=max_features,
        n_iter_no_change=None,
        random_state=42,
    )
    modele.fit(X_train, y_train)

    mesures = []

    # On mesure les prédictions après 1 arbre, puis 2, puis 3, etc.
    etapes = zip(
        modele.staged_predict(X_train),
        modele.staged_predict(X_val),
    )

    for nombre, (pred_train, pred_val) in enumerate(etapes, start=1):
        mesures.append({
            "modele": nom,
            "arbres": nombre,
            "rmse_train": rmse(y_train, pred_train),
            "rmse_validation": rmse(y_val, pred_val),
        })

    courbe = pd.DataFrame(mesures)
    meilleure = courbe.loc[courbe["rmse_validation"].idxmin()]

    courbes.append(courbe)
    resume.append(meilleure.to_dict())

    print("Meilleur nombre d'arbres :", int(meilleure["arbres"]))
    print(f"RMSE train : {meilleure['rmse_train']:.6f}")
    print(f"RMSE validation : {meilleure['rmse_validation']:.6f}")

    axe.plot(courbe["arbres"], courbe["rmse_train"], label="Entraînement")
    axe.plot(
        courbe["arbres"],
        courbe["rmse_validation"],
        label="Validation interne",
    )
    axe.axhline(score_ridge, color="black", linestyle="--", label="Ridge validation")
    axe.axvline(int(meilleure["arbres"]), color="gray", linestyle=":")
    axe.set_title(nom)
    axe.set_xlabel("Nombre d'arbres")
    axe.grid(alpha=0.25)

axes[0].set_ylabel("RMSE NPWD2551")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(DOSSIER / "courbes.png", dpi=160)
plt.close(fig)

bilan = pd.DataFrame(resume).sort_values("rmse_validation")
bilan.to_csv(DOSSIER / "resume.csv", index=False)
pd.concat(courbes, ignore_index=True).to_csv(
    DOSSIER / "courbes.csv", index=False
)

print("\nComparaison sur la validation interne :")
print(bilan.round(6).to_string(index=False))
print(f"\nRésultats sauvegardés dans : {DOSSIER}")