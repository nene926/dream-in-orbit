from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

H = 3_600_000
CIRCUITS = ["NPWD2551", "NPWD2451", "NPWD2851"]

DOSSIER = Path("experiments/ablation_contexte_periode2")    
DOSSIER.mkdir(parents=True, exist_ok=True)


def rmse(reel, predit):
    return float(np.sqrt(np.mean((reel - predit) ** 2)))


print("Lecture des entrées d'annee1…")

features = pd.read_csv(
    "data/processed/ftl_contexte_train.csv"
).set_index("ut_ms").sort_index()

# On récupère les noms exacts des variables FTL d'origine.
colonnes_ftl = [
    col
    for col in pd.read_csv(
        "data/processed/ftl_train.csv", nrows=0
    ).columns
    if col != "ut_ms"
]

colonnes_lt = [
    col for col in features.columns if col.startswith("lt_")
]
colonnes_saaf = [
    col for col in features.columns if col.startswith("saaf_")
]

if not features.index.is_unique:
    raise ValueError("Timestamps dupliqués dans les entrées.")

if not colonnes_lt or not colonnes_saaf:
    raise ValueError("Variables LT ou SAAF absentes.")

groupes = {
    "FTL": colonnes_ftl,
    "FTL_LT": colonnes_ftl + colonnes_lt,
    "FTL_SAAF": colonnes_ftl + colonnes_saaf,
    "FTL_LT_SAAF": colonnes_ftl + colonnes_lt + colonnes_saaf,
}

print("Lecture des courants…")

power = pd.read_csv(
    "data/annee1/power.csv",
    usecols=["ut_ms"] + CIRCUITS,
)

power["ut_ms"] = (power["ut_ms"] // H) * H
cibles = power.groupby("ut_ms")[CIRCUITS].mean()

tableau = features.join(cibles, how="inner").sort_index()

# Même principe de découpage que dans la comparaison précédente.
# Le tableau est déjà trié chronologiquement.
fin_train = int(len(tableau) * 0.6)
fin_validation = int(len(tableau) * 0.8)

if not 0 < fin_train < fin_validation < len(tableau):
    raise ValueError("Pas assez de données pour ce découpage.")

train = tableau.iloc[:fin_train].copy()
validation = tableau.iloc[fin_train:fin_validation].copy()

print("Heures du bloc d'entraînement :", len(train))
print("Heures du bloc de validation :", len(validation))

print(
    "Début de validation :",
    pd.to_datetime(validation.index[0], unit="ms", utc=True),
)
print(
    "Fin de validation :",
    pd.to_datetime(validation.index[-1], unit="ms", utc=True),
)

resultats = []

for circuit in CIRCUITS:
    # Les quatre modèles du circuit utilisent exactement les mêmes heures.
    train_circuit = train.loc[
        np.isfinite(train[circuit].to_numpy(dtype=float))
    ]
    val_circuit = validation.loc[
        np.isfinite(validation[circuit].to_numpy(dtype=float))
    ]

    if train_circuit.empty or val_circuit.empty:
        raise ValueError(f"Bloc vide pour {circuit}.")

    y_train = train_circuit[circuit].to_numpy(dtype=float)
    y_val = val_circuit[circuit].to_numpy(dtype=float)

    print(f"\nCircuit : {circuit}")
    print("Heures entraînement :", len(y_train))
    print("Heures validation :", len(y_val))

    # Référence constante apprise uniquement sur le bloc d'entraînement.
    prediction_constante = np.full(len(y_val), y_train.mean())
    print(
        "RMSE constante interne :",
        f"{rmse(y_val, prediction_constante):.6f}",
    )

    for nom, colonnes in groupes.items():
        X_train = train_circuit[colonnes].to_numpy(dtype=float)
        X_val = val_circuit[colonnes].to_numpy(dtype=float)

        if np.isinf(X_train).any() or np.isinf(X_val).any():
            raise ValueError(f"Valeurs infinies : {nom}.")

        if np.isnan(X_train).all(axis=0).any():
            raise ValueError(
                f"Variable entièrement absente à l'entraînement : {nom}."
            )

        modele = make_pipeline(
            SimpleImputer(strategy="median"),
            GradientBoostingRegressor(
                loss="squared_error",
                n_estimators=37,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=50,
                subsample=1.0,
                max_features=1.0,
                n_iter_no_change=None,
                random_state=42,
            ),
        )

        # L'imputation et le modèle apprennent seulement sur X_train.
        modele.fit(X_train, y_train)

        score_train = rmse(y_train, modele.predict(X_train))
        score_val = rmse(y_val, modele.predict(X_val))

        resultats.append({
            "circuit": circuit,
            "entrees": nom,
            "nb_variables": len(colonnes),
            "nb_train": len(y_train),
            "nb_validation": len(y_val),
            "rmse_train": score_train,
            "rmse_validation": score_val,
        })

        print(
            f"{nom:15s} | "
            f"train = {score_train:.6f} | "
            f"validation = {score_val:.6f}"
        )

bilan = pd.DataFrame(resultats)

# Gain relatif par rapport au modèle FTL seul du même circuit.
references = (
    bilan.loc[bilan["entrees"] == "FTL"]
    .set_index("circuit")["rmse_validation"]
)

bilan["rmse_reference_ftl"] = bilan["circuit"].map(references)
bilan["gain_vs_ftl_pct"] = (
    100
    * (bilan["rmse_reference_ftl"] - bilan["rmse_validation"])
    / bilan["rmse_reference_ftl"].replace(0, np.nan)
)

bilan.to_csv(DOSSIER / "resultats.csv", index=False)

scores = bilan.pivot(
    index="circuit",
    columns="entrees",
    values="rmse_validation",
).reindex(index=CIRCUITS, columns=list(groupes))

gains = bilan.pivot(
    index="circuit",
    columns="entrees",
    values="gain_vs_ftl_pct",
).reindex(index=CIRCUITS, columns=list(groupes))

print("\nRMSE sur la validation interne :")
print(scores.round(6).to_string())

print("\nGain par rapport au FTL seul, en % :")
print("Positif = amélioration ; négatif = dégradation.")
print(gains.round(2).to_string())

print(f"\nRésultats sauvegardés : {DOSSIER / 'resultats.csv'}")

ancien_chemin = Path("experiments/ablation_contexte/resultats.csv")

if ancien_chemin.exists():
    ancien = pd.read_csv(ancien_chemin)

    comparaison = ancien[
        ["circuit", "entrees", "gain_vs_ftl_pct"]
    ].merge(
        bilan[["circuit", "entrees", "gain_vs_ftl_pct"]],
        on=["circuit", "entrees"],
        suffixes=("_validation_80_100", "_validation_60_80"),
        validate="one_to_one",
    )

    comparaison = comparaison.sort_values(["circuit", "entrees"])

    print("\nGains du contexte sur les deux périodes, en % :")
    print("Positif = meilleur que FTL seul sur la même période.")
    print(comparaison.round(2).to_string(index=False))

    comparaison.to_csv(
        DOSSIER / "comparaison_periodes.csv",
        index=False,
    )
else:
    print("\nAncien résultat introuvable : comparaison non produite.")