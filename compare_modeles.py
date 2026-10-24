import numpy as np
import pandas as pd

verite = pd.read_csv(
    "validation/verite_horaire.csv"
).set_index("ut_ms")

baseline = pd.read_csv(
    "validation/pred_baseline.csv"
).set_index("ut_ms")

ridge = pd.read_csv(
    "validation/pred_ridge.csv"
).set_index("ut_ms")

heures = pd.read_csv(
    "validation/test/heures_a_predire.csv"
)["ut_ms"]

circuits = [col for col in verite.columns if col.startswith("NPWD")]

for nom, tableau in [
    ("vérité", verite),
    ("baseline", baseline),
    ("ridge", ridge),
]:
    if not tableau.index.is_unique:
        raise ValueError(f"Timestamps dupliqués dans {nom}.")

# On conserve uniquement les heures demandées avec une vérité disponible.
index = verite.index.intersection(pd.Index(heures)).sort_values()
Y = verite.loc[index, circuits].to_numpy(dtype=float)

predictions = {}
for nom, tableau in [("baseline", baseline), ("ridge", ridge)]:
    if not pd.Index(heures).isin(tableau.index).all():
        raise ValueError(f"Heures demandées absentes dans {nom}.")

    valeurs = tableau.loc[index, circuits].to_numpy(dtype=float)

    if not np.isfinite(valeurs).all():
        raise ValueError(f"Prédictions non valides dans {nom}.")

    predictions[nom] = valeurs

# Le même masque de vérité est utilisé pour les deux modèles.
masque = np.isfinite(Y)
effectifs = masque.sum(axis=0)

if (effectifs == 0).any():
    raise ValueError("Au moins un circuit n'a aucune vérité exploitable.")

sommes_erreurs = {}

for nom, valeurs in predictions.items():
    erreurs_carrees = np.where(masque, (valeurs - Y) ** 2, 0.0)
    sommes_erreurs[nom] = erreurs_carrees.sum(axis=0)

    rmse_global = np.sqrt(erreurs_carrees.sum() / masque.sum())
    print(f"RMSE global {nom} : {rmse_global:.6f}")

bilan = pd.DataFrame(index=circuits)
bilan.index.name = "circuit"

bilan["rmse_baseline"] = np.sqrt(
    sommes_erreurs["baseline"] / effectifs
)
bilan["rmse_ridge"] = np.sqrt(
    sommes_erreurs["ridge"] / effectifs
)

# Positif = amélioration ; négatif = dégradation.
denominateur = bilan["rmse_baseline"].replace(0, np.nan)
bilan["gain_rmse_pct"] = (
    100 * (bilan["rmse_baseline"] - bilan["rmse_ridge"])
    / denominateur
)

bilan["part_erreur_ridge_pct"] = (
    100 * sommes_erreurs["ridge"] / sommes_erreurs["ridge"].sum()
)

prioritaires = ["NPWD2551", "NPWD2451", "NPWD2851"]

print("\nComparaison des trois circuits prioritaires :")
print(bilan.loc[prioritaires].round(6).to_string())

print("\nLes cinq plus gros contributeurs à l'erreur Ridge :")
print(
    bilan.sort_values("part_erreur_ridge_pct", ascending=False)
    .head(5)
    .round(6)
    .to_string()
)

print("\nPrédictions négatives sur toutes les heures demandées :")
for circuit in prioritaires:
    valeurs = ridge.loc[heures.to_numpy(), circuit]
    print(
        f"{circuit} : "
        f"{int((valeurs < 0).sum())} valeurs négatives, "
        f"minimum = {valeurs.min():.6f}"
    )

bilan.to_csv("validation/comparaison_baseline_ridge.csv")
print("\nComparaison sauvegardée.")