import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Charger les réponses réelles et les prédictions.
verite = pd.read_csv(
    "validation/verite_horaire.csv"
).set_index("ut_ms")

predictions = pd.read_csv(
    "validation/pred_baseline.csv"
).set_index("ut_ms")

# Chaque heure doit apparaître une seule fois.
if not verite.index.is_unique or not predictions.index.is_unique:
    raise ValueError("Des heures sont présentes en double.")

# 2. Vérifier les colonnes et les heures nécessaires.
circuits = verite.columns.tolist()

if not set(circuits).issubset(predictions.columns):
    raise ValueError("Il manque des circuits dans les prédictions.")

if not verite.index.isin(predictions.index).all():
    raise ValueError("Il manque des prédictions pour certaines heures.")

# Aligner explicitement les deux tableaux :
# mêmes heures, même ordre et mêmes circuits.
verite = verite.sort_index()
predictions = predictions.loc[verite.index, circuits]

if not np.isfinite(predictions.to_numpy()).all():
    raise ValueError("Certaines prédictions ne sont pas des nombres finis.")

# 3. Calculer les erreurs.
# Les cellules sans vérité restent manquantes et sont exclues des calculs.
erreurs = predictions - verite
carres = erreurs ** 2

nombre_valeurs = erreurs.count()
somme_carres = carres.sum()
total_carres = somme_carres.sum()

bilan = pd.DataFrame({
    "nb_valeurs": nombre_valeurs,
    "biais": erreurs.mean(),
    "mae": erreurs.abs().mean(),
    "rmse": np.sqrt(carres.mean())
})

if total_carres > 0:
    bilan["contribution_pct"] = 100 * somme_carres / total_carres
else:
    bilan["contribution_pct"] = 0.0

# Classer les circuits du plus contributeur au moins contributeur.
bilan = bilan.sort_values("contribution_pct", ascending=False)
bilan.index.name = "circuit"

# 4. Vérifier le score global et afficher le classement.
rmse_global = np.sqrt(total_carres / nombre_valeurs.sum())

print(f"RMSE global recalculé : {rmse_global:.6f}")
print("\nLes 10 circuits qui contribuent le plus à l'erreur :")
print(bilan.head(10).round(6).to_string())

part_top3 = bilan["contribution_pct"].head(3).sum()
print(f"\nPart des 3 premiers circuits : {part_top3:.2f} %")

bilan.to_csv("validation/bilan_baseline.csv")

# 5. Tracer les contributions des dix premiers circuits.
plt.figure(figsize=(10, 5))
bilan["contribution_pct"].head(10).sort_values().plot.barh()
plt.xlabel("Part de l'erreur quadratique totale (%)")
plt.ylabel("Circuit")
plt.title("Baseline — principaux contributeurs à l'erreur")
plt.tight_layout()

# 6. Comparer prédiction et réalité pour les trois premiers.
# On montre les 14 premiers jours, sans chercher la pire période.
debut = verite.index.min()
fin = debut + 14 * 24 * 3_600_000

# Grille régulière : les heures absentes apparaîtront comme des trous.
grille = pd.Index(
    np.arange(debut, fin, 3_600_000),
    name="ut_ms"
)
dates = pd.to_datetime(grille, unit="ms", utc=True)

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for axe, circuit in zip(axes, bilan.index[:3]):
    axe.plot(
        dates,
        verite[circuit].reindex(grille),
        label="Réalité",
        linewidth=1
    )
    axe.plot(
        dates,
        predictions[circuit].reindex(grille),
        label="Baseline constante",
        linestyle="--"
    )
    axe.set_title(circuit)
    axe.set_ylabel("Courant moyen")
    axe.legend()
    axe.grid(True)

axes[-1].set_xlabel("Date UTC")
fig.tight_layout()
plt.show()