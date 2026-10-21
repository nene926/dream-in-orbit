import pandas as pd

circuits = ["NPWD2551", "NPWD2451", "NPWD2851"]
H = 3_600_000

# 1. Charger seulement les colonnes utiles de l'entraînement.
print("Lecture de l'entraînement…")

brut = pd.read_csv(
    "data/annee1/power.csv",
    usecols=["ut_ms"] + circuits
)

# Même agrégation horaire que pour notre baseline.
brut["ut_ms"] = (brut["ut_ms"] // H) * H
train = brut.groupby("ut_ms")[circuits].mean().sort_index()

# 2. Charger les moyennes horaires de validation.
validation = (
    pd.read_csv("validation/verite_horaire.csv")
    .set_index("ut_ms")[circuits]
    .sort_index()
)

# Sélectionner les 14 premiers jours calendaires.
fin_zoom = validation.index.min() + 14 * 24 * H
zoom = validation.loc[validation.index < fin_zoom]

periodes = {
    "entrainement": train,
    "validation_14j": zoom,
    "validation_complete": validation
}

# 3. Comparer les distributions.
lignes = []

for nom, tableau in periodes.items():
    for circuit in circuits:
        valeurs = tableau[circuit].dropna()

        lignes.append({
            "periode": nom,
            "circuit": circuit,
            "nb_heures": len(valeurs),
            "moyenne": valeurs.mean(),
            "mediane": valeurs.median(),
            "ecart_type": valeurs.std(),
            "q90": valeurs.quantile(0.90),
            "pct_sous_001": 100 * (valeurs < 0.01).mean()
        })

bilan = (
    pd.DataFrame(lignes)
    .set_index(["circuit", "periode"])
    .sort_index()
)

print("\nComparaison des périodes :")
print(bilan.round(4).to_string())

bilan.to_csv("validation/comparaison_periodes.csv")