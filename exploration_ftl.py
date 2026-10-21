import pandas as pd

# Lire le planning de la période d'entraînement.
ftl = pd.read_csv("data/annee1/ftl.csv")
ftl = ftl.sort_values("utb_ms").reset_index(drop=True)

# Convertir les bornes en dates lisibles.
ftl["debut"] = pd.to_datetime(
    ftl["utb_ms"], unit="ms", utc=True
)
ftl["fin"] = pd.to_datetime(
    ftl["ute_ms"], unit="ms", utc=True
)

# Calculer la durée de chaque intervalle en minutes.
ftl["duree_min"] = (
    ftl["ute_ms"] - ftl["utb_ms"]
) / 60_000

print("Nombre d'intervalles :", len(ftl))

print("\nLes 10 premiers intervalles :")
print(
    ftl[
        ["debut", "fin", "type", "flagcomms", "duree_min"]
    ].head(10).to_string(index=False)
)

print("\nNombre d'intervalles par mode :")
print(ftl["type"].value_counts(dropna=False).to_string())

print("\nValeurs de l'indicateur de communication :")
print(ftl["flagcomms"].value_counts(dropna=False).to_string())

print("\nStatistiques des durées, en minutes :")
print(ftl["duree_min"].describe())

print("\nValeurs manquantes dans les colonnes d'origine :")
print(
    ftl[["utb_ms", "ute_ms", "type", "flagcomms"]]
    .isna()
    .sum()
)

print(
    "\nIntervalles de durée nulle ou négative :",
    (ftl["duree_min"] <= 0).sum()
)

# Pour chaque intervalle, trouver la fin la plus tardive
# parmi tous les intervalles précédents.
fin_precedente_max = ftl["ute_ms"].cummax().shift(1)

# Différence entre le début courant et cette fin précédente.
ecart_ms = ftl["utb_ms"] - fin_precedente_max

print(
    "Intervalles commençant avant la fin d'un précédent :",
    (ecart_ms < 0).sum()
)
print(
    "Intervalles précédés d'un trou de couverture :",
    (ecart_ms > 0).sum()
)

# 1. Compter les lignes exactement identiques.
colonnes_origine = ["utb_ms", "ute_ms", "type", "flagcomms"]

doublons = ftl.duplicated(
    subset=colonnes_origine,
    keep="first"
)

print("\nDoublons exacts supplémentaires :", doublons.sum())

# 2. Repérer les chevauchements.
# On mémorise l'intervalle précédent dont la fin est la plus tardive.
chevauchements = []
indice_fin_max = 0

for i in range(1, len(ftl)):
    precedent = ftl.iloc[indice_fin_max]
    courant = ftl.iloc[i]

    if courant["utb_ms"] < precedent["ute_ms"]:
        debut_commun = courant["utb_ms"]
        fin_commune = min(
            courant["ute_ms"],
            precedent["ute_ms"]
        )

        chevauchements.append({
            "ligne_precedente": indice_fin_max,
            "ligne_courante": i,
            "debut_commun": pd.to_datetime(
                debut_commun, unit="ms", utc=True
            ),
            "duree_commune_min": (
                fin_commune - debut_commun
            ) / 60_000,
            "mode_precedent": precedent["type"],
            "mode_courant": courant["type"],
            "comms_precedent": precedent["flagcomms"],
            "comms_courant": courant["flagcomms"]
        })

    if courant["ute_ms"] > precedent["ute_ms"]:
        indice_fin_max = i

details = pd.DataFrame(chevauchements)

if not details.empty:
    print("\nLes 12 premiers chevauchements :")
    print(details.head(12).to_string(index=False))

    print("\nStatistiques des durées communes, en minutes :")
    print(details["duree_commune_min"].describe())

    modes_differents = (
        details["mode_precedent"] != details["mode_courant"]
    )
    comms_differentes = (
        details["comms_precedent"] != details["comms_courant"]
    )

    print(
        "\nComparaisons avec des modes différents :",
        modes_differents.sum()
    )
    print(
        "Comparaisons avec des indicateurs de communication différents :",
        comms_differentes.sum()
    )

# 3. Décrire les trous repérés précédemment.
masque_trous = ecart_ms > 0

trous = pd.DataFrame({
    "debut_trou": pd.to_datetime(
        fin_precedente_max[masque_trous],
        unit="ms",
        utc=True
    ),
    "fin_trou": ftl.loc[masque_trous, "debut"],
    "duree_min": ecart_ms[masque_trous] / 60_000
})

print("\nTrous de couverture entre les intervalles :")
print(trous.to_string(index=False))

print(
    "\nDurée totale de ces trous, en heures :",
    round(trous["duree_min"].sum() / 60, 3)
)