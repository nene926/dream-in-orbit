from pathlib import Path

import numpy as np
import pandas as pd

H = 3_600_000
JOUR = 24 * H

COLONNES_LT = [
    "sunmars_km",
    "earthmars_km",
    "sunmarsearthangle_deg",
    "solarconstantmars",
    "eclipseduration_min",
    "occultationduration_min",
]
COLONNES_SAAF = ["sa", "sx", "sy", "sz"]


def construire_contexte(dossier, index_heures):
    dossier = Path(dossier)
    index_heures = pd.Index(index_heures, name="ut_ms")

    # 1. Contexte journalier : valeur du même jour UTC.
    lt = pd.read_csv(dossier / "ltdata.csv")
    lt["jour"] = (lt["ut_ms"] // JOUR) * JOUR

    if lt["jour"].duplicated().any():
        raise ValueError("Plusieurs lignes ltdata pour un même jour.")

    lt = lt.set_index("jour")[COLONNES_LT]
    jours_demandes = (index_heures.to_numpy() // JOUR) * JOUR

    journalier = lt.reindex(jours_demandes).copy()
    journalier.index = index_heures
    journalier = journalier.add_prefix("lt_")

    if not np.isfinite(journalier.to_numpy(dtype=float)).all():
        raise ValueError("Contexte journalier absent ou non valide.")

    # 2. Orientation solaire : statistiques des observations par heure.
    saaf = pd.read_csv(
        dossier / "saaf.csv",
        usecols=["ut_ms"] + COLONNES_SAAF,
    )

    if not np.isfinite(saaf.to_numpy(dtype=float)).all():
        raise ValueError("Valeurs SAAF absentes ou non valides.")

    saaf["heure"] = (saaf["ut_ms"] // H) * H

    groupe = saaf.groupby("heure")[COLONNES_SAAF]

    moyennes = groupe.mean().add_prefix("saaf_moy_")
    dispersions = groupe.std(ddof=0).add_prefix("saaf_std_")

    solaire = moyennes.join(dispersions).reindex(index_heures)

    # 3. Couverture : nombre de minutes distinctes observées par heure.
    saaf["minute"] = saaf["ut_ms"] // 60_000
    couverture = (
        saaf.groupby("heure")["minute"].nunique() / 60
    ).reindex(index_heures, fill_value=0)

    solaire["saaf_couverture_minutes"] = couverture
    solaire["saaf_absent"] = (
        couverture == 0
    ).astype(float)

    return journalier.join(solaire)


configurations = [
    (
        "entraînement",
        "data/annee1",
        "data/processed/ftl_train.csv",
        "data/processed/ftl_contexte_train.csv",
    ),
    (
        "validation",
        "validation/test",
        "validation/ftl_validation.csv",
        "validation/ftl_contexte_validation.csv",
    ),
]

for nom, dossier, entree, sortie in configurations:
    print(f"\nPréparation : {nom}…")

    ftl = pd.read_csv(entree).set_index("ut_ms")

    if not ftl.index.is_unique:
        raise ValueError("Heures FTL dupliquées.")

    contexte = construire_contexte(dossier, ftl.index)
    resultat = ftl.join(contexte)

    # Les heures SAAF entièrement absentes restent NaN.
    # Elles seront imputées avec des statistiques d'entraînement
    # dans le script qui entraîne le modèle.
    colonnes_saaf = [
        col for col in contexte.columns
        if col.startswith(("saaf_moy_", "saaf_std_"))
    ]
    autres = [
        col for col in resultat.columns
        if col not in colonnes_saaf
    ]

    if not np.isfinite(resultat[autres].to_numpy(dtype=float)).all():
        raise ValueError("Valeurs non valides hors statistiques SAAF.")

    print("Dimensions :", resultat.shape)
    print(
        "Heures sans observation SAAF :",
        int(contexte["saaf_absent"].sum()),
    )
    print(
        "Heures avec moins de 50 % des minutes observées :",
        int((contexte["saaf_couverture_minutes"] < 0.5).sum()),
    )

    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    resultat.to_csv(sortie, index_label="ut_ms")
    print("Fichier sauvegardé :", sortie)