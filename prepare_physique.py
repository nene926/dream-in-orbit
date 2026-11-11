"""Construire des indicateurs solaires horaires depuis le kit uniquement."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MINUTE = 60_000
HEURE = 3_600_000
JOUR = 24 * HEURE

ANGLES = ["sa", "sx", "sy", "sz"]


def preparer(data_dir, out):
    dossier = Path(data_dir)

    print("Lecture des angles et du contexte solaire…", flush=True)

    saaf = pd.read_csv(
        dossier / "saaf.csv",
        usecols=["ut_ms"] + ANGLES,
    ).sort_values("ut_ms")

    lt = pd.read_csv(
        dossier / "ltdata.csv",
        usecols=["ut_ms", "solarconstantmars"],
    ).sort_values("ut_ms")

    if saaf.empty or lt.empty:
        raise ValueError("Fichier SAAF ou LT vide.")

    if saaf["ut_ms"].duplicated().any():
        raise ValueError("Dates dupliquées dans SAAF.")

    valeurs = saaf[ANGLES].to_numpy(dtype=float)

    if np.isinf(valeurs).any():
        raise ValueError("Angles infinis.")

    connus = valeurs[np.isfinite(valeurs)]
    if ((connus < 0) | (connus > 180)).any():
        raise ValueError("Angles hors de la plage attendue 0–180 degrés.")

    lt["jour"] = (lt["ut_ms"] // JOUR) * JOUR

    if lt["jour"].duplicated().any():
        raise ValueError("Plusieurs valeurs LT pour un même jour.")

    soleil_par_jour = lt.set_index("jour")["solarconstantmars"]

    # Grille régulière couvrant les heures de SAAF.
    debut = (int(saaf["ut_ms"].min()) // HEURE) * HEURE
    fin = (int(saaf["ut_ms"].max()) // HEURE + 1) * HEURE

    # Un point au milieu de chaque minute.
    grille = pd.DataFrame({
        "ut_ms": np.arange(
            debut + MINUTE // 2,
            fin,
            MINUTE,
            dtype=np.int64,
        )
    })

    observations = saaf.rename(columns={"ut_ms": "date_observation"})

    # Dernière observation disponible, âgée de deux minutes au maximum.
    echantillon = pd.merge_asof(
        grille,
        observations,
        left_on="ut_ms",
        right_on="date_observation",
        direction="backward",
        tolerance=2 * MINUTE,
    )

    jours = (echantillon["ut_ms"] // JOUR) * JOUR
    intensite = jours.map(soleil_par_jour).to_numpy(dtype=float)

    if not np.isfinite(intensite).all() or (intensite < 0).any():
        raise ValueError("Intensité solaire absente ou invalide.")

    minutes = pd.DataFrame({
        "ut_ms": (echantillon["ut_ms"] // HEURE) * HEURE
    })

    # Conversion indispensable : NumPy attend des radians.
    cosinus = {
        angle: np.cos(
            np.deg2rad(echantillon[angle].to_numpy(dtype=float))
        )
        for angle in ANGLES
    }

    minutes["soleil_panneaux_brut"] = (
        intensite * np.maximum(0, cosinus["sa"])
    )

    # Chaque axe possède une face positive et une face opposée.
    for axe in ["x", "y", "z"]:
        c = cosinus[f"s{axe}"]

        minutes[f"soleil_{axe}_plus_brut"] = (
            intensite * np.maximum(0, c)
        )
        minutes[f"soleil_{axe}_moins_brut"] = (
            intensite * np.maximum(0, -c)
        )

    minutes["intensite_solaire"] = intensite

    # Fraction des points de la grille ayant des angles disponibles.
    minutes["couverture_saaf"] = (
        echantillon[ANGLES].notna().all(axis=1).astype(float)
    )

    horaire = (
        minutes.groupby("ut_ms", sort=True)
        .mean()
        .reset_index()
    )

    colonnes_soleil = [
        c for c in horaire.columns if c.startswith("soleil_")
    ]

    if np.isinf(horaire[colonnes_soleil].to_numpy()).any():
        raise ValueError("Indicateur solaire infini.")

    chemin = Path(out)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    horaire.to_csv(chemin, index=False)

    print("\nDimensions :", horaire.shape)
    print(
        "Heures avec couverture incomplète :",
        int((horaire["couverture_saaf"] < 1).sum()),
    )
    print(
        "Heures sans aucun angle disponible :",
        int((horaire["couverture_saaf"] == 0).sum()),
    )

    print("\nCouverture moyenne :", horaire["couverture_saaf"].mean())

    print("\nPremières lignes :")
    print(horaire.head(3).to_string(index=False))

    print("\nPlages des indicateurs solaires :")
    print(horaire[colonnes_soleil].agg(["min", "mean", "max"]).T)

    print("\nValeurs manquantes :")
    print(horaire.isna().sum().to_string())

    print("\nFichier sauvegardé :", chemin)
    print("Attention : éclipses pas encore appliquées.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/annee1")
    parser.add_argument(
        "--out",
        default="data/processed/physique_train.csv",
    )
    args = parser.parse_args()

    preparer(args.data_dir, args.out)