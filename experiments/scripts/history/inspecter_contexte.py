from pathlib import Path

import numpy as np
import pandas as pd

DOSSIERS = {
    "entraînement": Path("data/annee1"),
    "validation": Path("validation/test"),
}

FICHIERS = ["ltdata.csv", "saaf.csv"]

for periode, dossier in DOSSIERS.items():
    for nom in FICHIERS:
        chemin = dossier / nom

        print(f"\n{'=' * 65}")
        print(f"{periode.upper()} — {nom}")
        print(f"{'=' * 65}")

        df = pd.read_csv(chemin)

        if "ut_ms" not in df.columns:
            raise ValueError(f"Colonne ut_ms absente : {chemin}")

        print("Dimensions :", df.shape)
        print("Types des colonnes :")
        print(df.dtypes.to_string())

        print("\nTrois premières lignes :")
        print(df.head(3).to_string(index=False))

        print("\nValeurs manquantes :")
        print(df.isna().sum().to_string())

        temps = pd.to_numeric(df["ut_ms"], errors="coerce")

        if temps.isna().any():
            raise ValueError(f"Timestamps absents ou invalides : {chemin}")

        print("\nTimestamps supplémentaires dupliqués :", int(temps.duplicated().sum()))
        print("Ordre chronologique initial :", temps.is_monotonic_increasing)

        temps_uniques = temps.drop_duplicates().sort_values()
        dates = pd.to_datetime(temps_uniques, unit="ms", utc=True)

        print("Début :", dates.iloc[0])
        print("Fin   :", dates.iloc[-1])

        # Écart entre deux timestamps distincts consécutifs.
        ecarts_minutes = temps_uniques.diff().dropna() / 60_000

        print("\nEspacement des observations, en minutes :")
        print(
            ecarts_minutes.describe(
                percentiles=[0.5, 0.9, 0.99]
            ).round(4).to_string()
        )

        colonnes = [col for col in df.columns if col != "ut_ms"]
        valeurs = df[colonnes].apply(pd.to_numeric, errors="coerce")

        echecs = (valeurs.isna() & df[colonnes].notna()).sum()
        if echecs.sum() > 0:
            print("\nValeurs non numériques rencontrées :")
            print(echecs[echecs > 0].to_string())

        print("\nPlages des variables numériques :")
        statistiques = valeurs.describe(
            percentiles=[0.01, 0.5, 0.99]
        ).T

        print(
            statistiques[
                ["count", "min", "1%", "50%", "99%", "max"]
            ].round(6).to_string()
        )

        print(
            "\nValeurs infinies :",
            int(np.isinf(valeurs.to_numpy(dtype=float)).sum()),
        )