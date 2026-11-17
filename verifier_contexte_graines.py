"""Vérifier la sensibilité des configurations à trois graines fixes."""

from pathlib import Path

import numpy as np
import pandas as pd

import experience_contexte_neuronal as experience


RACINE = Path("experiments/contexte_graines")
RESULTAT_INITIAL = Path("experiments/contexte_neuronal/resultats.csv")


def main():
    RACINE.mkdir(parents=True, exist_ok=True)

    if not RESULTAT_INITIAL.exists():
        raise FileNotFoundError(
            "Il faut d'abord exécuter experience_contexte_neuronal.py."
        )

    # Réutiliser l'expérience déjà exécutée, sans sélectionner son résultat.
    initial = pd.read_csv(RESULTAT_INITIAL)
    initial["graine"] = 42
    tableaux = [initial]

    for graine in [43, 44]:
        print(f"\n{'=' * 60}")
        print(f"NOUVELLE EXPÉRIENCE — GRAINE {graine}")
        print(f"{'=' * 60}", flush=True)

        # Même code, mêmes paramètres, même découpage.
        # Seuls la graine et le dossier de sortie changent.
        experience.GRAINE = graine
        experience.SORTIE = RACINE / f"graine_{graine}"
        experience.main()

        resultat = pd.read_csv(
            experience.SORTIE / "resultats.csv"
        )
        resultat["graine"] = graine
        tableaux.append(resultat)

    tout = pd.concat(tableaux, ignore_index=True)
    tout.to_csv(RACINE / "tous_les_resultats.csv", index=False)

    # Un score par graine et configuration, regroupant les deux périodes.
    scores = (
        tout.groupby(["graine", "configuration"])[
            ["somme_erreurs_carrees", "nb_valeurs"]
        ]
        .sum()
        .reset_index()
    )

    scores["rmse"] = np.sqrt(
        scores["somme_erreurs_carrees"] / scores["nb_valeurs"]
    )

    comparaison = scores.pivot(
        index="graine",
        columns="configuration",
        values="rmse",
    )

    print("\nRMSE AGRÉGÉ PAR GRAINE :")
    print(comparaison.round(6).to_string())

    gains = comparaison.copy()

    for configuration in comparaison.columns:
        gains[configuration] = 100 * (
            1 - comparaison[configuration] / comparaison["FTL"]
        )

    print("\nGAIN PAR RAPPORT À FTL POUR LA MÊME GRAINE (%) :")
    print("Positif = amélioration ; négatif = dégradation.")
    print(gains.round(2).to_string())

    # Résumé de la variabilité entre entraînements.
    resume = (
        scores.groupby("configuration")["rmse"]
        .agg(["mean", "std", "min", "max"])
        .rename(columns={
            "mean": "rmse_moyen",
            "std": "ecart_type_entre_graines",
            "min": "meilleur",
            "max": "moins_bon",
        })
        .sort_values("rmse_moyen")
    )

    print("\nRÉSUMÉ DES TROIS GRAINES :")
    print(resume.round(6).to_string())

    print("\nRMSE MOYEN PAR PÉRIODE :")
    par_periode = tout.pivot_table(
        index="configuration",
        columns="bloc",
        values="rmse_global",
        aggfunc="mean",
    )
    print(par_periode.round(6).to_string())

    print("\nÉPOQUES RETENUES :")
    print(
        tout[
            ["graine", "bloc", "configuration", "epoque"]
        ].to_string(index=False)
    )

    scores.to_csv(RACINE / "scores_par_graine.csv", index=False)
    gains.to_csv(RACINE / "gains_par_graine.csv")
    resume.to_csv(RACINE / "resume.csv")
    par_periode.to_csv(RACINE / "resume_par_periode.csv")

    print(f"\nRésultats sauvegardés dans {RACINE}")


if __name__ == "__main__":
    main()
