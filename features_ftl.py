import numpy as np
import pandas as pd

H = 3_600_000


def fusionner_intervalles(tableau):
    """Fusionner les intervalles qui se touchent ou se chevauchent."""
    intervalles = (
        tableau[["utb_ms", "ute_ms"]]
        .sort_values("utb_ms")
        .itertuples(index=False, name=None)
    )

    fusionnes = []

    for debut, fin in intervalles:
        debut, fin = int(debut), int(fin)

        if fusionnes and debut <= fusionnes[-1][1]:
            fusionnes[-1][1] = max(fusionnes[-1][1], fin)
        else:
            fusionnes.append([debut, fin])

    return fusionnes


def fraction_horaire(tableau, heures):
    """Calculer la fraction couverte de chaque heure demandée."""
    fractions = np.zeros(len(heures))
    positions = {int(heure): i for i, heure in enumerate(heures)}

    for debut, fin in fusionner_intervalles(tableau):
        premiere_heure = (debut // H) * H

        for heure in range(premiere_heure, fin, H):
            position = positions.get(heure)

            if position is not None:
                duree = min(fin, heure + H) - max(debut, heure)
                fractions[position] += duree / H

    return fractions


def construire_ftl(chemin, heures, modes):
    """Transformer le planning en variables horaires."""
    ftl = pd.read_csv(chemin)

    colonnes = ["utb_ms", "ute_ms", "type", "flagcomms"]

    if ftl[colonnes].isna().any().any():
        raise ValueError("Le planning contient des valeurs manquantes.")

    if (ftl["ute_ms"] <= ftl["utb_ms"]).any():
        raise ValueError("Le planning contient des durées invalides.")

    # Lire explicitement True et False, même si ce sont des textes.
    comms = (
        ftl["flagcomms"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
    )

    if comms.isna().any():
        raise ValueError("Valeur de flagcomms non reconnue.")

    heures = np.asarray(heures, dtype=np.int64)

    if len(np.unique(heures)) != len(heures):
        raise ValueError("Des heures sont en double.")

    if (heures % H != 0).any():
        raise ValueError("Les dates doivent être des débuts d'heure.")

    resultat = pd.DataFrame({"ut_ms": heures})

    for mode in modes:
        resultat[f"mode_{mode}"] = fraction_horaire(
            ftl.loc[ftl["type"] == mode], heures
        )

    # Prévoir les modes éventuellement absents de l'entraînement.
    resultat["mode_inconnu"] = fraction_horaire(
        ftl.loc[~ftl["type"].isin(modes)], heures
    )

    couverture = fraction_horaire(ftl, heures)
    comms_true = fraction_horaire(ftl.loc[comms], heures)
    comms_false = fraction_horaire(ftl.loc[~comms], heures)

    resultat["comms_true"] = comms_true
    resultat["comms_false"] = comms_false

    # Inclusion-exclusion :
    # intersection = couverture True + couverture False - union.
    resultat["comms_conflit"] = comms_true + comms_false - couverture
    resultat["sans_couverture"] = 1 - couverture

    valeurs = resultat.drop(columns="ut_ms").to_numpy()

    if not np.isfinite(valeurs).all():
        raise ValueError("Des variables ne sont pas finies.")

    if (valeurs < -1e-9).any() or (valeurs > 1 + 1e-9).any():
        raise ValueError("Une proportion sort de l'intervalle [0, 1].")

    # Corriger uniquement les minuscules erreurs d'arrondi.
    resultat.iloc[:, 1:] = resultat.iloc[:, 1:].clip(0, 1)

    return resultat