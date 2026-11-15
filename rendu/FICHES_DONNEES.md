# Fiches des données et prévention des fuites

Source unique : kit fourni par l'organisation. Aucune donnée extérieure ni poids préentraînés externes. Les descriptions ci-dessous suivent le sujet et les diagnostics du dépôt ; les significations physiques détaillées de certains codes restent à confirmer dans la documentation du kit.

| Fichier | Nature et rôle | Préparation / précautions |
|---|---|---|
| power.csv | Horodatage ut_ms et 33 courants NPWD ; cible mesurée | Moyenne des observations par heure UTC, alignée avec le protocole officiel. Une moyenne d'échantillons irréguliers n'est pas nécessairement une intégrale pondérée par la durée. Les cibles absentes ne sont pas remplacées par zéro dans la métrique. |
| ftl.csv | Intervalles utb_ms/ute_ms, type, flagcomms ; planning | Durées de recouvrement par heure. Union des intervalles de même catégorie pour éviter de compter deux fois. Plusieurs modes peuvent coexister : la somme des fractions par mode peut dépasser 1. Indicateurs de conflit, couverture absente et mode inconnu. |
| dmop.csv | Commandes horodatées, codes subsystem | Vocabulaire appris uniquement dans le bloc d'entraînement ; fréquences, temps écoulé depuis la commande et dernière commande par préfixe. Les commandes du futur sont autorisées comme planning, jamais comme consommation observée. |
| saaf.csv | Angles sa, sx, sy, sz ; contexte solaire | Indicateurs à partir des cosinus et du flux solaire, puis agrégation horaire et historiques passés. Respect des trous : reprise de la dernière mesure limitée à 120 secondes pour les indicateurs physiques. L'association de sa aux panneaux est une hypothèse de représentation, pas une mesure de puissance. |
| ltdata.csv | Tendances quotidiennes : distances, angle, solarconstantmars, durées d'éclipse et d'occultation | Alignement temporel du contexte connu. La durée journalière seule n'indique pas l'heure précise de l'éclipse. Les distances et le flux peuvent être redondants. |
| evtf.csv | Événements et frontières début/fin | Fractions d'ombre et pénombre évaluées sur une grille minute. Correction horaire approximative du flux ; aucune prétention à un solveur thermique exact. |

## Qualité observée

- FTL entraînement : 19571 intervalles ; aucun doublon exact ni durée nulle/négative dans le diagnostic initial. 695 comparaisons d'intervalles voisins se chevauchent ; ce compte n'est pas un inventaire exhaustif de toutes les paires possibles.
- Diagnostic initial : 15 trous entre voisins, total 23,623 heures. Le prétraitement horaire a signalé 40 heures avec couverture incomplète, 128 avec conflit de communication.
- Validation FTL : 7 heures avec conflit et 7 avec mode inconnu. Le mode inconnu est représenté explicitement.
- LT : 687 lignes dans chaque période, cadence quotidienne, aucune valeur manquante dans le diagnostic.
- SAAF : 1261290 lignes d'entraînement, 1305759 de validation ; maximum d'espacement observé en validation : 157 minutes. L'absence de NaN dans le fichier ne signifie donc pas une couverture temporelle complète.
- Entraînement électrique : 16456 heures observées ; grille temporelle continue du contexte : 16488 heures. Ces nombres ne désignent pas le même objet.

## Contrat d'évaluation

Le dossier de test contient les cinq fichiers de planning/contexte, power_init.csv et heures_a_predire.csv. Les sept jours réels servent à l'initialisation et à la calibration seulement. La sortie comporte ut_ms et les 33 circuits, une ligne pour chacune des 16319 heures demandées, sans NaN. Dans notre validation, 16073 heures sont notées, soit 530409 cellules. Les 246 autres heures demandées restent prédites.

L'horodatage d'origine est en millisecondes UTC. On ne peut pas convertir un courant en énergie sans connaître la tension et intégrer sur la durée : les valeurs prédites ne sont pas des kWh.

## Découpage et limites

Entraînement : annee1. Développement interne : blocs chronologiques 60-80 % et 80-100 %, avec sept jours initiaux séparés des cibles notées. Validation externe de développement : annee2, consultée à plusieurs reprises. Test de compétition : inconnu.

Les médianes de remplacement, normalisations, vocabulaires et paramètres sont appris sur l'entraînement. Les historiques ne doivent jamais récupérer les courants futurs. Les historiques du planning connu sont autorisés. Une correction calculée avec power_init est une adaptation autorisée ; une correction calculée avec verite_horaire.csv serait une fuite.
