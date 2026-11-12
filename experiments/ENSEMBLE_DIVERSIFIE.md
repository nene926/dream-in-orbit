# Ensemble diversifie — 12 novembre 2026

## Decision et preuve

Objectif de cette seance : battre 0,099301 sans remplacer les poids du candidat precedent.
Resultat mesure sur le kit local par l'assistant, evaluateur officiel : **0,092041**.
530409 valeurs, 16073 heures notees ; 16319 heures demandees. Gain relatif de 7,31 %
par rapport au score Windows rapporte 0,099301. Ce n'est pas une baisse de 30 %.
La reproduction Linux du candidat precedent vaut 0,09929794 : faible ecart numerique
avec le resultat Windows. La nouvelle inference Windows reste a effectuer.

## Methode

1. Reutiliser le MLP FTL/solaire/DMOP/ombre de RECHERCHE-01 (128/128, graine 42,
   30 epoques choisies sur le dernier bloc interne). Aucun nouveau choix d'epoque sur annee2.
2. Comparer quatre calibrations sur les deux blocs internes : aucune, demi-biais,
   biais entier, affine regularisee. Retenir le minimum de SSE/n global, ici biais entier.
3. A l'inference, calculer pour chaque circuit la moyenne de (courant observe - courant
   predit) sur les sept jours autorises seulement. Ajouter ce biais aux predictions
   futures puis borner a zero. Aucune cible reelle ulterieure n'est utilisee.
4. Faire la moyenne fixe 50/50 de ce MLP calibre et du candidat GRU + denses specialisees.
   Ce coefficient a ete fixe avant evaluation du melange, sans optimisation sur annee2.

| Variante | RMSE annee2 |
|---|---:|
| Reference reentrainee Linux | 0,099298 |
| MLP contexte sans calibration (essai precedent) | 0,106702 |
| MLP contexte calibre seul | 0,105460 |
| Moyenne fixe 50/50 | **0,092041** |

Le modele de contexte seul reste moins bon ; la combinaison reduit l'erreur.
Ce resultat est compatible avec des erreurs complementaires, sans prouver quel groupe
precis de variables en est responsable. Le reseau recurrent continue a simuler sans
courants futurs ; le MLP est une branche supplementaire non autoregressive.

## Reproduire sur Windows

Conserver le dossier local models/world_dense qui a produit 0,099301.
Les nouveaux poids sont fournis dans models/context_calibrated/model.pt.

```powershell
.\.venv\Scripts\python.exe run_experiment.py ensemble_diversifie --out validation/pred_diversifie.csv
.\.venv\Scripts\python.exe evaluate.py --pred validation/pred_diversifie.csv --verite validation/verite_horaire.csv --heures validation/test/heures_a_predire.csv
```

Refit du seul nouveau MLP (ne remplace pas les poids fournis) :
```bash
python train_context_calibrated.py --out models/context_calibrated_retrained/model.pt
python run_experiment.py ensemble_diversifie --context_model models/context_calibrated_retrained/model.pt --out validation/pred_diversifie_retrained.csv
```

## Limites et livraison

Annee2 a deja ete consultee plusieurs fois : score de developpement, pas resultat de
classement ni garantie de performance sur le test cache. Une seule graine pour la branche
MLP. La correction du biais initial suppose sa persistance, imparfaite sur une longue periode.
L'incertitude du nouvel ensemble n'est pas encore construite ; ne pas reutiliser sans
adaptation le fichier spread_world_dense.csv pour representer ce nouveau modele.
La commande officielle predict.py reste sur la version precedente : integration de la
nouvelle variante et reentrainement global en une commande a finaliser apres reproduction.
Ne pas effacer les anciens poids. Ne pas rechercher de nouveau coefficient sur annee2.

Neuf tests techniques passent. La commande d'ensemble complete a reproduit les predictions
assemblees avec un ecart maximal de 4,44e-16. Scores detailles, selection interne et protocole
se trouvent dans calibration_sept_jours/. Empreinte des poids dans
models/context_calibrated/protocole.json. Les checkpoints internes et gros CSV restent locaux
et sont regenerables avec le script calibration_sept_jours.
