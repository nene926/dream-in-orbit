# Baseline neuronale — expérience du 7 novembre 2026

Complément au dépôt nene926/dream-in-orbit, source 81a0e02a364900c13c7acb32c9b2f0a10b3a1a8e.
Ces fichiers ne remplacent pas la baseline constante predict.py.

## Installation et reproduction

Python avec numpy, pandas et torch. Première exécution réalisée sur CPU Linux,
Python 3.12 ; les versions exactes sont enregistrées dans selection.json.
Une graine fixe et les opérations déterministes stabilisent un même environnement ;
l'identité bit à bit entre versions de PyTorch et systèmes n'est pas garantie.

```powershell
.\.venv\Scripts\python.exe neural_pipeline.py --train_dir data/annee1 --out_dir experiments/neural_v1
.\.venv\Scripts\python.exe make_validation.py --annee data/annee2 --out validation
.\.venv\Scripts\python.exe predict_neural.py --test_dir validation/test --out validation/pred_neural_v1.csv
.\.venv\Scripts\python.exe evaluate.py --pred validation/pred_neural_v1.csv --verite validation/verite_horaire.csv --heures validation/test/heures_a_predire.csv
```

## Protocole fixé avant l'évaluation externe

- Deux candidats : FTL et FTL + LT. MLP dense 64/64, ReLU, 33 sorties linéaires.
- Découpage chronologique 80/20 d'annee1 ; aucune ligne d'annee2 à l'entraînement.
- Modes connus appris seulement avant la coupure interne ; mode inconnu prévu.
- Moyenne et écart-type des entrées appris uniquement sur le bloc d'entraînement.
- LT : association au même jour UTC. Une journée absente provoque une erreur explicite.
- Courants horaires : moyenne arithmétique comme dans le script officiel.
- MSE dans les unités d'origine ; cellules sans cible exclues, pas remplacées par un faux zéro.
- AdamW, lr 0.001, weight_decay 0.0001, lots de 256, graine 42, 200 époques maximum,
  arrêt après 20 époques sans nouveau minimum interne.
- Initialisation de la dernière couche à la moyenne des circuits ; époque zéro admissible.
- Sélection du candidat et du nombre d'époques sur la validation interne.
- Réinitialisation et réentraînement sur tout annee1 pour ce nombre d'époques.
- model.pt inclut les poids, les colonnes ordonnées, les circuits, les modes et la normalisation.
- predict_neural.py ne charge aucun power.csv ni fichier de vérité ; l'ordre des heures
  demandées est conservé. Les poids sont chargés avec weights_only=True.

## Lire le code

features assemble le planning horaire et, si demandé, les tendances journalières.
initialise crée le réseau et sa normalisation. fit effectue les corrections par gradient,
mesure la validation et restaure le meilleur état. train compare les deux entrées et
réentraîne le gagnant. predict applique exactement les transformations sauvegardées.

## Limites

Baseline sans mémoire : power_init n'est pas utilisé, les sorties peuvent être négatives.
Ce n'est pas encore un world model séquentiel, ni le livrable final train.py/predict.py.
La sélection sur une seule coupure est fragile ; annee2 a déjà servi aux expériences passées.
Le score de validation n'est pas le score du test caché. Le prochain objectif est une
simulation séquentielle initialisée par 7 jours, avec mesure de dérive et ablations.

## Résultats exécutés sur le kit

- Validation interne : FTL 0.106424 (6 époques), FTL+LT 0.109352.
- Candidat FTL réentraîné sur les 16 456 heures d'annee1.
- Évaluation officielle sur annee2 : RMSE 0.104612 (530 409 cellules, 16 073 heures notées).
- 16 319 heures demandées présentes, 33 circuits, ordre conservé, valeurs finies.
- 12 630 prédictions négatives : limitation de la sortie linéaire, aucune correction a posteriori.
- La meilleure référence classique antérieure (0.103888) n'est pas battue.
- Tests de contrat : absence de vérité à l'inférence, mode nouveau, ordre des heures, refus des doublons.
- Scripts officiels inchangés. Intégration proposée sur branche dédiée, sans fusion automatique.

## Tests GitHub Actions

Le workflow lance `python -m unittest discover -s tests -p 'test_neural_ci.py' -v`.
Les jeux synthétiques sont exclusivement des fixtures de test logiciel ; ils ne sont
jamais utilisés pour entraîner le candidat évalué sur le kit ni pour annoncer un RMSE.
La CI contrôle fusion des intervalles, mode inconnu, masquage des cibles manquantes,
entraînement court, rechargement, inférence sans vérité, ordre des heures, doublons
et compatibilité avec evaluate.py. Les scores scientifiques annee2_score.json
proviennent de l'exécution locale sur le kit, pas du workflow synthétique.
