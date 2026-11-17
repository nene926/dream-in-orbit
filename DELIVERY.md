# Livraison du modele neuronal

La commande officielle charge l'ensemble diversifie avec trois graines pour chaque branche.
Les poids fournis proviennent des entrainements CPU Linux sur le seul kit. Aucun jeu externe
ni poids preentraine n'est utilise. Le test cache n'a pas ete consulte.

## Installation

Environnement de verification : Python 3.12.14, PyTorch 2.15.0+cpu, NumPy 2.3.5,
pandas 2.2.3. Les versions Windows de l'utilisateur sont differentes ; reproduction locale
encore necessaire pour cette derniere variante.

```bash
python -m pip install -r requirements-world.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

## Predire avec les poids fournis

Depuis la racine du depot :
```bash
python predict.py --test_dir DOSSIER --out predictions.csv
```

Option de demonstration : ajouter `--uncertainty_out dispersion.csv`.
Le resultat comporte ut_ms et 33 colonnes NPWD, dans l'ordre des heures demandees.
Toutes les consommations sont non negatives. Les seules observations de consommation
accessibles a l'inference viennent de power_init.csv ; les autres entrees sont le contexte
et le planning fournis. Ne jamais placer verite_horaire.csv dans le chemin des entrees.

Le manifeste d'entree est models/final/ensemble.json. Il reference les poids dans
models/final/world et models/final/context. Le dossier models/final est autonome
et contient tous les checkpoints necessaires, fournis dans GitHub. Le dossier local
models/world_dense de l'utilisateur n'est plus requis pour cette commande officielle.

## Reentrainer tout depuis le kit

```bash
python train.py --train_dir data/annee1 --out_dir models/final_retrained
python predict.py --test_dir validation/test --out validation/pred_retrained.csv --model_dir models/final_retrained
```

La premiere commande entraine tous les reseaux sans lire annee2 : trois MLP FTL et leurs
GRU residuels (5 puis 3 epoques, horizon 168 h), six specialistes denses (2451 : 13 epoques,
2851 : 21), trois MLP de contexte (30 epoques). Graines 42/43/44. La selection historique
n'est pas rejouee : les hyperparametres sont fixes. Cela produit un dossier autonome,
sans dependance aux poids livres. Un dossier existant est refuse pour eviter un ecrasement.

Pour les variantes historiques : `--variant world` ou `--variant dense` dans train.py ;
`--model_dir` dans predict.py reste compatible avec leurs manifestes.

## Evaluation et controles

```bash
python make_validation.py --annee data/annee2 --out validation
python predict.py --test_dir validation/test --out validation/pred_final.csv --uncertainty_out validation/spread_final.csv
python evaluate.py --pred validation/pred_final.csv --verite validation/verite_horaire.csv --heures validation/test/heures_a_predire.csv
python -m unittest discover -s tests -p "test_*_ci.py" -v
```

La version fournie reproduit RMSE 0,091278 sur 530409 valeurs et 16073 heures notees.
16319 lignes sont predites. Le dossier experiments contient les echecs et gains mesures.
Annee2 est une validation de developpement deja consultee plusieurs fois ; ce score ne
constitue pas une estimation independante garantie du resultat final.

## Interpretation du simulateur

La branche recurrente recycle ses propres predictions apres les sept jours initiaux.
Deux circuits sont remplaces par des specialistes denses. La seconde branche predit depuis
FTL, SAAF, LT, DMOP et EVTF ; son biais par circuit est corrige sur les sept jours initiaux,
puis reste fixe. Les deux branches ont un poids fixe de 50 % chacune.

La dispersion fournie est l'ecart-type des neuf combinaisons croisees de membres, soit
0,5 * sqrt(variance_branche_world + variance_branche_contexte). Ce n'est ni neuf modeles
independants, ni une garantie d'erreur, ni un intervalle de confiance calibre. La recurrence
n'a pas encore demontre de gain externe propre dans les ablations historiques.

Le rapport final, la demonstration visuelle et la soutenance restent a terminer.

## Reproductibilite mesuree le 14 novembre

Deux executions completes de train.py ont produit des parametres ET pretraitements
identiques pour les 15 checkpoints dans l'environnement de verification. Le dossier
livre est issu de la premiere de ces executions. Son RMSE exact est 0,09127825323119007.
Les poids historiques produisaient 0,0913080645662246 dans cet environnement. L'ecart
absolu de RMSE vaut 0,0000298113. Les predictions historiques et reentrainees ne sont
pas identiques (ecart RMS 0,0004173, maximum ponctuel 0,118946) : la cause precise
de cette difference entre anciens et nouveaux entrainements n'a pas ete isolee.
Ne pas promettre d'identite entre versions, processeurs ou plateformes differentes.
La reproduction Windows du dossier livre reste a effectuer. Les details, empreintes
et versions sont conserves dans experiments/delivery_checks.json.
