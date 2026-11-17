# Dream in Orbit

Simulation horaire des courants de 33 circuits a partir du planning et des sept jours initiaux.

## Livraison candidate — 14 novembre 2026

**RMSE officiel de validation : 0,091278**, sur 530409 valeurs et 16073 heures notees.
Les 16319 heures demandees sont predites. Score mesure sur annee2 par l'assistant,
pas sur le test cache. Annee2 a ete consultee plusieurs fois pendant le developpement.

La version combine a parts egales :
- un ensemble de trois GRU residuels, avec specialistes denses sur 2451 et 2851 ;
- trois MLP utilisant planning, Soleil, commandes et evenements, calibres sur les sept jours initiaux.

Les poids sont inclus dans **models/final/**, un dossier autonome.
Les anciennes versions sont conservees. Aucun entrainement n'est necessaire pour predire.

## Installer et predire

Environnement de verification : Python 3.12.14, PyTorch 2.15.0+cpu,
NumPy 2.3.5, pandas 2.2.3, CPU Linux.

```bash
python -m pip install -r requirements-world.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python predict.py --test_dir DOSSIER --out predictions.csv
```

Pour la demonstration, ajouter `--uncertainty_out dispersion.csv`.
Cette dispersion est un desaccord entre modeles, pas un intervalle de confiance calibre.

## Reentrainer tout en une commande

Placer le kit dans data/annee1. Ne pas publier les donnees.

```bash
python train.py --train_dir data/annee1 --out_dir models/final_retrained
python predict.py --test_dir DOSSIER --out predictions_retrained.csv --model_dir models/final_retrained
```

Tous les reseaux sont reentraines depuis le kit, sans lecture d'annee2 ni reutilisation des poids fournis.
Un dossier de sortie existant est refuse. Les hyperparametres sont fixes, sans nouvelle selection.

**Deux reentrainements complets consecutifs ont donne les memes parametres et pretraitements
pour les 15 checkpoints dans l'environnement de verification.** La reproduction Windows reste a faire.
Les anciens poids donnaient 0,091308 ; la difference avec le reentrainement est documentee,
et aucune identite entre plateformes n'est promise.

## Verification officielle

```bash
python make_validation.py --annee data/annee2 --out validation
python predict.py --test_dir validation/test --out validation/pred_final.csv
python evaluate.py --pred validation/pred_final.csv --verite validation/verite_horaire.csv --heures validation/test/heures_a_predire.csv
python -m unittest discover -s tests -p "test_*_ci.py" -v
```

Onze tests techniques passent. Les tests synthetiques verifient le logiciel ;
les scores scientifiques sont mesures separement sur le kit.

## Progression mesuree

| Version | RMSE annee2 |
|---|---:|
| Constante initiale | 0,105753 |
| Ridge FTL | 0,104479 |
| Ridge + boosting selectionne sur 2551 | 0,103888 |
| Ensemble GRU residuel | 0,104287 |
| GRU + specialistes denses, console Windows | 0,099301 |
| Ensemble diversifie, une graine de contexte | 0,092041 |
| Ensemble diversifie, trois graines de contexte | 0,091308 |
| Livraison issue du reentrainement complet verifie | **0,091278** |

Les deux dernieres lignes ont la meme architecture et les memes hyperparametres.
Le petit ecart n'est pas un nouveau gain architectural.

## Documentation et prochaines etapes

- [Installation, commandes, architecture et limites](DELIVERY.md)
- [Registre central de toutes les experiences, y compris les echecs](experiments/README.md)
- [Verification, versions et empreintes des poids](experiments/delivery_checks.json)
- [Methode de l'ensemble diversifie](experiments/ENSEMBLE_DIVERSIFIE.md)
- [Historique et ablations du GRU](WORLD_MODEL.md)

`python run_experiment.py --list` liste les experiences ; les anciens scripts autonomes sont
dans experiments/scripts/history. La baseline constante utilise predict_constant.py.
Les variantes historiques d'entrainement restent accessibles avec --variant world ou --variant dense.

Rendu documentaire et demo prepares le 15 novembre : voir ci-dessous. Restent la verification Windows et la preparation personnelle de la soutenance. Le bonus pilote n'est pas realise.

### Derniers essais du 14 novembre

Calibration conditionnee au planning : RMSE 0,091304, rejetee face a 0,091278. Moyenne des poids sur les dix dernieres epoques : degradation sur les deux blocs internes et les trois graines, donc aucun nouveau test sur annee2 pour cette piste. Poids livres inchanges. [Protocoles et resultats](experiments/README.md).

## Rendu du 15 novembre 2026

- [Guide de remise et commandes](rendu/LIRE_AVANT_REMISE.md)
- [Rapport d'ablation de deux pages](rendu/rapport_ablation.pdf)
- [Demo autonome a ouvrir dans un navigateur](rendu/demo.html)
- [Fiches des donnees](rendu/FICHES_DONNEES.md)
- [Trame de soutenance et questions](rendu/SOUTENANCE.md)
- [Erreurs par circuit](rendu/erreurs_circuits.csv) et [par horizon](rendu/erreur_par_horizon.csv)

Le rendu utilise la prediction finale a 0,091278. Les 12 graphiques de comparaison montrent trois circuits a J0/J180/J365/J600, sans selection des meilleures fenetres. La dispersion n'est pas un intervalle de confiance calibre. Regeneration : `python build_rendu.py --pred validation/pred_final.csv --spread validation/spread_final.csv` (matplotlib et reportlab necessaires pour les documents, pas pour l'inference). Aucun poids modifie.
