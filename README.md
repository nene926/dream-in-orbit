# dream-in-orbit
Simulation des courants électriques d’un satellite par un world model.

## Candidat retenu — 12 novembre 2026

Architecture figee : ensemble GRU avec specialistes denses sur NPWD2451 et NPWD2851.
RMSE officiel annee2 rapporte par l'utilisateur : **0,099301**, soit 4,78 % de mieux que
le GRU precedent et 6,10 % de mieux que la constante. Parametres et statut des poids :
[fiche du candidat](experiments/candidat_retenu.json).

**Finalisation en cours** : les poids `models/world_dense` sont encore uniquement sur
le poste de l'utilisateur au dernier controle GitHub. La commande sans `--model_dir`
utilise encore l'ancien ensemble ; employer explicitement `--model_dir models/world_dense`.
Le reentrainement complet du candidat reste a verifier. Aucun score de test cache disponible.

## Reference neuronale precedente — 11 novembre 2026

[Installation, protocole, résultats et explications du code](WORLD_MODEL.md).

La branche de travail propose un ensemble de trois GRU résiduels : RMSE de
validation **0,104287**. L’ablation des trois MLP appariés sans mémoire obtient
**0,104263** : la mémoire n’a pas encore démontré de gain externe.

```bash
python train.py --train_dir data/annee1
python predict.py --test_dir DOSSIER --out predictions.csv
```

Les poids sont dans `models/world_model/`. Installation préalable et détail du
kit dans [WORLD_MODEL.md](WORLD_MODEL.md). L’ancienne baseline constante utilise
désormais `predict_constant.py`. Les autres expériences restent disponibles.

Les tests GitHub utilisent des données synthétiques pour vérifier le logiciel ;
les scores scientifiques sont mesurés séparément sur le kit fourni.

## Expériences : consulter avant de relancer

[Registre central des essais, scores, hypothèses et commandes](experiments/README.md).

| Essai | Périmètre | Résultat |
|---|---|---:|
| Constante | annee2 | 0,105753 |
| Ridge FTL | annee2 | 0,104479 |
| Ridge + boosting sélectionné sur 2551 | annee2 | 0,103888 |
| MLP v1 | annee2 | 0,104612 |
| GRU v1 | annee2 | 0,119397 |
| Ensemble GRU résiduel | annee2, reproduit sous Windows en inférence | 0,104287 |
| Ensemble MLP apparié sans mémoire | annee2 | 0,104263 |
| FTL / thermique / LT complet | Moyenne de 3 RMSE internes agrégés | 0,136262 / 0,131716 / 0,135725 |
| Préparation solaire brute | annee1, couverture de grille complète | 16 488 heures ; pas de score prédictif |
| Dense spécialisé inspiré de la troisième équipe | Deux blocs internes, 2451 et 2851 | 2451 : 0,330400 ; 2851 : 0,162081 (interne) |

Le résultat thermique dépend de la graine et de la période. Les scores internes ne se
comparent pas directement au score annee2. Le dernier essai ne doit pas être présenté
comme une reproduction exacte de la solution historique.

```bash
python run_experiment.py --list
python run_experiment.py dense_specialise --features solaire --seed 42
```

Les anciens scripts autonomes sont centralisés dans `experiments/scripts/history/`.
Les résultats sont conservés pour le rapport ; les modules utilisés par le simulateur
restent à la racine. Mettre à jour ce résumé après chaque essai terminé, sans remplacer
un ancien score ni omettre un échec.

### Candidat dense specialise (11 novembre 2026)

Resultats locaux rapportes par l'utilisateur : architecture inspiree de shelfwise, meilleur RMSE agrege interne 0.330400 sur NPWD2451 et 0.162081 sur NPWD2851. Le premier bloc retient une constante : generalisation non demontree. Voir [le registre](experiments/README.md) pour les scores et commandes.

`python run_experiment.py finaliser_dense` cree `models/world_dense` depuis le modele actuel sans ecraser celui-ci. `predict.py --model_dir models/world_dense` utilise ce candidat. Score annee2 rapporte par l'utilisateur : **0,099301** (530 409 valeurs sur 16 073 heures).

Reentrainement complet en une commande : `python train.py --dense --train_dir data/annee1 --out_dir models/world_dense_retrained`. Ce chemin reentraine aussi le world model de reference. Il est plus long que le refit des seuls specialistes.

### Recherche supplementaire — 12 novembre 2026

Essai neuronal FTL + solaire + commandes DMOP + ombre : RMSE officiel **0,106702**, moins bon que 0,099301 (degradation 7,45 %). Objectif de baisse de 30 % non atteint. Candidat conserve. [Sources, protocole et echec documente](experiments/RECHERCHE_THERMIQUE.md).

### Nouveau candidat diversifie — 12 novembre 2026

**RMSE officiel mesure par l'assistant : 0,092041** (530409 valeurs), contre 0,099301 rapporte sous Windows pour le candidat precedent. Moyenne fixe 50/50 du candidat et d'un MLP DMOP/solaire/ombre calibre sur power_init. Gain 7,31 %, pas 30 %. Poids de la nouvelle branche inclus ; reproduction Windows et integration officielle encore a faire. [Methode, commandes, limites](experiments/ENSEMBLE_DIVERSIFIE.md). Aucun ancien poids remplace.

### Verification avec trois graines — 13 novembre 2026

Nouveau meilleur RMSE de developpement mesure : **0,091308**. Branche de contexte moyenne sur les graines 42/43/44, 30 epoques chacune, calibration individuelle sur les sept jours autorises ; melange global toujours fixe a 50/50. Gain 0,80 % vs 0,092041 et 8,05 % vs 0,099301. Poids disponibles dans `models/context_ensemble/`. Dix tests techniques passent ; reproduction Windows en attente. Cette mesure ne demontre pas la generalisation au test cache.
