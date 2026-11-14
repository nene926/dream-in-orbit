# Registre des experiences

Avant un essai : lire ce registre, fixer l'hypothese, la periode, la graine et les entrees.
Apres un essai : conserver protocole, courbes et scores ; ajouter le resultat ici et
le resume dans le README racine. Ne pas choisir une graine sur annee2.

## Resultats externes — annee2, evaluateur officiel

| Experience | RMSE global | Provenance / conclusion |
|---|---:|---|
| Constante | 0,105753 | Console utilisateur, reference initiale |
| Ridge FTL | 0,104479 | Console utilisateur |
| Ridge + boosting selectionne sur 2551 | 0,103888 | Console utilisateur, meilleure reference classique |
| Ridge + boosting contexte sur 2551 | 0,105423 | Console utilisateur, regression de performance |
| MLP v1 | 0,104612 | `neural_v1/`, sans memoire |
| GRU v1 | 0,119397 | `world_model/scores.csv`, surestimation notamment de 2551 |
| GRU residuel graine 42 | 0,104792 | `world_model/scores.csv` |
| Ensemble GRU 42/43/44 | 0,104287 | Poids fournis ; inference Windows reproduite par utilisateur |
| Ensemble des MLP apparies sans memoire | 0,104263 | Ablation ; gain externe de la memoire non demontre |

Les scores internes ci-dessous ne sont PAS comparables directement a ce tableau.

## Contexte neuronal — deux blocs d'annee1, trois graines

Source : sorties console transmises par l'utilisateur le 11 novembre 2026.
Scripts locaux : `experience_contexte_neuronal.py`, `verifier_contexte_graines.py`.
Ils n'etaient pas encore presents sur GitHub lors de la centralisation : les conserver
et les committer avant de les deplacer. Le lanceur les detecte a la racine s'ils existent.

| Graine | FTL | FTL thermique | FTL LT complet |
|---|---:|---:|---:|
| 42 | 0,136176 | 0,129485 | 0,135602 |
| 43 | 0,136062 | 0,138078 | 0,138078 |
| 44 | 0,136549 | 0,127585 | 0,133493 |
| Moyenne des RMSE | 0,136262 | 0,131716 | 0,135725 |

Chaque case par graine agrege les erreurs carrees des blocs 60-80 et 80-100 %.
La derniere ligne moyenne ces RMSE : ce n'est pas le score d'un ensemble de predictions.
Le thermique gagne sur deux graines, mais degrade la moyenne du second bloc.
Nombreuses epoques zero : aucune amelioration retenue par rapport a la moyenne initiale.
Ne pas relancer a l'identique ; prochain test doit ajouter une information ou diagnostiquer les pertes.

## Preparation solaire — executee localement par l'utilisateur

`prepare_physique.py` : 16 488 heures, 10 colonnes, couverture de la grille minute 1,0,
aucune valeur manquante sur annee1. Indicateurs non corriges des eclipses, pas de score
predictif. Cette couverture ne prouve pas l'exactitude de la reconstruction thermique.
Le CSV `data/processed/physique_train.csv` reste local et exclu de GitHub.

## DENSE-01 — execute par l’utilisateur, resultats ci-dessous

Commande :
```bash
python run_experiment.py dense_specialise --features solaire --seed 42
```

Hypothese : des reseaux par circuit utilisant le contexte solaire et ses historiques
peuvent surpasser un petit reseau sur les memes entrees. Circuits 2451 et 2851.
Deux blocs chronologiques 60-80 et 80-100 %, exclusion initiale de 169 heures de notation.
Deux architectures par circuit : petit 64/64 et adaptation de la troisieme equipe.
Huit entrainements ; max 80 epoques, patience 12, graine 42, AdamW 3e-4.
Normalisation et imputation apprises uniquement sur le bloc passe ; sortie lineaire
pendant l'apprentissage et courants negatifs ramenes a zero pour la mesure.
Courbes train/validation et scores par circuit sauvegardes automatiquement.

Sortie : `dense_specialise/solaire_seed_42/`. Le script refuse d'ecraser une experience
terminee. Decision du 11 novembre : pas de nouvelle ablation ; passage au candidat fixe.
Pas d'annee2 a cette etape et aucun remplacement du simulateur final.

Source primaire : [code de shelfwise](https://github.com/shelfwise/Mars-Express-Challenge/blob/master/nn_models_2451_2851.py).
Largeurs et dropout repris : 2451 = 64/128/128/256/256/256, dropout 0,2 ;
2851 = 128/128/128, dropout 0,5. Adaptations explicites : PReLU au lieu de SReLU,
standardisation de la cible au lieu du facteur 1000, AdamW, arret precoce et nos
propres variables. Les variables DMOP/EVTF de leur solution ne sont pas encore incluses.
Ce n'est donc ni une reproduction exacte, ni une promesse de leur score historique.

## Organisation

- `scripts/dense_specialise.py` : nouvel essai actif.
- `scripts/history/` : anciens scripts de diagnostic et boosting preserves, retires de la racine.
- Les dossiers de resultats historiques restent en place.
- Les modules importes par train/predict restent a la racine pour conserver la compatibilite.
- `diagnostic_contexte.txt` a ete supprime du suivi : sortie regenerable, historique Git conserve.

Lister les experiences : `python run_experiment.py --list`.
Executer un ancien script : `python run_experiment.py compare_modeles`.
Le lanceur fixe la racine du projet comme repertoire courant ; les chemins relatifs historiques
restent valables. Les anciennes commandes directes des scripts archives sont remplacees
par ce lanceur. Les experiences historiques sklearn necessitent aussi scikit-learn.

### DENSE-01 — retour utilisateur du 11 novembre 2026

FTL + indicateurs solaires bruts et historiques, graine 42. Aucun score annee2 dans cette experience.

| Circuit | Bloc | Petit | Inspire 3e | Epoque retenue inspire 3e |
|---|---|---:|---:|---:|
| NPWD2451 | 60–80 | 0.387284 | 0.387284 | 0 (constante) |
| NPWD2851 | 60–80 | 0.199268 | 0.199268 | 0 (constante) |
| NPWD2451 | 80–100 | 0.264869 | 0.261444 | 13 |
| NPWD2851 | 80–100 | 0.116124 | 0.113301 | 21 |

RMSE agreges par SSE/n : 2451 petit 0.331762 / inspire 0.330400 ; 2851 petit 0.163077 / inspire 0.162081. Les gains sont concentres sur le dernier bloc ; le repli constant du premier bloc masque l'echec des reseaux entraines. Ce classement ne prouve pas la robustesse d'un refit fixe.

Decision : arreter la recherche d'architectures sous contrainte de delai. DENSE-02 est un candidat fixe : inspire_3e, 13/21 epoques, graines 42/43/44, moyenne des predictions ; maintien des 31 autres circuits du world model. Evaluation externe effectuee par l'utilisateur : voir DENSE-02 ci-dessous.

```powershell
.\.venv\Scripts\python.exe run_experiment.py finaliser_dense
.\.venv\Scripts\python.exe predict.py --test_dir validation/test --out validation/pred_world_dense.csv --model_dir models/world_dense --uncertainty_out validation/spread_world_dense.csv
.\.venv\Scripts\python.exe evaluate.py --pred validation/pred_world_dense.csv --verite validation/verite_horaire.csv --heures validation/test/heures_a_predire.csv
```

Les indicateurs solaires sont reconstruits depuis SAAF et LT, avec la meme approximation minute que prepare_physique.py ; les eclipses ne sont pas appliquees. Les historiques concernent le contexte connu, pas les consommations futures. Les specialistes sont des regressions denses sans autoregression ; les 31 autres circuits gardent le GRU autonome. L'ecart-type de trois membres mesure leur desaccord, pas une garantie de couverture probabiliste.

## DENSE-02 — candidat retenu le 12 novembre 2026

Source : console Windows transmise par l'utilisateur, evaluateur officiel ; execution non reproduite par l'assistant.
RMSE = **0,099301**, 530409 valeurs notees sur 16073 heures, 16319 heures predites.
Reference GRU : 0,104287 ; baisse relative 4,78 %. Constante : 0,105753 ; baisse 6,10 %.
Architecture et hyperparametres figes par accord explicite : pas d'agrandissement des reseaux.
Les poids entraines ne figurent pas encore sur GitHub au controle du 12 novembre.
La sauvegarde exacte des poids, leur empreinte et le reentrainement complet restent a verifier.
Annee2 a ete consultee plusieurs fois : il s'agit d'une validation de developpement, pas d'un test independant.
Le gain global ne permet pas de separer l'apport individuel des deux circuits.

## RECHERCHE-01 — thermique et commandes

Execute par l'assistant sur le kit local, graine 42. Internes 0,095730 / 0,064166 ; refit 30 epoques ; officiel annee2 **0,106702** sur 530409 valeurs. Echec externe, +7,45 % de RMSE vs candidat. Aucun changement au modele retenu. [Protocole et sources](RECHERCHE_THERMIQUE.md). Resultats et empreinte du modele dans `recherche_thermique_dmop/`. Les poids de cet essai rejete restent locaux ; code et protocole permettent sa regeneration.

## CALIBRATION-01 et ENSEMBLE-01 — 12 novembre 2026

Calibration selectionnee sur les deux blocs internes : biais entier des sept jours initiaux. Nouveau MLP calibre seul 0,105460 ; reference reentrainee Linux 0,099298 ; moyenne 50/50 fixee avant evaluation **0,092041**. Meme evaluateur, 530409 cellules. Execute par l'assistant sur le kit local ; reproduction utilisateur en attente. Les poids precedents sont conserves. [Details et limites](ENSEMBLE_DIVERSIFIE.md). Ne pas confondre cette amelioration de 7,31 % avec l'objectif de 30 % non atteint.

## ENSEMBLE-02 — verification trois graines, consignee le 13 novembre 2026

Parametres inchanges, graines 42/43/44 fixees avant le test, aucune selection individuelle. Chaque MLP est calibre sur power_init, puis leurs predictions sont moyennees. Melange fixe 50/50 avec world_dense. RMSE officiel **0,091308**, 530409 valeurs sur 16073 heures. Baisse 0,80 % vs ensemble avec une seule graine et 8,05 % vs candidat Windows 0,099301. Dix tests techniques passent. Poids et empreintes sauvegardes ; Windows et test cache non verifies. Ne pas presenter ce seul essai comme preuve de robustesse a toutes les initialisations ou periodes.

## LIVRAISON-01 — 14 novembre 2026

Interface officielle integree, poids autonomes dans models/final, reentrainement complet en une commande. Onze tests techniques passent. Deux reentrainements complets consecutifs ont des parametres et pretraitements identiques sur les 15 checkpoints dans l'environnement Linux de verification. Le premier est livre : RMSE officiel 0,09127825323119007. Les anciens poids donnaient 0,0913080645662246 ; cause exacte de l'ecart historique non isolee, pas de promesse d'identite entre environnements. L'interface de livraison reproduit exactement les predictions du reentrainement retenu. [Details et empreintes](delivery_checks.json), [guide de livraison](../DELIVERY.md). Windows reste a verifier. Aucun changement d'architecture ni selection supplementaire sur annee2.

## DERNIERS-ESSAIS-01 — 14 novembre 2026

Deux pistes rejetees ; livraison inchangee : **0,09127825323119007**, soit 13,69 % de RMSE en moins vs baseline 0,105753. Objectif -20 % : 0,0846024, non atteint.

| Essai | Bloc 60-80 % | Bloc 80-100 % | Decision |
|---|---:|---:|---|
| Biais constant contexte | 0,094409 | 0,063604 | Reference calibration |
| Biais conditionne au planning, regularisation 24 | 0,094275 | 0,063489 | Controle externe 0,091304 : rejet |
| Derniere epoque, ensemble 3 graines | 0,095430 | 0,062580 | Reference moyenne des poids |
| Moyenne epoques 21-30, ensemble 3 graines | 0,096658 | 0,062900 | Rejet interne |

Calibration : correction des residus initiaux selon les modes FTL/communications, avec pente regularisee vers zero. Apprentissage sur les sept jours autorises uniquement. Deux forces fixees (24, 168), choix 24 sur annee1. Controle externe unique : 0,0913044679813966, moins bon que la livraison.

Moyenne des poids : AdamW et architecture inchanges, 30 epoques fixes, moyenne 21-30, graines 42/43/44 sans selection. Les six comparaisons individuelles se degradent aussi. Aucun test sur annee2 pour cette piste.

Regle fixee avant chaque essai : ameliorer chacun des deux blocs internes. Pas de nouvelle recherche de parametres apres resultat. Cela limite la selection opportuniste sans prouver l'absence de surapprentissage : les blocs et annee2 ont deja ete consultes pendant le developpement. Le test cache reste necessaire.

Scripts via run_experiment.py : calibration_regimes_finale, evaluer_calibration_regimes, moyenne_poids_interne. Les deux premiers reutilisent les checkpoints internes de calibration_sept_jours ; le controle externe reutilise validation/pred_release.csv pour isoler la correction. Les checkpoints intermediaires et predictions ne sont pas versionnes. moyenne_poids_interne reentraine ses six reseaux depuis annee1. Les sorties existantes sont preservees.

Inspiration : [Izmailov et al., 2018](https://proceedings.mlr.press/r16/izmailov18a.html). Notre moyenne tardive avec AdamW ne reproduit pas exactement le protocole SWA de cet article.

[Calibration interne](calibration_regimes_finale/resultats.csv), [controle externe](calibration_regimes_finale/evaluation.json), [moyenne des poids](moyenne_poids_interne/resultats.csv). Empreintes verifiees : tous les poids et manifestes de models/final sont inchanges.
