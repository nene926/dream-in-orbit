> Document historique du prototype GRU du 11 novembre. Pour la livraison actuelle, utiliser [DELIVERY.md](DELIVERY.md). Les commandes ci-dessous concernent la variante historique.

# Dream in Orbit — prototype recurrent reproductible

## Resultat du 11 novembre 2026

Evaluation officielle sur `annee2` : **RMSE 0,104287**, 530 409 valeurs notees sur
16 073 heures. Le fichier contient les 16 319 heures demandees et 33 circuits,
sans valeur manquante ni prediction negative.

| Modele | RMSE annee2 |
|---|---:|
| Reference classique anterieure (score rapporte) | 0,103888 |
| MLP v1 | 0,104612 |
| GRU v1 | 0,119397 |
| GRU residuel, graine 42 | 0,104792 |
| Ensemble de trois MLP positifs, poids apparies | 0,104263 |
| Ensemble de trois GRU residuels | 0,104287 |

**L'apport de la memoire au score externe n'est pas demontre.** Les trois MLP
apparies restent tres legerement meilleurs. Le prototype recurrent est conserve
pour son mecanisme de simulation autonome et pour poursuivre des ablations,
pas comme preuve que la recurrence ameliore les predictions. La reference
classique reste meilleure mais ne satisfait pas seule l'exigence neuronale.

## Installation et execution

Depuis la racine du depot, utiliser un environnement Python 3.12. Verification
effectuee sur CPU Linux ; Windows et Python 3.14 ne sont pas testes ici.

```bash
python -m pip install -r requirements-world.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

Placer le kit dans `data/annee1/` et `data/annee2/`. Ne pas publier le kit.
Les petits checkpoints de l'ensemble sont inclus dans `models/world_model/`.

```bash
# Selection interne et reentrainement complet depuis le kit en une commande
python train.py --variant world --train_dir data/annee1 --out_dir models/world_model_retrained

# Evaluation au format officiel
python make_validation.py --annee data/annee2 --out validation
python predict.py --model_dir models/world_model --test_dir validation/test --out validation/pred_world.csv --uncertainty_out validation/spread_world.csv
python evaluate.py --pred validation/pred_world.csv --verite validation/verite_horaire.csv --heures validation/test/heures_a_predire.csv
```

L'option d'incertitude est facultative ; `python predict.py --test_dir DOSSIER
--out predictions.csv` suffit pour le contrat officiel. Le fichier de dispersion
est separe des predictions notees. L'ancienne commande constante est conservee
dans `predict_constant.py`. `evaluate.py` et `make_validation.py` restent intacts.

## Ce que fait le modele

1. `features_ftl.py` transforme les intervalles du planning en fractions horaires.
   Les chevauchements, conflits, modes inconnus et trous sont conserves explicitement.
2. Un MLP 64/64 apprend une reference positive a partir du planning horaire.
   Ses poids sont ensuite figes pendant l'apprentissage du GRU.
3. `modele_gru_residuel.py` calcule une correction avec le planning, le courant
   precedent et une memoire de 32 valeurs. La correction est bornee par
   `0.5 * ecart_type_du_circuit * tanh(sortie)`. Cet ecart-type est appris sur
   l'entrainement uniquement et borne inferieurement a 0,01.
4. La prediction est `max(0, reference + correction)`. La borne limite l'ecart
   au MLP a chaque heure ; elle ne garantit pas l'exactitude ni la stabilite de
   l'etat cache.
5. `reve` assimile les heures disponibles dans les sept jours initiaux. Ensuite,
   le courant precedent vient exclusivement du modele. Les heures intermediaires
   sont simulees meme si elles ne sont pas demandees dans le fichier de sortie.
6. `predict_world.py` moyenne les trois trajectoires (graines 42, 43, 44).
   Chaque membre recycle sa propre prediction, pas la moyenne de l'ensemble.

L'initialisation brute officielle peut toucher partiellement une 169e case horaire.
Seules les mesures fournies dans les sept jours sont utilisees. La validation
interne utilise 168 cases observees puis une heure de transition non notee.
Les heures sans cible restent sur la grille ; leur perte est masquee.

## Protocole de selection

La selection lit uniquement `annee1/power.csv` et `annee1/ftl.csv`. Aucun LT,
SAAF, EVTF ou DMOP n'est encore utilise par ce prototype.

- Deux blocs chronologiques : apprentissage 0-60 %, validation 60-80 % ; puis
  apprentissage 0-80 %, validation 80-100 %. Vocabulaire et normalisation sont
  reappris uniquement sur le passe de chaque bloc.
- Trois candidats fixes : MLP positif, correction GRU avec horizon autonome
  de 24 heures, correction GRU avec horizon autonome de 168 heures.
- Chaque sequence d'apprentissage commence par 24 heures observees. Ensuite,
  les predictions sont recyclees avec retropropagation sur toute la sequence.
- La validation simule tout le bloc futur sans recalage apres l'initialisation.
- Selection par somme des erreurs carrees et nombre de cellules sur les deux
  blocs : MLP 0,136422 ; correction 24h 0,134857 ; correction 168h **0,134403**.
- Le candidat 168h est retenu. Reentrainement sur tout annee1 avec les epoques
  selectionnees sur le dernier bloc : MLP 5 epoques, GRU 3 epoques.
- Sur le bloc 60-80 %, le meilleur MLP est a l'epoque zero : il correspond a
  la moyenne d'entrainement. Les noms MLP ne doivent pas masquer ce resultat.
- Les graines 42/43/44 sont toutes conservees, sans selection sur annee2.

Les gains internes sont optimistes puisque ces blocs servent a la selection.
`annee2` a deja ete consultee dans de nombreuses experiences : ce n'est pas
un test cache independant. Aucun reglage ne peut garantir le score de l'orga.

## Incertitude et courbes

`spread_world.csv` contient l'ecart-type (population, ddof=0) entre trois
predictions. C'est un **desaccord de modeles non calibre**, pas une probabilite
d'erreur ni un intervalle de confiance a 95 %. Des modeles peuvent partager un biais.

Les figures et tableaux sont dans `experiments/world_model/` :

![Reve contre realite](experiments/world_model/reve_realite.png)

![Erreur par blocs de 30 jours](experiments/world_model/derive.png)

Les variations de RMSE dans le temps peuvent venir du regime du satellite autant
que de la derive autoregressive : la courbe seule ne separe pas ces causes.
La fenetre affichee est fixee aux 14 premiers jours, pas choisie pour etre favorable.

Pour regenerer les comparaisons historiques, produire aussi les anciennes
predictions `pred_neural_v1.csv`, `pred_gru_v1.csv`, `pred_gru_residual.csv` avec
leurs checkpoints respectifs, puis lancer `python analyse_world.py`.
Ce diagnostic ne modifie aucun poids. Les checkpoints historiques sont regenerables
avec `neural_pipeline.py`, `train_gru.py` et `experience_gru_residuel.py`.

## Tests et limites du rendu

```bash
python -m unittest discover -s tests -p 'test_*_ci.py' -v
```

Six tests portent sur les contrats : recouvrement FTL, chargement, heures absentes,
initialisation, recyclage des predictions, causalite, borne des corrections,
MLP fige, moyenne/dispersion, ordre des heures et CLI officielle.
GitHub Actions utilise des fixtures synthetiques exclusivement pour ces tests
logiciels. Les modeles scientifiques sont entraines uniquement sur le kit reel.
Les scores reels sont calcules dans l'environnement de travail, pas dans la CI.

La commande `python train.py --out_dir models/world_reproduction` a ete executee
de bout en bout sur le kit reel. Les trois modeles reproduisent exactement les
tenseurs des poids precedents dans cet environnement CPU Linux. Versions et SHA-256
des checkpoints sont consignes dans `experiments/world_model/reproducibility.json`.

Restent a finaliser : rapport d'ablation de deux pages, fiches des donnees,
calibration/limites de l'incertitude, demonstration commentee et soutenance.
La version mesuree apprend sur annee1 ; aucun reentrainement sur annee1+annee2
n'a ete fait. Le bonus pilote n'est pas implemente.

## Comprendre avant la soutenance

- [3Blue1Brown — reseaux de neurones](https://www.3blue1brown.com/lessons/neural-networks/)
  : relier entrees, couches cachees et 33 sorties.
- [3Blue1Brown — descente de gradient](https://www.3blue1brown.com/lessons/gradient-descent/)
  : comprendre perte, derivees et mise a jour des poids.
- [StatQuest — recurrent neural networks](https://www.youtube.com/watch?v=AsNTP8Kwu80)
  : comprendre la memoire et le partage des poids dans le temps.
- [MIT 6.S191 — Deep Sequence Modeling](https://www.youtube.com/watch?v=d02VkQ9MP44)
  : approfondir l'apprentissage des sequences. Lien issu du programme officiel 2026.

Questions a savoir expliquer : pourquoi une coupure chronologique ? Pourquoi
aucune verite apres sept jours ? Pourquoi un modele avec memoire peut-il perdre
contre un MLP ? Pourquoi trois modeles d'accord peuvent-ils tous se tromper ?
