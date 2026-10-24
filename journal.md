# Journal de bord — Dream in Orbit

## 20 octobre 2026 — Installation et première exploration

### Objectif du projet

Prédire les courants moyens horaires de 33 circuits d’un satellite à partir de son planning, de son contexte et de sept jours de mesures initiales. Après cette initialisation, les véritables courants futurs ne doivent pas être utilisés pour produire les prédictions.

### Travail réalisé

- Création et connexion du dépôt GitHub à la plateforme Intelligence Lab.
- Mise en place du dossier local avec GitHub Desktop et ouverture dans VS Code.
- Organisation des données dans `data/annee1` et `data/annee2`.
- Configuration du `.gitignore` pour exclure les données, la validation et l’environnement Python.
- Création d’un environnement `.venv` et installation de pandas, NumPy et Matplotlib.
- Correction d’une erreur de copie : les fichiers macOS commençant par `._` ne sont pas les véritables scripts.
- Exécution réussie de `make_validation.py`.

La validation contient **16 319 heures à prédire**, du **17 juillet 2010 à 01:00 UTC au 26 mai 2012 à 23:00 UTC**.

### Exploration des données

Création de `exploration.py` pour lire les 10 000 premières mesures d’`annee1/power.csv`, convertir les dates, afficher des statistiques et tracer trois circuits.

L’échantillon couvre environ 89 heures, du 22 au 25 août 2008. Aucune valeur manquante n’a été détectée dans les trois circuits étudiés sur cet échantillon.

| Circuit | Observation |
|---|---|
| `NPWD2402` | Faible dispersion relative autour de sa moyenne sur l’échantillon. |
| `NPWD2532` | Oscillations fréquentes des moyennes horaires et chute importante le 25 août. |
| `NPWD2561` | Sur les six premières heures, basculements répétés entre un niveau bas proche de 0,004 et un niveau haut proche de 0,74–0,75. |

### Ce que j’ai compris

- Un DataFrame est un tableau manipulé avec pandas.
- `ut_ms` contient des dates exprimées en millisecondes depuis le 1er janvier 1970 UTC.
- `resample("1h").mean()` regroupe les mesures par heure et calcule leur moyenne.
- Les statistiques des mesures brutes et celles des moyennes horaires sont différentes.
- Une moyenne horaire peut masquer des basculements brusques entre deux niveaux.
- L’échelle verticale influence fortement l’impression visuelle de variabilité.
- Un courant se mesure en ampères ; une tension se mesure en volts. L’unité exacte des données reste à confirmer dans leur documentation.
- La part du temps passée au niveau haut permet d’expliquer la moyenne d’un signal à deux niveaux.

Exemple : 45 minutes à 0,74 et 15 minutes à 0,004 donnent une moyenne de 0,556.

### Limites et hypothèses

Les formes ressemblant à des « W » ne suffisent pas à démontrer une périodicité. La fonction physique des circuits et les causes des variations ne sont pas encore établies.

La comparaison visuelle ne permet pas de conclure à une absence de corrélation entre circuits. Les observations portent sur un court échantillon et ne décrivent pas encore toute la période.

### Prochaine étape

Construire une baseline constante pour les 33 circuits, calculée à partir des données d’entraînement, puis produire les prédictions aux heures demandées et mesurer le RMSE avec `evaluate.py`.

Aucun modèle n’a encore été entraîné et aucun score de prédiction n’a encore été obtenu.

## 20 octobre 2026 — Deuxième session : première baseline évaluée

### Objectif
Construire une prédiction simple pour disposer d’un score de référence avant de développer des modèles plus complexes.

### Travail réalisé
- Création de `train_baseline.py` : lecture de toute la période `annee1`, calcul des moyennes horaires, puis d’une moyenne par circuit.
- Sauvegarde des 33 constantes dans `models/baseline.json`.
- Création de `predict.py`, avec les options `--test_dir` et `--out`.
- Génération d’une prédiction constante par circuit pour chacune des heures demandées.
- Évaluation avec le script officiel `evaluate.py`.

### Résultats

| Indicateur | Résultat |
|---|---:|
| Heures d’entraînement observées | 16 456 |
| Circuits prédits | 33 |
| Heures prédites | 16 319 |
| Heures évaluées avec vérité disponible | 16 073 |
| Valeurs évaluées | 530 409 |
| **RMSE de référence** | **0,105753** |

Les heures sans vérité disponible ne sont pas notées, mais les prédictions couvrent toutes les heures demandées.

### Notions abordées
- **Baseline** : méthode simple servant de référence pour mesurer les améliorations.
- **Entraînement** : ici, calculer les 33 constantes à partir des données d’entraînement.
- **Prédiction** : réutiliser ces constantes sur une autre période.
- **Validation** : comparer les prédictions aux mesures réelles sans utiliser ces réponses pour produire les prédictions.
- **RMSE** : racine de la moyenne des erreurs au carré. Plus il est faible, mieux c’est ; ce n’est pas un pourcentage.
- **Agrégation horaire** : chaque sortie représente le courant moyen d’une heure, et non une mesure instantanée.
- **Checkpoint** : sauvegarde d’un modèle et, selon son contenu, de l’état nécessaire pour reprendre son entraînement.

### Limites de la baseline
Le modèle prédit toujours la même valeur pour un circuit. Il n’utilise ni le planning, ni le contexte, ni les sept jours initiaux, ni une mémoire du passé.

Ce n’est donc pas encore le réseau de neurones demandé pour le rendu. Le score global ne permet pas non plus d’identifier les circuits ou les périodes où les erreurs sont les plus importantes.

### Calcul local et cloud
Le travail actuel fonctionne sur mon ordinateur. Colab ou Kaggle pourront devenir utiles pour accélérer les entraînements de réseaux si leur durée limite les expériences. Un GPU n’est pas nécessaire pour cette baseline.

### Prochaine étape
Analyser les erreurs par circuit et dans le temps : calculer le biais moyen, la MAE et le RMSE, puis tracer les prédictions face à la réalité. Utiliser ce diagnostic pour choisir une amélioration à tester.

## 21 octobre 2026 — Séance 1 : analyse des erreurs

### Travail réalisé

Création de deux scripts :

- `analyse_erreurs.py` : calcul du biais, de la MAE, du RMSE et de la contribution à l’erreur quadratique pour chaque circuit ; visualisation des prédictions face à la réalité.
- `compare_periodes.py` : comparaison des distributions sur l’entraînement, les 14 premiers jours de validation et la validation complète.

Le RMSE recalculé correspond au score officiel : **0,105753**.

### Résultats principaux

Trois circuits représentent **70,43 % de l’erreur quadratique totale** :

| Circuit | Contribution | Diagnostic |
| NPWD2551 | 36,41 % | Moyennes d’entraînement et de validation proches, mais fortes variations que la constante ne reproduit pas. |
| NPWD2451 | 24,79 % | Les deux premières semaines sont plus basses et moins dispersées que la validation complète. |
| NPWD2851 | 9,23 % | Hausse du niveau moyen en validation et forte diminution des heures proches de zéro. |

Les 14 premiers jours ne suffisent donc pas à décrire le comportement de toute la validation.

### Notions clarifiées

- Un biais faible peut cacher de grandes erreurs positives et négatives qui se compensent.
- L’écart-type mesure la dispersion, pas la vitesse des variations.
- L’intervalle moyenne ± écart-type ne contient pas automatiquement la majorité des observations.
- Le quantile à 90 % est un seuil sous lequel se trouvent environ 90 % des valeurs.
- La moyenne minimise l’erreur quadratique des prédictions constantes ; la médiane minimise leur erreur absolue.
- Pour une constante, la MSE se décompose en variance des valeurs et biais au carré.

### Hypothèse à tester

Les régimes de courant pourraient être associés aux opérations planifiées : modes de pointage et communications. Exploiter ces informations pourrait améliorer la prédiction par rapport à une constante globale.

### Prochaine étape

Inspecter `ftl.csv`, comprendre ses intervalles et préparer leur transformation en variables horaires. Les relations seront apprises sur l’entraînement puis évaluées sur la validation, sans utiliser les réponses de validation pour ajuster les paramètres.

**### Séance 2 — Transformer le planning du satellite en données horaires**

**Objectif :** préparer les informations du fichier `ftl.csv` pour améliorer notre baseline constante, dont le RMSE de référence est **0,105753**.

**### 1. Comprendre et vérifier le planning**

Le fichier FTL décrit des intervalles d’activité : début, fin, mode du satellite et indicateur de communication.

Sur les données d’entraînement, nous avons observé :

\- **19 571 intervalles**, sans durée nulle ou négative.
\- **Aucun doublon exact.**
\- **695 chevauchements détectés** avec des modes différents.
\- **178 comparaisons** présentant des indicateurs de communication différents.
\- **15 trous internes de couverture**, représentant environ **23,623 heures**.

Les premiers chevauchements examinés concernent notamment `EARTH` et `RADIO_SCIENCE`. Ils ne suffisent pas à conclure que les données sont erronées : plusieurs descriptions d’activité peuvent se superposer.

**### 2. Choisir comment représenter ces informations**

Nous avons choisi de conserver les informations disponibles sans attribuer arbitrairement la priorité à un mode.

Pour chaque heure, nous calculons :

\- La **fraction de temps couverte par chaque mode**.
\- La fraction couverte par une indication de communication active ou inactive.
\- La fraction présentant simultanément des indications de communication contradictoires.
\- La fraction sans couverture du planning.
\- La fraction couverte par un mode absent de l’entraînement.

Les intervalles d’un même mode sont fusionnés avant le calcul pour éviter de compter deux fois une même durée.

**Exemple :** `mode_EARTH = 0,75` signifie que le mode EARTH couvre 45 minutes de l’heure. Il s’agit d’une proportion de durée, pas d’une probabilité.

Comme plusieurs modes peuvent se superposer, la somme des fractions des modes peut dépasser 1.

**### 3. Créer les tableaux horaires**

Nous avons utilisé :

\- `features_ftl.py` pour transformer les intervalles en proportions horaires.
\- `prepare_ftl.py` pour appliquer cette transformation à l’entraînement et à la validation.

Résultats :

\| Indicateur                                      \| Entraînement \| Validation \|
\| ----------------------------------------------- \| ------------ \| ---------- \|
\| Nombre d’heures                                 \| 16 456       \| 16 319     \|
\| Nombre de colonnes, timestamp compris           \| 20           \| 20         \|
\| Heures touchées par une absence de couverture   \| 40           \| 0          \|
\| Heures touchées par un conflit de communication \| 128          \| 7          \|
\| Heures contenant un mode inconnu                \| 0            \| 7          \|

Fichiers produits :

\- `data/processed/ftl_train.csv`
\- `validation/ftl_validation.csv`

**Attention :** 40 heures touchées par une absence de couverture ne signifient pas 40 heures entièrement manquantes. Une interruption de quelques secondes suffit à faire compter une heure.

Les 7 heures avec un mode inconnu en validation contiennent un mode absent de l’entraînement. Cette situation est explicitement représentée dans les données.

**### 4. Ce que j’ai appris**

\- Un planning par intervalles doit être transformé pour correspondre à des prédictions horaires.
\- Compter les intervalles ne permet pas de connaître le temps passé dans chaque activité.
\- Une absence d’information ne signifie pas une absence d’activité.
\- Les chevauchements nécessitent un traitement pour éviter les doubles comptes.
\- La préparation doit fonctionner de la même manière sur l’entraînement et sur les nouvelles données.

**Bilan :** les variables horaires issues du FTL sont prêtes. Nous n’avons pas encore entraîné de modèle utilisant ces variables, donc nous ne savons pas encore si elles améliorent le RMSE.

## Séance du 24 octobre — Première régression et spécialisation des circuits

### Objectif

Tester si le planning horaire FTL permet de prédire les courants plus
précisément que notre baseline constante, puis identifier les circuits
sur lesquels concentrer les prochains efforts.

### Travail réalisé

- Entraînement d’une régression Ridge utilisant les 19 variables FTL.
- Apprentissage de coefficients distincts pour chacun des 33 circuits.
- Prédiction et évaluation sur la période de validation.
- Comparaison des erreurs circuit par circuit.
- Analyse du courant de NPWD2551 selon les activités, sur l’entraînement.

### Résultats globaux

| Modèle | RMSE de validation |
| :--- | ---: |
| Baseline constante | 0,105753 |
| Ridge avec FTL | 0,104479 |

Le RMSE diminue de 0,001274, soit environ 1,20 %.
Le gain est faible et ne concerne pas uniformément les circuits.

### Résultats des circuits prioritaires

| Circuit | RMSE constante | RMSE Ridge | Évolution du RMSE |
| :--- | ---: | ---: | ---: |
| NPWD2551 | 0,366586 | 0,341885 | −6,74 % |
| NPWD2451 | 0,302445 | 0,311648 | +3,04 % |
| NPWD2851 | 0,184585 | 0,188663 | +2,21 % |

Ces trois circuits représentent encore 69,29 % de l’erreur quadratique
de Ridge. NPWD2531 se dégrade également : son RMSE augmente de 10,05 %.

Ridge produit 2 030 prédictions négatives, dont 311 sur NPWD2551.
Le minimum prédit pour ce circuit est −0,092460.

### Observations sur NPWD2551

Nous avons étudié les heures dont au moins 80 % de la durée sont
couverts par un mode donné.

| Groupe | Heures | Courant moyen | Part proche de zéro |
| :--- | ---: | ---: | ---: |
| Toutes les heures | 16 456 | 0,2790 | 52,10 % |
| EARTH | 7 204 | 0,0960 | 79,39 % |
| RADIO_SCIENCE | 649 | 0,0031 | 97,69 % |
| WARMUP | 796 | 0,5528 | 32,66 % |
| D4PNPO | 130 | 0,6305 | 17,69 % |

« Proche de zéro » correspond ici à un courant inférieur à 0,01.
Cela ne prouve pas que le circuit est physiquement éteint.

Les groupes peuvent se chevaucher. Leurs effectifs ne doivent pas
être additionnés. Les modes très rares ne permettent pas de tirer
des conclusions solides.

### Hypothèses

1. Le FTL contient une information utile pour NPWD2551.
   La baisse de son RMSE avec Ridge soutient cette hypothèse.

2. Des seuils et des interactions entre variables pourraient mieux
   représenter ses régimes de courant qu’une formule linéaire.
   Cette hypothèse reste à tester.

3. Les fortes variations restantes pourraient dépendre du Soleil,
   des éclipses, des commandes ou des activités précédentes.
   Les expériences actuelles ne permettent pas de les départager.

4. NPWD2451 et NPWD2851 pourraient nécessiter d’autres informations
   ou une autre représentation. Leur dégradation ne démontre pas
   que le planning est inutile.

### Notions clarifiées

- Un gain global peut masquer des dégradations sur certains circuits.
- La contribution à l’erreur globale repose sur les erreurs au carré.
- Réduire de 40 % le RMSE des trois circuits dominants de la baseline,
  sans modifier les autres, réduirait le RMSE global d’environ 25,9 %.
- Une expérience sans historique ne teste pas la mémoire du système.
- Une association entre activité et courant ne prouve pas une causalité.
- Une spécialisation doit apprendre sur l’entraînement, sans utiliser
  les consommations futures de validation pour corriger les prédictions.

### Prochaine expérience

Entraîner un gradient boosting sur NPWD2551 avec les mêmes variables FTL.
Conserver les prédictions Ridge pour les 32 autres circuits afin
d’isoler l’effet de cette modification.

Références à battre :
- RMSE NPWD2551 : 0,341885.
- RMSE global : 0,104479.

Aucun résultat de boosting n’est encore disponible.

### Direction du projet

Après cette comparaison :
- Ajouter le contexte solaire et les éclipses.
- Construire une première baseline neuronale.
- Introduire ensuite la mémoire et mesurer la dérive en simulation.

Le modèle final devra être un réseau de neurones.
Les modèles classiques servent à établir des références et à tester
rapidement nos hypothèses.


## Séance du 24 octobre — Sélection du boosting et ajout du contexte solaire

### Objectifs

- Tester la régularisation du gradient boosting.
- Sélectionner ses paramètres sur une validation chronologique interne.
- Mesurer l’apport du contexte solaire pour les circuits prioritaires.

### 1. Comparaison des configurations de boosting

Découpage d’annee1 :
- Entraînement : 13 164 premières heures.
- Validation interne : 3 292 dernières heures.
- Début de validation : 22 février 2010 à 18 h UTC.

Trois configurations ont été comparées sur NPWD2551 :
- A : toutes les lignes et toutes les variables.
- B : sous-échantillonnage de 80 % des lignes.
- C : sous-échantillonnage des lignes et sélection aléatoire des variables.

| Configuration | Nombre d’arbres sélectionné | RMSE interne |
| :--- | ---: | ---: |
| Ridge | — | 0,384215 |
| A | 37 | 0,365960 |
| B | 33 | 0,366560 |
| C | 40 | 0,365891 |

Les trois boostings battent Ridge sur cette période.
L’écart entre A et C est trop faible pour démontrer un bénéfice robuste
du sous-échantillonnage.

Nous avons retenu A à 37 arbres comme candidat de référence.

### 2. Vérification sur annee2

Après réentraînement sur tout annee1 :

| Modèle | RMSE NPWD2551 | RMSE global |
| :--- | ---: | ---: |
| Ridge | 0,341885 | 0,104479 |
| Boosting sélectionné sur 2551 + Ridge ailleurs | 0,335884 | 0,103888 |

La sélection interne a débouché sur une amélioration sur annee2.
Le meilleur RMSE global actuel est 0,103888, contre 0,105753
pour la baseline constante initiale.

### 3. Préparation du contexte solaire

Deux fichiers ont été exploités :

- ltdata.csv : six variables journalières associées aux heures du même
  jour UTC, notamment distances et durées d’éclipse.
- saaf.csv : moyenne et écart-type horaires de sa, sx, sy et sz,
  accompagnés d’indicateurs de couverture.

Points de vigilance :
- SAAF présente des interruptions atteignant 157 minutes en validation.
- Les moyennes sont calculées sur les observations disponibles,
  sans pondération exacte par la durée.
- Les définitions et unités SAAF restent à confirmer avant toute
  transformation trigonométrique.
- Les données absentes sont remplacées par les médianes apprises
  uniquement sur le bloc d’entraînement.
- La durée journalière d’éclipse ne situe pas précisément les éclipses
  dans la journée.

### 4. Premier essai avec contexte sur annee2

Avec le même boosting à 37 arbres, l’ajout conjoint de LT et SAAF
dégrade les résultats :

- RMSE NPWD2551 : 0,335884 → 0,351316.
- RMSE global : 0,103888 → 0,105423.

Cette configuration n’a donc pas remplacé notre meilleure référence.

### 5. Ablation sur la validation interne

Nous avons comparé quatre groupes d’entrées, avec les mêmes réglages
et les mêmes heures pour chaque circuit.

| Circuit | FTL | FTL + LT | FTL + SAAF | FTL + LT + SAAF |
| :--- | ---: | ---: | ---: | ---: |
| NPWD2551 | 0,365960 | 0,288821 | 0,351715 | 0,280966 |
| NPWD2451 | 0,283724 | 0,266730 | 0,289769 | 0,277940 |
| NPWD2851 | 0,147255 | 0,168454 | 0,155097 | 0,167197 |

Résultats :
- 2551 : gain interne de 23,22 % avec toutes les entrées.
- 2451 : gain interne de 5,99 % avec FTL + LT.
- 2851 : le FTL seul reste meilleur.

### Conclusions et hypothèses

- L’utilité des variables dépend du circuit.
- Le sous-échantillonnage peut régulariser un modèle, mais ne garantit
  ni l’absence de surapprentissage ni un meilleur score.
- Une forte amélioration interne ne garantit pas une amélioration
  sur la période suivante.
- Sur 2551, le contraste entre validation interne et annee2 suggère
  des relations insuffisamment stables entre périodes.
- Sur 2851, le contexte améliore l’ajustement à l’entraînement mais
  dégrade la validation.

Ces observations ne prouvent pas que les variables solaires sont
inutiles ni que le surapprentissage explique seul les dégradations.

### Prochaines étapes

1. Vérifier la stabilité de l’apport du contexte sur une autre coupure
   chronologique interne, sans multiplier les essais sur annee2.
2. Finaliser une première sélection d’entrées.
3. Construire une baseline neuronale pour les 33 circuits.
4. Ajouter ensuite événements, commandes et mémoire.
5. Évaluer la simulation autonome, la dérive et l’incertitude.

Le GPU n’est pas nécessaire pour les expériences actuelles.
Son intérêt sera évalué lors des entraînements neuronaux séquentiels.