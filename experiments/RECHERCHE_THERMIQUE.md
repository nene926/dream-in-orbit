# Recherche et essai supplementaire — 12 novembre 2026

Objectif utilisateur : reduire le RMSE de 30 % depuis 0,099301, donc atteindre 0,0695107. Cet objectif est un seuil de mesure, pas une garantie.

Sources primaires consultees :
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9130140/ : exposition solaire, ombre et delai depuis les commandes.
- https://github.com/shelfwise/Mars-Express-Challenge : entrees DMOP/EVTF, specialisation ; instabilite des reseaux recurrents rapportee par les auteurs.
- https://dcai.csail.mit.edu/2024/imbalance-outliers-shift/ : changement de distribution.
- https://cs230.stanford.edu/lecture/2/ : analyse des erreurs et evaluation avant deploiement.
- https://kelvins.esa.int/mars-express-power-challenge/results/ : premier historique 0,079164, sur un autre protocole. Aucune comparaison directe avec notre classement.

Hypothese : enrichir les entrees avec les commandes et les eclipses est plus prometteur qu'agrandir simplement le reseau. Implementation independante, aucune donnee ni poids exterieur importe.

## Protocole fixe

MLP 128/128, SiLU, dropout 0,1, 33 sorties. AdamW 0,0003, weight decay 0,001, batch 256, clipping gradient 1. MSE en unites physiques. Graine 42. Au plus 60 epoques, patience 12 sur validation interne. Normalisation et vocabulaire appris sur le passe uniquement. Variables : FTL et solaire du projet, delai/compte/derniere commande pour les 128 commandes les plus frequentes (au moins 10 occurrences dans le bloc passe), ombre et penombre martiennes echantillonnees a la minute, approximation horaire du flux en ombre, historiques 6/24/72 h. Les fenetres manquantes sont imputees depuis le train.

Blocs internes chronologiques 60-80 et 80-100 %, premiers 169 h exclus de notation. Refit complet avec le nombre d'epoques du dernier bloc (30), fixe avant lecture de la verite annee2. Une seule evaluation externe de cette configuration. Ce MLP est un composant de regression du contexte ; il ne recycle pas ses courants et ne remplace pas seul le world model exige.

## Resultats mesures par l'assistant

| Periode | RMSE | Epoque |
|---|---:|---:|
| Interne 60-80 | 0,095730 | 46 |
| Interne 80-100 | 0,064166 | 30 |
| annee2, evaluateur officiel | 0,106702 | refit 30 |

530409 valeurs sur 16073 heures notees. Degradation de 7,45 % par rapport a 0,099301. Seuil de 30 % NON atteint. NPWD2551 : RMSE interne dernier bloc 0,168320, externe 0,395591. Le decalage des periodes reste critique ; les seules mesures ne permettent pas de separer surapprentissage et changement des relations physiques.

Decision : conserver le candidat world_dense a 0,099301. Ne pas choisir des circuits ou des poids de melange apres inspection de ce score externe pour fabriquer un succes. Aucune modification des poids du candidat. Pas de promesse de performance cachee.

Reproduction (dossier de sortie inexistant) :
```bash
python run_experiment.py recherche_thermique_dmop --out_dir experiments/recherche_thermique_dmop_reproduction
python evaluate.py --pred experiments/recherche_thermique_dmop_reproduction/pred.csv --verite validation/verite_horaire.csv --heures validation/test/heures_a_predire.csv
```
