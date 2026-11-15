# Dossier de rendu

## Ouvrir

- demo.html : ouvrir directement dans un navigateur, hors connexion. Sélection du circuit et de la fenêtre ; courbes réelles, prédites et dispersion.
- rapport_ablation.pdf : rapport de deux pages, prêt à relire et à joindre.
- FICHES_DONNEES.md : fiches des six sources, limites et prévention des fuites.
- SOUTENANCE.md : déroulé de cinq minutes et questions à préparer.
- erreurs_circuits.csv, erreur_par_horizon.csv, metriques.json : chiffres calculés sur la prédiction finale.

## Reproduire sur Windows

Sur la branche codex/neural-baseline-ci, après Fetch/Pull :

```powershell
.\.venv\Scripts\python.exe predict.py --test_dir validation/test --out validation/pred_final.csv --uncertainty_out validation/spread_final.csv
.\.venv\Scripts\python.exe evaluate.py --pred validation/pred_final.csv --verite validation/verite_horaire.csv --heures validation/test/heures_a_predire.csv
```

Référence Linux : RMSE 0,091278, 530409 cellules. Envoyer tout écart à analyser ; ne pas réentraîner pour le faire disparaître.

Pour régénérer le rendu depuis ces fichiers :

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib reportlab
.\.venv\Scripts\python.exe build_rendu.py --pred validation/pred_final.csv --spread validation/spread_final.csv
```

La génération du rendu ne change aucun poids. Les fiches et la trame orale sont des documents rédigés séparément.

## Statut réel

- Modèle, poids, commande de prédiction, commande d'entraînement complet : présents.
- Rapport, fiches, démo et analyse finale : préparés.
- Réentraînement Linux : deux exécutions identiques documentées ; onze tests techniques historiques.
- Reproduction Windows : non confirmée par l'utilisateur à la création de ce rendu.
- Soutenance : à préparer personnellement ; les assistants ne remplacent pas la compréhension du code.
- Branche main : non fusionnée automatiquement. Soumettre la branche de travail correcte, ou valider sa fusion avant de transmettre un lien main.
- Bonus pilote : non réalisé ; secondaire face aux livrables obligatoires.
- Test caché : jamais disponible, aucun classement garanti.

Les données de télémétrie brutes ne sont pas publiées. La démo embarque des fenêtres de validation et des statistiques dérivées dans le dépôt privé existant.
