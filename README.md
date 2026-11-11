# dream-in-orbit
Simulation des courants électriques d’un satellite par un world model.

## Prototype neuronal — 11 novembre 2026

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
