"""Controle externe unique de la correction selectionnee sur annee1."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features_ftl import H
from experiments.scripts.calibration_regimes_finale import correction
from experiments.scripts.recherche_thermique_dmop import enrichir, infer


def main():
    torch.set_num_threads(2)
    out = Path('experiments/calibration_regimes_finale')
    decision = json.loads((out / 'decision.json').read_text())
    protocol = json.loads((out / 'protocole.json').read_text())
    selected = decision['selected']
    if selected == 'biais_constant':
        raise ValueError('Aucun candidat valide en interne')
    strength = protocol['variants'][selected]
    directory = Path('validation/test')
    raw = pd.read_csv(directory / 'power_init.csv')
    start = int(raw.ut_ms.min())
    if raw.ut_ms.max() >= start + 168 * H:
        raise ValueError('Initialisation trop longue')
    requested = pd.read_csv(directory / 'heures_a_predire.csv').ut_ms.to_numpy()
    if requested.min() < ((start + 168 * H) // H + 1) * H:
        raise ValueError('Chevauchement initialisation')
    deltas = []
    for seed in [42, 43, 44]:
        print('Calibration du membre', seed, flush=True)
        ck = torch.load(f'models/final/context/seed_{seed}.pt', map_location='cpu', weights_only=True)
        init = raw.groupby(raw.ut_ms // H * H)[ck['targets']].mean()
        h = np.arange(int(init.index.min()), int(requested.max()) + H, H)
        x = enrichir(directory, h, ck['modes'], ck['vocab'])
        pr = infer(ck, x)
        wi = pd.Index(h).get_indexer(init.index); vi = pd.Index(h).get_indexer(requested)
        old = correction(pr[vi], pr[wi], init.to_numpy(), x.iloc[wi], x.iloc[vi], None)
        new = correction(pr[vi], pr[wi], init.to_numpy(), x.iloc[wi], x.iloc[vi], strength)
        deltas.append(new - old)
    # Reutilisation exacte de la prediction finale pour isoler la correction.
    frame = pd.read_csv('validation/pred_release.csv').set_index('ut_ms').loc[requested].reset_index()
    frame[ck['targets']] += .5 * np.mean(deltas, axis=0)
    if not np.isfinite(frame[ck['targets']].to_numpy()).all():
        raise ValueError('Valeurs non finies')
    frame.to_csv(out / 'pred.csv', index=False)
    print('Prediction sauvegardee. Aucune verite future utilisee.', flush=True)


if __name__ == '__main__':
    main()
