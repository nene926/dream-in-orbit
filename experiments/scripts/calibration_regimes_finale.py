"""Dernier essai : biais conditionne au planning, appris sur 7 jours seulement.

Les checkpoints internes existants sont reutilises. Leurs epoques ont deja
ete selectionnees sur ces blocs : il s'agit d'un diagnostic de developpement,
pas d'une estimation independante de generalisation.
Gate fixe : ameliorer le biais constant sur chacun des deux blocs.
Aucune lecture d'annee2, aucune modification des poids de livraison.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features_ftl import H
from neural_pipeline import targets
from experiments.scripts.recherche_thermique_dmop import enrichir, infer


def correction(pred, init_pred, init_y, x_init, x_future, strength):
    """Ridge sur les residus initiaux; pente ramenee vers zero, biais libre."""
    columns = [c for c in x_init if c.startswith('mode_') or c in ('comms_true', 'comms_false', 'comms_conflit')]
    a = x_init[columns].fillna(0).to_numpy(dtype=float)
    b = x_future[columns].fillna(0).to_numpy(dtype=float)
    result = pred.copy()
    for j in range(pred.shape[1]):
        valid = np.isfinite(init_y[:, j]) & np.isfinite(init_pred[:, j])
        if not valid.any():
            continue
        residual = init_y[valid, j] - init_pred[valid, j]
        bias = residual.mean()
        result[:, j] += bias
        if strength is not None:
            center = a[valid].mean(axis=0)
            design = a[valid] - center
            coef = np.linalg.solve(design.T @ design + strength * np.eye(len(columns)), design.T @ (residual - bias))
            result[:, j] += (b - center) @ coef
    return np.maximum(result, 0)


def main():
    out = Path('experiments/calibration_regimes_finale')
    out.mkdir(exist_ok=False, parents=True)
    protocol = dict(variants={'biais_constant': None, 'regimes_24': 24, 'regimes_168': 168},
                    gate='RMSE strictement inferieur au biais constant sur chacun des deux blocs',
                    data='annee1 uniquement', external_evaluation=False)
    (out / 'protocole.json').write_text(json.dumps(protocol, indent=2))
    torch.set_num_threads(2)
    y = targets(Path('data/annee1/power.csv'))
    rows = []
    for f, end in [(.6, .8), (.8, 1.)]:
        ck = torch.load(f'experiments/calibration_sept_jours/bloc_{f}.pt', map_location='cpu', weights_only=True)
        h = y.index[:int(len(y) * end)]
        cut = int(y.index[int(len(y) * f)])
        warm = (h >= cut) & (h < cut + 168 * H)
        score = h >= cut + 169 * H
        print('Construction des variables, bloc', f, flush=True)
        x = enrichir('data/annee1', h, ck['modes'], ck['vocab'])
        ip = infer(ck, x.loc[warm]); p = infer(ck, x.loc[score])
        iy = y.loc[h[warm]].to_numpy(); truth = y.loc[h[score]].to_numpy()
        for name, strength in protocol['variants'].items():
            corrected = correction(p, ip, iy, x.loc[warm], x.loc[score], strength)
            err = (corrected - truth) ** 2
            row = dict(bloc=f, variante=name, rmse=float(np.sqrt(np.nanmean(err))), sse=float(np.nansum(err)), n=int(np.isfinite(err).sum()))
            rows.append(row); print(row, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'resultats.csv', index=False)
    pivot = frame.pivot(index='bloc', columns='variante', values='rmse')
    passing = [name for name in protocol['variants'] if name != 'biais_constant' and (pivot[name] < pivot.biais_constant).all()]
    aggregate = frame.groupby('variante')[['sse', 'n']].sum()
    aggregate['rmse'] = np.sqrt(aggregate.sse / aggregate.n)
    aggregate.to_csv(out / 'agregat.csv')
    result = dict(passing=passing, selected=min(passing, key=lambda k: aggregate.loc[k, 'rmse']) if passing else 'biais_constant', final_model_modified=False)
    (out / 'decision.json').write_text(json.dumps(result, indent=2))
    print(aggregate.to_string(), flush=True); print(result, flush=True)


if __name__ == '__main__':
    main()
