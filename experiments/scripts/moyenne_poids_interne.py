"""Comparaison controlee derniere epoque / moyenne des epoques 21 a 30.

Inspiration : https://proceedings.mlr.press/r16/izmailov18a.html
Adaptation avec AdamW constant, pas reproduction exacte du protocole SWA.
Trois graines et deux blocs fixes. Aucune recherche de fenetre ni de taux.
"""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from features_ftl import H
from neural_pipeline import targets, modes_before
from experiments.scripts.recherche_thermique_dmop import enrichir, vocabulaire, modele, infer
from experiments.scripts.calibration_sept_jours import calibrer


def fit_pair(x, y, seed):
    torch.manual_seed(seed)
    med = x.median().fillna(0)
    a = x.fillna(med).to_numpy(dtype=np.float32)
    mean = a.mean(0); scale = a.std(0); keep = scale > 1e-6
    xt = torch.tensor(np.clip((a[:, keep] - mean[keep]) / scale[keep], -20, 20))
    ym = np.nanmean(y, axis=0); ys = np.maximum(np.nanstd(y, axis=0), .01)
    yt = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
    mask = torch.tensor(np.isfinite(y)); mu = torch.tensor(ym); sd = torch.tensor(ys)
    net = modele(int(keep.sum()), y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.0003, weight_decay=.001)
    rng = torch.Generator().manual_seed(seed)
    averaged = None
    for epoch in range(1, 31):
        net.train()
        for idx in torch.randperm(len(xt), generator=rng).split(256):
            opt.zero_grad(); pred = net(xt[idx]) * sd + mu
            loss = (pred - yt[idx]).square()[mask[idx]].mean()
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if epoch >= 21:
            state = net.state_dict()
            if averaged is None:
                averaged = {k: v.detach().clone() for k, v in state.items()}
            else:
                for k, v in state.items():
                    averaged[k] += (v.detach() - averaged[k]) / (epoch - 20)
        if epoch % 10 == 0:
            print(f'graine={seed}, epoque={epoch}/30', flush=True)
    common = dict(columns=list(x), median=med.tolist(), mean=mean.tolist(), scale=scale.tolist(), keep=keep.tolist(), ym=ym.tolist(), ys=ys.tolist(), seed=seed, epochs=30)
    return {'derniere': dict(common, state=copy.deepcopy(net.state_dict())),
            'moyenne': dict(common, state=averaged, averaged_epochs=list(range(21, 31)))}


def main():
    out = Path('experiments/moyenne_poids_interne'); out.mkdir(parents=True, exist_ok=False)
    (out / 'protocole.json').write_text(json.dumps(dict(seeds=[42, 43, 44], epochs=30, average_epochs=[21, 30],
        gate='Ameliorer les deux blocs sur la moyenne des predictions des trois graines', data='annee1 uniquement',
        limitation='Blocs de developpement deja consultes, pas un test independant'), indent=2))
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    y = targets(Path('data/annee1/power.csv')); rows = []
    for f, end in [(.6, .8), (.8, 1.)]:
        h = y.index[:int(len(y) * end)]; cut = int(y.index[int(len(y) * f)])
        tr = h < cut; warm = (h >= cut) & (h < cut + 168 * H); va = h >= cut + 169 * H
        modes = modes_before('data/annee1', cut); vocab = vocabulaire('data/annee1', cut)
        print('Bloc', f, flush=True); x = enrichir('data/annee1', h, modes, vocab)
        truth = y.loc[h[va]].to_numpy(); iy = y.loc[h[warm]].to_numpy()
        preds = {'derniere': [], 'moyenne': []}
        for seed in [42, 43, 44]:
            pair = fit_pair(x.loc[tr], y.loc[h[tr]].to_numpy(np.float32), seed)
            for kind, ck in pair.items():
                ck.update(modes=modes, vocab=vocab, targets=list(y))
                torch.save(ck, out / f'bloc_{f}_{seed}_{kind}.pt')
                p = infer(ck, x.loc[va]); ip = infer(ck, x.loc[warm])
                p = calibrer(p, ip, iy, ck['ym'], ck['ys'], 'biais_entier'); preds[kind].append(p)
                e = (p - truth) ** 2
                row = dict(bloc=f, seed=str(seed), variante=kind, rmse=float(np.sqrt(np.nanmean(e))), sse=float(np.nansum(e)), n=int(np.isfinite(e).sum()))
                rows.append(row); print(row, flush=True)
        for kind, ps in preds.items():
            e = (np.mean(ps, axis=0) - truth) ** 2
            rows.append(dict(bloc=f, seed='ensemble', variante=kind, rmse=float(np.sqrt(np.nanmean(e))), sse=float(np.nansum(e)), n=int(np.isfinite(e).sum())))
    df = pd.DataFrame(rows); df.to_csv(out / 'resultats.csv', index=False)
    ens = df[df.seed == 'ensemble']; pivot = ens.pivot(index='bloc', columns='variante', values='rmse')
    accepted = bool((pivot.moyenne < pivot.derniere).all())
    (out / 'decision.json').write_text(json.dumps(dict(passes_internal_gate=accepted, final_model_modified=False), indent=2))
    print(pivot.to_string(), flush=True); print('Gate interne:', accepted, flush=True)


if __name__ == '__main__':
    main()
