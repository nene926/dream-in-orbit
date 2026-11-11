"""Selection sur deux blocs futurs d'annee1, sans lecture d'annee2.

Candidats fixes : MLP positif, GRU residuel entraine en autonomie sur 24h ou 168h.
Le score de selection agrege les erreurs carrees, pas les pourcentages de gain.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features_ftl import H
from neural_pipeline import targets, features, modes_before, initialise, tensors, fit
from modele_gru import reve
from modele_gru_residuel import ResidualGRU
from train_gru import entrainer


def make_residual(base, y, seed):
    torch.manual_seed(seed)
    mean = np.nanmean(y, axis=0).astype(np.float32)
    scale = np.maximum(np.nanstd(y, axis=0), .01).astype(np.float32)
    model = ResidualGRU(base.reseau[0].in_features, mean, scale)
    model.base.load_state_dict(base.state_dict())
    return model


def metrics(p, y):
    mask = np.isfinite(y)
    sse = float(np.sum((p[mask].astype(np.float64)-y[mask])**2))
    return dict(sse=sse, n=int(mask.sum()), rmse=(sse/mask.sum())**.5)


def refit(train_dir, out_dir, seed, base_epoch, residual_epoch, horizon):
    """Reentrainement fixe : aucun acces a une periode de validation."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    observed=targets(Path(train_dir)/'power.csv')
    hours=np.arange(observed.index[0],observed.index[-1]+H,H,dtype=np.int64)
    yf=observed.reindex(hours); y=yf.to_numpy(dtype=np.float32)
    modes = modes_before(train_dir, int(hours[-1])+H)
    xf = features(train_dir, hours, modes, 'ftl'); x=xf.to_numpy(dtype=np.float32)
    base, xm, xs = initialise(x, y, seed)
    fit(base, tensors(x, y, xm, xs), base_epoch, seed)
    model = make_residual(base, y, seed)
    entrainer(model, torch.tensor((x-xm)/xs), torch.tensor(y), residual_epoch, seed, horizon=horizon)
    common = dict(columns=xf.columns.tolist(), circuits=yf.columns.tolist(), modes=modes, seed=seed)
    torch.save(dict(**common, architecture='residual_gru', state_dict=model.state_dict(),
                    xmean=torch.tensor(xm), xscale=torch.tensor(xs), ymean=model.moyenne_y,
                    yscale=model.echelle_y, hidden_size=32, amplitude=.5,
                    epoch=residual_epoch), out/'model.pt')
    torch.save(dict(**common, state_dict=base.state_dict(), context='ftl',
                    mean=torch.tensor(xm), scale=torch.tensor(xs), epoch=base_epoch), out/'base.pt')


def main(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    observed = targets(Path(args.train_dir)/'power.csv')
    hours = np.arange(observed.index[0], observed.index[-1]+H, H, dtype=np.int64)
    yf = observed.reindex(hours); y = yf.to_numpy(dtype=np.float32)
    rows = []
    # L'ordre des essais et les hyperparametres sont fixes avant l'evaluation externe.
    for fraction, stop in [(.6, .8), (.8, 1.)]:
        cutoff = int(observed.index[int(len(observed)*fraction)])
        end = int(observed.index[int(len(observed)*stop)]) if stop < 1 else int(hours[-1])+H
        split, finish = np.searchsorted(hours, [cutoff, end])
        if finish-split <= 169:
            raise ValueError('Bloc de validation trop court.')
        modes = modes_before(args.train_dir, cutoff)
        xf = features(args.train_dir, hours[:finish], modes, 'ftl')
        x = xf.to_numpy(dtype=np.float32)
        base, xm, xs = initialise(x[:split], y[:split], args.seed)
        tb = tensors(x[:split], y[:split], xm, xs)
        vb = tensors(x[split+169:finish], y[split+169:finish], xm, xs)
        print(f'Bloc {fraction:.0%}-{stop:.0%} : train={split}, validation={finish-split}', flush=True)
        base_epoch, _, base_hist = fit(base, tb, args.base_epochs, args.seed, vb, patience=8)
        pd.DataFrame(base_hist).to_csv(out/f'fold_{fraction}_mlp_history.csv', index=False)
        xt = torch.tensor((x-xm)/xs); yt = torch.tensor(y[:finish])
        with torch.no_grad():
            bp = base(xt[split+169:finish]).clamp_min(0).numpy()
        measured = metrics(bp, y[split+169:finish])
        rows.append(dict(fold=fraction, candidate='mlp_positive', epoch=0, base_epoch=base_epoch, **measured))
        print(f'MLP positif : {measured["rmse"]:.6f}', flush=True)
        for horizon in args.horizons:
            model = make_residual(base, y[:split], args.seed)
            epoch, score, history = entrainer(model, xt[:split], yt[:split], args.max_epochs,
                                             args.seed, (xt[split:], yt[split:]), patience=5, horizon=horizon)
            pred = reve(model, xt[split:], yt[split:split+168]).numpy()[169:]
            measured = metrics(pred, y[split+169:finish])
            name = f'residual_{horizon}h'
            rows.append(dict(fold=fraction, candidate=name, epoch=epoch, base_epoch=base_epoch, **measured))
            pd.DataFrame(history).to_csv(out/f'fold_{fraction}_{name}_history.csv', index=False)
            print(f'{name} : {score:.6f}, epoque {epoch}', flush=True)
    table = pd.DataFrame(rows); table.to_csv(out/'fold_scores.csv', index=False)
    aggregate = table.groupby('candidate')[['sse','n']].sum()
    aggregate['rmse'] = np.sqrt(aggregate.sse/aggregate.n)
    aggregate = aggregate.sort_values('rmse')
    aggregate.to_csv(out/'selection_scores.csv')
    winner = aggregate.index[0]
    selected = table[(table.fold==.8)&(table.candidate==winner)].iloc[0]
    print('Selection agregee :', winner, '\n', aggregate, flush=True)
    # Refaire le MLP puis la correction sur toute annee1 avec les epoques du dernier bloc.
    horizon = int(winner.split('_')[1][:-1]) if winner.startswith('residual_') else 24
    refit(args.train_dir,out,args.seed,int(selected.base_epoch),int(selected.epoch),horizon)
    report = dict(selected=winner, scores=aggregate.reset_index().to_dict('records'),
                  base_epoch=int(selected.base_epoch), residual_epoch=int(selected.epoch),
                  seed=args.seed, amplitude_std=.5, context='ftl', horizons=args.horizons,
                  max_epochs=args.max_epochs, base_max_epochs=args.base_epochs,
                  epoch_refit_rule='Utiliser les epoques selectionnees sur le dernier bloc 80-100%.',
                  limitation='Deux blocs et une graine ; selection interne optimiste ; test externe requis.')
    (out/'selection.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train_dir', default='data/annee1')
    p.add_argument('--out_dir', default='experiments/gru_residual')
    p.add_argument('--base_epochs', type=int, default=60)
    p.add_argument('--max_epochs', type=int, default=20)
    p.add_argument('--horizons', nargs='+', type=int, default=[24,168])
    p.add_argument('--seed', type=int, default=42)
    main(p.parse_args())
