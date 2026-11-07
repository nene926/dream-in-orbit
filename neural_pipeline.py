"""Baseline neuronale sans mémoire : sélection chronologique puis réentraînement."""
import argparse
import copy
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from features_ftl import construire_ftl, H
from modele_mlp import SatelliteMLP


def features(directory, hours, modes, context):
    x = construire_ftl(Path(directory) / 'ftl.csv', hours, modes).set_index('ut_ms')
    if context == 'ftl_lt':
        lt = pd.read_csv(Path(directory) / 'ltdata.csv')
        lt['jour'] = (lt.ut_ms // (24 * H)) * (24 * H)
        if lt.jour.duplicated().any():
            raise ValueError('Plusieurs observations LT pour un jour.')
        lt = lt.drop(columns='ut_ms').set_index('jour').add_prefix('lt_')
        daily = lt.reindex((np.asarray(hours) // (24 * H)) * (24 * H))
        daily.index = x.index
        x = x.join(daily)
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError('Entrees absentes ou non finies ; ne pas extrapoler silencieusement.')
    return x


def modes_before(directory, cutoff):
    ftl = pd.read_csv(Path(directory) / 'ftl.csv')
    return sorted(ftl.loc[ftl.utb_ms < cutoff, 'type'].unique().tolist())


def targets(path):
    raw = pd.read_csv(path)
    cols = [c for c in raw if c.startswith('NPWD')]
    if len(cols) != 33:
        raise ValueError('33 circuits attendus.')
    raw.ut_ms = (raw.ut_ms // H) * H
    hourly = raw.groupby('ut_ms')[cols].mean().sort_index()
    y = hourly.to_numpy(dtype=np.float32)
    if np.isinf(y).any() or not np.isfinite(y).any(axis=0).all():
        raise ValueError('Cibles invalides.')
    return hourly


def initialise(x, y, seed):
    torch.manual_seed(seed)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1
    model = SatelliteMLP(x.shape[1], y.shape[1])
    with torch.no_grad():
        model.reseau[-1].weight.zero_()
        model.reseau[-1].bias.copy_(torch.tensor(np.nanmean(y, axis=0)))
    return model, mean, scale


def tensors(x, y, mean, scale):
    mask = np.isfinite(y)
    return (torch.tensor((x - mean) / scale),
            torch.tensor(np.where(mask, y, 0)), torch.tensor(mask))


def loss(pred, y, mask):
    return ((pred - y)[mask] ** 2).mean()


def score(model, batch):
    model.eval()
    with torch.no_grad():
        return float(loss(model(batch[0]), batch[1], batch[2]).sqrt())


def fit(model, batch, epochs, seed, validation=None, patience=20):
    loader = DataLoader(TensorDataset(*batch), batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    best_epoch, stale = 0, 0
    best = score(model, validation) if validation is not None else float('inf')
    state = copy.deepcopy(model.state_dict())
    if validation is not None:
        history.append(dict(epoch=0, train=score(model, batch), validation=best))
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, mb in loader:
            if not mb.any():
                continue
            optimizer.zero_grad()
            objective = loss(model(xb), yb, mb)
            if not torch.isfinite(objective):
                raise ValueError('Perte non finie.')
            objective.backward()
            optimizer.step()
        if validation is not None:
            val = score(model, validation)
            history.append(dict(epoch=epoch, train=score(model, batch), validation=val))
            if val < best:
                best, best_epoch, stale = val, epoch, 0
                state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f'Epoque {epoch}: validation={val:.6f}, meilleur={best:.6f}', flush=True)
            if stale >= patience:
                break
    if validation is not None:
        model.load_state_dict(state)
    return best_epoch, best, history


def train(args):
    directory = Path(args.train_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    yframe = targets(directory / 'power.csv')
    split = int(len(yframe) * 0.8)
    if not 0 < split < len(yframe):
        raise ValueError('Decoupage impossible.')
    cutoff = int(yframe.index[split])
    y = yframe.to_numpy(dtype=np.float32)
    if not np.isfinite(y[:split]).any(axis=0).all() or not np.isfinite(y[split:]).any(axis=0).all():
        raise ValueError('Circuit sans cible dans un bloc.')
    results = []
    for context in args.contexts:
        # Vocabulaire et normalisation appris sur le passe uniquement.
        modes = modes_before(directory, cutoff)
        xf = features(directory, yframe.index, modes, context)
        x = xf.to_numpy(dtype=np.float32)
        model, mean, scale = initialise(x[:split], y[:split], args.seed)
        tb = tensors(x[:split], y[:split], mean, scale)
        vb = tensors(x[split:], y[split:], mean, scale)
        initial = score(model, vb)
        print(f'{context}: {split}/{len(y)-split} heures; constante={initial:.6f}', flush=True)
        epoch, val, history = fit(model, tb, args.max_epochs, args.seed, vb)
        pd.DataFrame(history).to_csv(out / f'{context}_history.csv', index=False)
        with torch.no_grad():
            pred = model(vb[0]).numpy()
        per = np.sqrt(np.nanmean((pred-y[split:])**2, axis=0))
        pd.DataFrame({'circuit': yframe.columns, 'rmse':per}).to_csv(out / f'{context}_circuits.csv', index=False)
        results.append(dict(context=context, best_epoch=epoch, rmse_internal=val, constant_internal=initial))
    selected = min(results, key=lambda r:r['rmse_internal'])
    print('Selection interne:', selected, flush=True)
    # Repartir de zero ; ne jamais choisir les epoques sur annee2.
    context = selected['context']
    modes = modes_before(directory, int(yframe.index[-1])+H)
    xf = features(directory, yframe.index, modes, context)
    x = xf.to_numpy(dtype=np.float32)
    model, mean, scale = initialise(x, y, args.seed)
    fit(model, tensors(x, y, mean, scale), selected['best_epoch'], args.seed)
    torch.save(dict(state_dict=model.state_dict(), columns=xf.columns.tolist(),
                    circuits=yframe.columns.tolist(), modes=modes, context=context,
                    mean=torch.tensor(mean), scale=torch.tensor(scale),
                    epoch=selected['best_epoch'], seed=args.seed), out / 'model.pt')
    report = dict(candidates=results, selected=selected, cutoff_ut_ms=cutoff,
                  n_train=len(yframe), seed=args.seed, python=platform.python_version(),
                  torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__,
                  limitation='MLP sans memoire ; power_init non utilise ; pas encore un world model.')
    (out / 'selection.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Modele final:', out / 'model.pt', flush=True)


def predict(test_dir, out, checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    hours = pd.read_csv(Path(test_dir) / 'heures_a_predire.csv')['ut_ms'].to_numpy()
    xf = features(test_dir, hours, saved['modes'], saved['context'])
    if xf.columns.tolist() != saved['columns']:
        raise ValueError('Schema different de celui de l entrainement.')
    x = torch.tensor(xf.to_numpy(dtype=np.float32))
    x = (x-saved['mean'])/saved['scale']
    model = SatelliteMLP(len(saved['columns']), len(saved['circuits']))
    model.load_state_dict(saved['state_dict'])
    model.eval()
    with torch.no_grad():
        pred = model(x).numpy()
    if not np.isfinite(pred).all():
        raise ValueError('Predictions non finies.')
    result = pd.DataFrame(pred, columns=saved['circuits'])
    result.insert(0, 'ut_ms', hours)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print(f'{len(result)} heures predites ; valeurs negatives: {int((pred<0).sum())}')


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', default='data/annee1')
    parser.add_argument('--out_dir', default='experiments/neural_v1')
    parser.add_argument('--contexts', nargs='+', choices=['ftl','ftl_lt'], default=['ftl','ftl_lt'])
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    train(parser.parse_args())
