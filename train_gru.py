"""GRU v1 : warm-up observe puis apprentissage en boucle fermee sur 24 heures."""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from modele_gru import SatelliteGRU, reve
from neural_pipeline import features, modes_before, targets
from features_ftl import H


def preparer(x, y, seed):
    torch.manual_seed(seed)
    xm, xs = x.mean(0), x.std(0)
    xs[xs < 1e-6] = 1
    ym = np.nanmean(y, axis=0).astype(np.float32)
    ys = np.maximum(np.nanstd(y, axis=0), .01).astype(np.float32)
    if not np.isfinite(ym).all() or (ym<0).any():
        raise ValueError('Moyennes de cibles invalides pour une sortie positive.')
    return SatelliteGRU(x.shape[1], ym, ys), xm, xs


def entrainer(model, x, y, epochs, seed, val=None, patience=6, horizon=24):
    """24 heures de warm-up, puis 24 heures de predictions recyclees."""
    warm = 24
    longueur = warm+horizon
    starts = torch.arange(0, len(x)-longueur+1, 24)
    if not len(starts):
        raise ValueError('Pas assez de donnees pour une sequence.')
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best, best_epoch, stale = float('inf'), 0, 0
    state, history = copy.deepcopy(model.state_dict()), []

    def evaluer():
        vx, vy = val
        p = reve(model, vx, vy[:168])
        # L'heure frontiere 168 est simulee mais non notee.
        erreur = (p[169:]-vy[169:])**2
        return float(erreur[torch.isfinite(vy[169:])].mean().sqrt())

    if val is not None:
        best = evaluer()
        history.append(dict(epoch=0, rmse_reve=best))
    for epoch in range(1,epochs+1):
        model.train()
        order = starts[torch.randperm(len(starts),generator=rng)]
        sum_squared, count = 0., 0
        for batch in order.split(64):
            idx = batch[:,None]+torch.arange(longueur)[None,:]
            xb, yb = x[idx], y[idx]
            prev = model.moyenne_y.expand(len(batch),-1)
            hidden = None
            optimizer.zero_grad()
            sse = torch.tensor(0.)
            n = 0
            for t in range(longueur):
                pred, hidden = model(xb[:,t],prev,hidden)
                if t < warm:
                    prev = torch.where(torch.isfinite(yb[:,t]),yb[:,t],pred)
                else:
                    mask = torch.isfinite(yb[:,t])
                    sse = sse + ((pred[mask]-yb[:,t][mask])**2).sum()
                    n += int(mask.sum())
                    prev = pred  # gradient traverse les predictions successives
            if not n:
                continue
            objective = sse/n
            if not torch.isfinite(objective):
                raise ValueError('Perte non finie.')
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            sum_squared += float(sse.detach()); count += n
        if val is not None:
            score=evaluer()
            history.append(dict(epoch=epoch,rmse_reve=score,
                                rmse_train_sequences=(sum_squared/count)**.5))
            print(f'Epoque {epoch}: reve interne={score:.6f}',flush=True)
            if score < best:
                best,best_epoch,stale=score,epoch,0
                state=copy.deepcopy(model.state_dict())
            else:
                stale+=1
            if stale>=patience:
                break
        elif epoch==1 or epoch%5==0:
            print(f'Reentrainement complet : epoque {epoch}/{epochs}',flush=True)
    if val is not None:
        model.load_state_dict(state)
    return best_epoch,best,history


def main(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    start=time.perf_counter()
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    yf=targets(Path(args.train_dir)/'power.csv')
    # Garder le meme instant de coupure que la baseline ; completer les heures absentes.
    cutoff=int(yf.index[int(len(yf)*.8)])
    hours=np.arange(yf.index[0],yf.index[-1]+H,H,dtype=np.int64)
    yf=yf.reindex(hours)
    y=yf.to_numpy(dtype=np.float32)
    split=int(np.searchsorted(hours,cutoff))
    if len(hours)-split <= 169:
        raise ValueError('Validation trop courte apres initialisation.')
    modes=modes_before(args.train_dir,cutoff)
    xf=features(args.train_dir,hours,modes,'ftl')
    x=xf.to_numpy(dtype=np.float32)
    model,xm,xs=preparer(x[:split],y[:split],args.seed)
    xt=torch.tensor((x-xm)/xs); yt=torch.tensor(y)
    print(f'GRU FTL : {split} heures train, {len(hours)-split} validation continue',flush=True)
    epoch,score,history=entrainer(model,xt[:split],yt[:split],args.max_epochs,args.seed,
                                (xt[split:],yt[split:]))
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    # Tableau de derive sur validation interne, sans recalage.
    pv=reve(model,xt[split:],yt[split:168+split]).numpy()
    records=[]
    for day in range(0,len(pv)-169,24*30):
        a=169+day;b=min(a+24*30,len(pv))
        records.append(dict(start_hour_after_forecast=day,n_hours=b-a,
                            rmse=float(np.sqrt(np.nanmean((pv[a:b]-y[split+a:split+b])**2)))))
    pd.DataFrame(records).to_csv(out/'internal_drift.csv',index=False)
    print(f'Selection : epoque={epoch}, RMSE reve={score:.6f}',flush=True)
    modes=modes_before(args.train_dir,int(hours[-1])+H)
    xf=features(args.train_dir,hours,modes,'ftl')
    x=xf.to_numpy(dtype=np.float32)
    model,xm,xs=preparer(x,y,args.seed)
    entrainer(model,torch.tensor((x-xm)/xs),yt,epoch,args.seed)
    torch.save(dict(state_dict=model.state_dict(),columns=xf.columns.tolist(),
                    circuits=yf.columns.tolist(),modes=modes,xmean=torch.tensor(xm),
                    xscale=torch.tensor(xs),ymean=model.moyenne_y,yscale=model.echelle_y,
                    hidden_size=32,epoch=epoch,seed=args.seed),out/'model.pt')
    report=dict(best_epoch=epoch,internal_rollout_rmse=score,cutoff_ut_ms=cutoff,
                warmup_hours=24,training_rollout_hours=24,validation_init_hours=168,
                validation_scoring_start=169,seed=args.seed,seconds=time.perf_counter()-start,
                limitation='GRU FTL seul ; sorties softplus ; une graine et une coupure ; pas de test cache.')
    (out/'selection.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train_dir',default='data/annee1')
    p.add_argument('--out_dir',default='experiments/gru_v1')
    p.add_argument('--max_epochs',type=int,default=30)
    p.add_argument('--seed',type=int,default=42)
    main(p.parse_args())
