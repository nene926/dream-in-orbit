"""Selection interne de la calibration depuis les seuls sept jours initiaux."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features_ftl import H
from neural_pipeline import targets,modes_before
from experiments.scripts.recherche_thermique_dmop import enrichir,vocabulaire,fit,infer


def calibrer(p,init_pred,init_y,ym,ys,kind):
    out=p.copy()
    for j in range(p.shape[1]):
        valid=np.isfinite(init_y[:,j]);a=init_pred[valid,j];b=init_y[valid,j]
        if not len(a):continue
        if kind=='aucune':continue
        if kind.startswith('biais'):
            alpha=.5 if kind=='biais_demi' else 1.
            out[:,j]+=alpha*np.mean(b-a)
        elif kind=='affine_reg':
            # Prior : pente 1, biais 0 ; force equivalente a 168 observations.
            x=(a-ym[j])/ys[j];t=(b-ym[j])/ys[j]
            design=np.column_stack([x,np.ones(len(x))]);prior=np.array([1.,0.])
            coeff=np.linalg.solve(design.T@design+168*np.eye(2),design.T@t+168*prior)
            out[:,j]=((p[:,j]-ym[j])*coeff[0]+ys[j]*coeff[1]+ym[j])
    return out.clip(min=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out_dir',default='experiments/calibration_sept_jours');a=p.parse_args();out=Path(a.out_dir)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    y=targets(Path('data/annee1/power.csv'));rows=[]
    kinds=['aucune','biais_demi','biais_entier','affine_reg']
    for f,end in [(.6,.8),(.8,1.)]:
        h=y.index[:int(len(y)*end)];cut=int(y.index[int(len(y)*f)])
        modes=modes_before('data/annee1',cut);v=vocabulaire('data/annee1',cut)
        print('BLOC',f,flush=True);x=enrichir('data/annee1',h,modes,v)
        tr=h<cut;va=h>=cut+169*H;warm=(h>=cut)&(h<cut+168*H)
        ck,hist,pr=fit(x.loc[tr],y.loc[h[tr]].to_numpy(np.float32),42,60,x.loc[va],y.loc[h[va]].to_numpy(np.float32))
        ck.update(modes=modes,vocab=v,targets=list(y.columns));torch.save(ck,out/f'bloc_{f}.pt')
        ip=infer(ck,x.loc[warm]);iy=y.loc[h[warm]].to_numpy();truth=y.loc[h[va]].to_numpy()
        for kind in kinds:
            corrected=calibrer(pr,ip,iy,ck['ym'],ck['ys'],kind);e=(corrected-truth)**2
            row=dict(bloc=f,kind=kind,rmse=float(np.sqrt(np.nanmean(e))),sse=float(np.nansum(e)),n=int(np.isfinite(e).sum()));rows.append(row);print(row,flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'interne.csv',index=False)
    ranked=df.groupby('kind')[['sse','n']].sum();ranked['rmse']=np.sqrt(ranked.sse/ranked.n)
    selected=ranked.rmse.idxmin();ranked.to_csv(out/'classement.csv');print('RETENU',selected,flush=True)
    (out/'selection.json').write_text(json.dumps({'selected':selected,'rule':'min SSE/n global sur deux blocs internes, aucune selection annee2','kinds':kinds},indent=2))
    ck=torch.load('experiments/recherche_thermique_dmop/model.pt',map_location='cpu',weights_only=True)
    raw=pd.read_csv('validation/test/power_init.csv');start=int(raw.ut_ms.min())
    if raw.ut_ms.max()>=start+168*H:raise ValueError('Initialisation > 7 jours')
    init=raw.groupby(raw.ut_ms//H*H)[ck['targets']].mean()
    requested=pd.read_csv('validation/test/heures_a_predire.csv').ut_ms.to_numpy()
    h=np.arange(int(init.index.min()),int(requested.max())+H,H)
    x=enrichir('validation/test',h,ck['modes'],ck['vocab']);pred=infer(ck,x)
    ip=pred[pd.Index(h).get_indexer(init.index)];iy=init.to_numpy()
    pr=pred[pd.Index(h).get_indexer(requested)]
    pr=calibrer(pr,ip,iy,ck['ym'],ck['ys'],selected)
    frame=pd.DataFrame(pr,columns=ck['targets']);frame.insert(0,'ut_ms',requested);frame.to_csv(out/'pred.csv',index=False)
    print('Predictions creees, aucune verite future lue.',flush=True)

if __name__=='__main__':main()
