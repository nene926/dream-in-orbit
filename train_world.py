"""Trois graines fixees a l'avance ; meme protocole pour tous les membres."""
import argparse
import json
from pathlib import Path
from experience_gru_residuel import main as select, refit


def train(args):
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    if args.selection_dir:
        selection=Path(args.selection_dir)
    else:
        selection=out/'selection'
        select(argparse.Namespace(train_dir=args.train_dir, out_dir=str(selection),
                                  base_epochs=60,max_epochs=20,horizons=[24,168],seed=42))
    report=json.loads((selection/'selection.json').read_text())
    winner=report['selected']
    horizon=int(winner.split('_')[1][:-1]) if winner.startswith('residual_') else 24
    # Meme choix architectural et memes epoques ; aucune selection sur annee2.
    members=[]
    for seed in [42,43,44]:
        member=out/f'seed_{seed}'
        refit(args.train_dir,member,seed,report['base_epoch'],report['residual_epoch'],horizon)
        members.append(f'seed_{seed}/model.pt')
    manifest=dict(members=members,seeds=[42,43,44],selection=report,
                  uncertainty='Ecart-type entre trois predictions, non calibre ; pas un intervalle de confiance.')
    (out/'ensemble.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Ensemble sauvegarde :',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train_dir',default='data/annee1')
    p.add_argument('--out_dir',default='models/world_model')
    p.add_argument('--selection_dir',default=None,help='Reutiliser une selection interne deja executee.')
    train(p.parse_args())
