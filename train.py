"""Entrainer depuis le kit : selection chronologique puis ensemble neuronal."""
import argparse
from train_world import train

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train_dir',default='data/annee1')
    p.add_argument('--out_dir',default='models/world_model')
    p.add_argument('--dense',action='store_true',help='Ajouter les specialistes fixes 2451/2851 ; out_dir doit etre inexistant.')
    args=p.parse_args()
    args.selection_dir=None
    if args.dense:
        import tempfile
        from dense_candidate import refit
        from pathlib import Path
        if Path(args.out_dir).exists():raise FileExistsError(args.out_dir)
        destination=args.out_dir
        with tempfile.TemporaryDirectory() as tmp:
            args.out_dir=str(Path(tmp)/"base")
            train(args)
            refit(args.train_dir,args.out_dir,destination)
    else:
        train(args)
