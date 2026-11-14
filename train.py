"""Interface officielle : reentrainer toutes les branches depuis le kit."""
import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--train_dir',default='data/annee1');p.add_argument('--out_dir',default=None)
    p.add_argument('--variant',choices=['final','world','dense'],default='final')
    p.add_argument('--dense',action='store_true',help='Compatibilite : ancienne variante dense sans branche DMOP.')
    a=p.parse_args();variant='dense' if a.dense else a.variant
    a.out_dir=a.out_dir or ('models/final_retrained' if variant=='final' else 'models/world_model_retrained')
    if Path(a.out_dir).exists():raise FileExistsError('Choisir un dossier de sortie inexistant.')
    if variant=='final':
        from train_final import train
        train(a.train_dir,a.out_dir)
    else:
        from train_world import train
        a.selection_dir=None
        if variant=='world':train(a)
        else:
            import tempfile
            from dense_candidate import refit
            destination=a.out_dir
            with tempfile.TemporaryDirectory() as tmp:
                a.out_dir=str(Path(tmp)/'base');train(a);refit(a.train_dir,a.out_dir,destination)

if __name__=='__main__':main()
