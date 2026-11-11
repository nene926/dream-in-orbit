"""Point d'entree des experiences, toujours executees depuis la racine du depot."""
import argparse
import os
from pathlib import Path
import runpy
import sys


ROOT=Path(__file__).resolve().parent


def main():
    catalogue={p.stem:p for p in (ROOT/'experiments/scripts').glob('*.py')}
    catalogue.update({p.stem:p for p in (ROOT/'experiments/scripts/history').glob('*.py')})
    # Compatibilite avec les experiences locales de la seance accompagnee.
    for name in ['experience_contexte_neuronal','verifier_contexte_graines','experience_gru_residuel','analyse_world']:
        if (ROOT/f'{name}.py').exists():
            catalogue[name]=ROOT/f'{name}.py'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experience',nargs='?')
    p.add_argument('--list',action='store_true')
    args,reste=p.parse_known_args()
    if args.list or not args.experience:
        for name,path in sorted(catalogue.items()):
            print(f'{name}: {path.relative_to(ROOT)}')
        return
    if args.experience not in catalogue:
        p.error('Experience inconnue ; utiliser --list.')
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT))
    if reste[:1]==['--']:
        reste=reste[1:]
    sys.argv=[str(catalogue[args.experience])]+reste
    runpy.run_path(str(catalogue[args.experience]),run_name='__main__')


if __name__=='__main__':
    main()
