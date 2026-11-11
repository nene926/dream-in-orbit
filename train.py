"""Entrainer depuis le kit : selection chronologique puis ensemble neuronal."""
import argparse
from train_world import train

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train_dir',default='data/annee1')
    p.add_argument('--out_dir',default='models/world_model')
    args=p.parse_args()
    args.selection_dir=None
    train(args)
