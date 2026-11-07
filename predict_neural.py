"""Prediction de la baseline MLP, sans lire la verite future."""
import argparse
import torch
from neural_pipeline import predict

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--test_dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--model', default='experiments/neural_v1/model.pt')
    args = p.parse_args()
    torch.set_num_threads(4)
    predict(args.test_dir, args.out, args.model)
