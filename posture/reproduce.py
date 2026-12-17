"""Reproduce HPEEC Table 4 (MLP) on the released keypoints: train on all
subjects except ``gd``, test on ``gd``, over several seeds, for both the
faithful and the corrected training procedure. Saves the seed-42 models.

Example:
    python -m posture.reproduce --root data/hpeec/archives_data_posture_correction
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

from posture.hpeec import load_hpeec, predict_proba, train_mlp


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root', required=True)
    parser.add_argument('--seeds', type=int, nargs='+',
                        default=[42, 0, 1, 2, 3])
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--out', default='results/hpeec_reproduction.json')
    parser.add_argument('--model-dir', default='models/posture')
    args = parser.parse_args()

    df = load_hpeec(args.root)
    train, test = df[df.subject != 'gd'], df[df.subject == 'gd']
    print(f'train: {len(train)} frames ({train.label.sum()} correct), '
          f'test (gd): {len(test)} frames ({test.label.sum()} correct)')

    os.makedirs(args.model_dir, exist_ok=True)
    summary = {'train_frames': len(train), 'test_frames': len(test),
               'test_correct': int(test.label.sum())}
    for variant, faithful in (('faithful', True), ('corrected', False)):
        runs = []
        for seed in args.seeds:
            model, _ = train_mlp(list(train.x), train.label.values,
                                 epochs=args.epochs, seed=seed,
                                 faithful=faithful)
            pred = (predict_proba(model, list(test.x)) > 0.5).astype(int)
            runs.append({
                'seed': seed,
                'accuracy': accuracy_score(test.label, pred),
                'macro_f1': f1_score(test.label, pred, average='macro'),
                'recall_correct': float(
                    (pred[test.label.values == 1] == 1).mean()),
                'recall_incorrect': float(
                    (pred[test.label.values == 0] == 0).mean()),
            })
            print(f'{variant} seed {seed}: acc {runs[-1]["accuracy"]:.4f} '
                  f'macro-F1 {runs[-1]["macro_f1"]:.4f}', flush=True)
            if seed == 42:
                print(classification_report(
                    test.label, pred, digits=4,
                    target_names=['INcorrect', 'correct']))
                torch.save(model.state_dict(),
                           os.path.join(args.model_dir,
                                        f'hpeec_mlp_{variant}.pt'))
        summary[variant] = {
            'runs': runs,
            'accuracy_mean': float(np.mean([r['accuracy'] for r in runs])),
            'accuracy_std': float(np.std([r['accuracy'] for r in runs])),
            'macro_f1_mean': float(np.mean([r['macro_f1'] for r in runs])),
            'macro_f1_std': float(np.std([r['macro_f1'] for r in runs])),
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(summary, f, indent=2)
    for v in ('faithful', 'corrected'):
        s = summary[v]
        print(f'{v}: accuracy {s["accuracy_mean"]:.4f} +- '
              f'{s["accuracy_std"]:.4f}, macro-F1 {s["macro_f1_mean"]:.4f} '
              f'+- {s["macro_f1_std"]:.4f}')
    print('paper (MLP): accuracy 0.8903, macro-F1 0.8878')


if __name__ == '__main__':
    main()
