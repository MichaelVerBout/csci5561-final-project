"""Package models for the browser demo in ``web-demo/models``.

Writes ``hpeec_mlp.json`` (classifier weights plus the mean correct posture
used for the feedback hint), copies the RTMO ONNX files and writes
``models.json`` listing them for the model selector.

Example:
    python -m posture.export_web --root data/hpeec/archives_data_posture_correction
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch

from posture.hpeec import load_hpeec

# First entry is the demo default: the 320 fine-tune, best desk-view AP
# and lowest latency of the models we measured.
WEB_MODELS = [
    ('rtmo-s_sp_320', 'Fine-tuned RTMO-s, 320 (ours, default)',
     'models/onnx/rtmo-s_sp_320.onnx', 320),
    ('rtmo-s_sp_416_lr2e-5', 'Fine-tuned RTMO-s, 416, lr 2e-5 (ours)',
     'models/onnx/rtmo-s_sp_416_lr2e-5.onnx', 416),
    ('rtmo-s_sp_416', 'Fine-tuned RTMO-s, 416 (ours)',
     'models/onnx/rtmo-s_sp_416.onnx', 416),
    ('rtmo-s_320', 'RTMO-s, 320 (released weights)',
     'models/onnx/rtmo-s_body7_320.onnx', 320),
    ('rtmo-s_416', 'RTMO-s, 416 (released weights)',
     'models/onnx/rtmo-s_body7_416.onnx', 416),
    ('rtmo-s_640', 'RTMO-s, 640 (released weights)',
     'models/onnx/rtmo-s_body7_640.onnx', 640),
]
JOINT_NAMES = ['nose', 'left eye', 'right eye', 'left ear', 'right ear',
               'neck', 'left shoulder', 'right shoulder', 'left elbow',
               'right elbow', 'left wrist', 'right wrist', 'left hip',
               'right hip', 'hip']


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root', required=True)
    parser.add_argument('--mlp', default='models/posture/hpeec_mlp_faithful.pt')
    parser.add_argument('--out-dir', default='web-demo/models')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    state = torch.load(args.mlp, map_location='cpu')
    layers = [{'weight': state[f'layers.{i}.weight'].tolist(),
               'bias': state[f'layers.{i}.bias'].tolist()}
              for i in (0, 2, 4)]
    df = load_hpeec(args.root)
    train = df[(df.subject != 'gd') & (df.label == 1) & ~df.augmented]
    mean_correct = np.mean(np.stack(train.x), axis=0)
    with open(os.path.join(args.out_dir, 'hpeec_mlp.json'), 'w') as f:
        json.dump({'layers': layers, 'joint_names': JOINT_NAMES,
                   'mean_correct_yx': mean_correct.round(5).tolist()}, f)

    manifest = []
    for key, label, src, size in WEB_MODELS:
        if not os.path.exists(src):
            print(f'skipping {key}: {src} not found')
            continue
        dst = os.path.join(args.out_dir, f'{key}.onnx')
        shutil.copyfile(src, dst)
        manifest.append({'key': key, 'label': label,
                         'file': f'models/{key}.onnx',
                         'size': size})
    with open(os.path.join(args.out_dir, 'models.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f'wrote {len(manifest)} models and hpeec_mlp.json to '
          f'{args.out_dir}')


if __name__ == '__main__':
    main()
