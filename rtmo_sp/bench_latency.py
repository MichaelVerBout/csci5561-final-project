"""Per-frame latency of several pose models on this machine's CPU.

Models run in alternating rounds over the same images, so thermal throttling
and background load affect all of them equally. Reported times are
end-to-end per image (pre-processing, inference, post-processing).

Example:
    python -m rtmo_sp.bench_latency \
        --models rtmo:models/onnx/rtmo-s_body7_640.onnx \
                 rtmo:models/onnx/rtmo-s_body7_416.onnx topdown-s \
        --ann data/coco/annotations/sp_val2017.json --img-dir data/coco/val2017
"""
import argparse
import json
import os
import platform
import time

import cv2
import numpy as np

from rtmo_sp.eval_coco import build


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--ann', required=True)
    parser.add_argument('--img-dir', required=True)
    parser.add_argument('--num-images', type=int, default=50)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--threads', type=int, default=None)
    parser.add_argument('--out', default='results/latency.json')
    args = parser.parse_args()

    with open(args.ann) as f:
        files = [i['file_name'] for i in json.load(f)['images']]
    imgs = [cv2.imread(os.path.join(args.img_dir, f))
            for f in files[:args.num_images]]

    runners = {m: build(m, args.threads) for m in args.models}
    for m, run in runners.items():
        for img in imgs[:5]:
            run(img, 'top1')

    times = {m: [] for m in args.models}
    for r in range(args.rounds):
        for m, run in runners.items():
            for img in imgs:
                t0 = time.perf_counter()
                run(img, 'top1')
                times[m].append((time.perf_counter() - t0) * 1000)
        print(f'round {r + 1}/{args.rounds} done', flush=True)

    summary = {
        'machine': f'{platform.machine()} {platform.processor()}',
        'threads': args.threads or 'default',
        'num_images': len(imgs),
        'rounds': args.rounds,
        'models': {
            m: {
                'median_ms': float(np.median(t)),
                'p90_ms': float(np.percentile(t, 90)),
                'fps_at_median': float(1000 / np.median(t)),
            }
            for m, t in times.items()
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(summary, f, indent=2)
    for m, s in summary['models'].items():
        print(f'{s["median_ms"]:7.1f} ms  (p90 {s["p90_ms"]:6.1f})  '
              f'{s["fps_at_median"]:5.1f} fps  {m}')


if __name__ == '__main__':
    main()
