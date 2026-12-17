"""Side-by-side predictions on a COCO-format set, with per-image OKS against
the ground truth, to show where fine-tuning helps and where every model
fails.

Example:
    python -m rtmo_sp.vis_compare --ann data/coco_desk/cut050.json \
        --img-dir data/coco_desk/cut050 --out results/figures/qualitative_cut050.jpg
"""
import argparse
import json
import os

import cv2
import numpy as np

from rtmo_sp.onnx_runner import RTMOOnnx
from rtmo_sp.vis_augment import SKELETON

SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
                   1.07, 1.07, .87, .87, .89, .89]) / 10.0
DEFAULT_MODELS = [
    ('RTMO-s 640', 'models/onnx/rtmo-s_body7_640.onnx'),
    ('RTMO-s 416', 'models/onnx/rtmo-s_body7_416.onnx'),
    ('RTMO-s 416 fine-tuned', 'models/onnx/rtmo-s_sp_416.onnx'),
]


def oks(pred: np.ndarray, gt: np.ndarray, area: float) -> float:
    vis = gt[:, 2] > 0
    if not vis.any():
        return float('nan')
    d2 = ((pred - gt[:, :2]) ** 2).sum(axis=1)
    e = d2 / (2 * (2 * SIGMAS) ** 2 * (area + np.spacing(1)))
    return float(np.exp(-e)[vis].mean())


def draw(img, kpts, scores, title, value, thr=0.3):
    img = img.copy()
    s = 260 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s)
    if kpts is not None:
        k = kpts * s
        for a, b in SKELETON:
            if scores[a] > thr and scores[b] > thr:
                cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])),
                         (0, 220, 255), 2)
        for (x, y), sc in zip(k, scores):
            if sc > thr:
                cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)
    canvas = np.full((300, 260, 3), 255, np.uint8)
    canvas[:img.shape[0], :img.shape[1]] = img
    cv2.putText(canvas, title, (4, 278), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, value, (4, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 0, 160), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--ann', required=True)
    parser.add_argument('--img-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-gain', type=int, default=4)
    parser.add_argument('--num-fail', type=int, default=3)
    args = parser.parse_args()

    coco = json.load(open(args.ann))
    anns = {a['image_id']: a for a in coco['annotations']}
    runners = [(name, RTMOOnnx(path)) for name, path in DEFAULT_MODELS]

    preds, scores = {}, {}
    for img_info in coco['images']:
        img = cv2.imread(os.path.join(args.img_dir, img_info['file_name']))
        gt = np.array(anns[img_info['id']]['keypoints']).reshape(-1, 3)
        area = anns[img_info['id']]['area']
        row = []
        for name, r in runners:
            people = r(img, mode='top1')
            if people:
                p = people[0]
                preds[(img_info['id'], name)] = (p.keypoints,
                                                 p.keypoint_scores)
                row.append(oks(p.keypoints, gt, area))
            else:
                preds[(img_info['id'], name)] = (None, None)
                row.append(0.0)
        scores[img_info['id']] = row

    ids = [i for i in scores if np.isfinite(scores[i]).all()]
    gain = sorted(ids, key=lambda i: scores[i][-1] - scores[i][0],
                  reverse=True)[:args.num_gain]
    fail = sorted(ids, key=lambda i: max(scores[i]))[:args.num_fail]
    info = {i['id']: i for i in coco['images']}

    rows = []
    for image_id in gain + fail:
        img = cv2.imread(os.path.join(args.img_dir,
                                      info[image_id]['file_name']))
        gt = np.array(anns[image_id]['keypoints'], dtype=float).reshape(-1, 3)
        tiles = [draw(img, gt[:, :2], gt[:, 2], 'ground truth',
                      'helped by fine-tuning' if image_id in gain
                      else 'all models fail')]
        for (name, _), o in zip(runners, scores[image_id]):
            k, s = preds[(image_id, name)]
            tiles.append(draw(img, k, s, name, f'OKS {o:.2f}'))
        rows.append(np.concatenate(tiles, axis=1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, np.concatenate(rows, axis=0))
    mean = np.nanmean(np.array([scores[i] for i in ids]), axis=0)
    print('mean OKS per model:', {n: round(float(m), 3) for (n, _), m in
                                  zip(runners, mean)})
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
