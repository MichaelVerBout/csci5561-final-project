"""Save a grid of training samples after augmentation, with keypoints drawn
(green = visible, red = marked invisible), to check the training pipeline.

Example:
    RTMO_SP_DATA=data_tiny/ python -m rtmo_sp.vis_augment \
        --config rtmo_sp/configs/rtmo-s_sp_coco.py --out results/augment.jpg
"""
import argparse
import os

import cv2
import numpy as np

SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11),
            (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1),
            (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def draw(img, kpts, vis, bbox):
    img = img.copy()
    for k, v in zip(kpts, vis):
        for a, b in SKELETON:
            if v[a] > 0 and v[b] > 0:
                cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])),
                         (255, 200, 0), 2)
        for (x, y), vv in zip(k, v):
            cv2.circle(img, (int(x), int(y)), 3,
                       (0, 220, 0) if vv > 0 else (0, 0, 255), -1)
    for b in bbox:
        cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:4])),
                      (255, 255, 255), 1)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num', type=int, default=16)
    parser.add_argument('--desk-crop-prob', type=float, default=None,
                        help='override DeskCrop probability (e.g. 1.0)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmpose.registry import DATASETS
    from mmpose.utils import register_all_modules
    import rtmo_sp.transforms  # noqa: F401

    register_all_modules()
    init_default_scope('mmpose')
    np.random.seed(args.seed)

    cfg = Config.fromfile(args.config)
    ds_cfg = cfg.train_dataloader.dataset
    # stop before target generation so raw annotations stay readable
    ds_cfg.pipeline = [t for t in ds_cfg.pipeline
                       if t['type'] not in ('GenerateTarget',
                                            'PackPoseInputs')]
    if args.desk_crop_prob is not None:
        for t in ds_cfg.pipeline:
            if t['type'] == 'DeskCrop':
                t['prob'] = args.desk_crop_prob
    dataset = DATASETS.build(ds_cfg)

    tiles = []
    for i in range(args.num):
        r = dataset[i % len(dataset)]
        vis = r['keypoints_visible']
        if vis.ndim == 3:
            vis = vis[..., 0]
        tiles.append(draw(r['img'], r['keypoints'], vis, r['bbox']))
    cols = 4
    rows = [np.concatenate(tiles[i:i + cols], axis=1)
            for i in range(0, len(tiles), cols)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, np.concatenate(rows, axis=0))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
