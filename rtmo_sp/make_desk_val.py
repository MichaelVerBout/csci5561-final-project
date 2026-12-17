"""Build a "desk-truncated" COCO test set: each single-person val image is
cropped like a webcam view of someone sitting at a desk, at fixed cut heights
(in torso lengths below the shoulders). One annotation file per cut height.

Keypoints below the cut become unlabeled (v=0), so COCO evaluation scores
only the joints that remain visible.

Example:
    python -m rtmo_sp.make_desk_val --ann data/coco/annotations/sp_val2017.json \
        --img-dir data/coco/val2017 --out-dir data/coco_desk --cuts 0.5 0.8 1.1
"""
import argparse
import json
import os

import cv2
import numpy as np

from rtmo_sp.transforms import desk_crop_window


def crop_annotation(ann: dict, window, new_id: int, image_id: int) -> dict:
    x1, y1, x2, y2 = window
    w, h = x2 - x1, y2 - y1
    kpts = np.array(ann['keypoints'], dtype=np.float32).reshape(-1, 3)
    kpts[:, 0] -= x1
    kpts[:, 1] -= y1
    inside = ((kpts[:, 0] >= 0) & (kpts[:, 0] < w) & (kpts[:, 1] >= 0) &
              (kpts[:, 1] < h))
    kpts[~inside] = 0
    kpts[kpts[:, 2] == 0] = 0

    bx, by, bw, bh = ann['bbox']
    nx1, ny1 = np.clip(bx - x1, 0, w), np.clip(by - y1, 0, h)
    nx2, ny2 = np.clip(bx + bw - x1, 0, w), np.clip(by + bh - y1, 0, h)
    frac = ((nx2 - nx1) * (ny2 - ny1)) / max(bw * bh, 1e-6)
    return {
        'id': new_id,
        'image_id': image_id,
        'category_id': 1,
        'iscrowd': 0,
        'bbox': [float(nx1), float(ny1), float(nx2 - nx1), float(ny2 - ny1)],
        'area': float(ann['area'] * frac),
        'keypoints': [round(float(v), 2) for v in kpts.reshape(-1)],
        'num_keypoints': int((kpts[:, 2] > 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--ann', required=True)
    parser.add_argument('--img-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--cuts', type=float, nargs='+',
                        default=[0.5, 0.8, 1.1])
    parser.add_argument('--side-margin', type=float, default=0.3)
    parser.add_argument('--top-margin', type=float, default=0.25)
    parser.add_argument('--min-kpts', type=int, default=5,
                        help='drop crops with fewer labeled keypoints left')
    args = parser.parse_args()

    with open(args.ann) as f:
        coco = json.load(f)
    anns = {a['image_id']: a for a in coco['annotations']}

    for cut in args.cuts:
        tag = f'cut{int(round(cut * 100)):03d}'
        img_out = os.path.join(args.out_dir, tag)
        os.makedirs(img_out, exist_ok=True)
        images, out_anns = [], []
        for img_info in coco['images']:
            ann = anns[img_info['id']]
            kp = np.array(ann['keypoints'], dtype=np.float32).reshape(-1, 3)
            x, y, w, h = ann['bbox']
            window = desk_crop_window(
                kp[:, :2], kp[:, 2] > 0, np.array([x, y, x + w, y + h]),
                img_info['width'], img_info['height'], cut, args.side_margin,
                args.side_margin, args.top_margin)
            if window is None:
                continue
            new_ann = crop_annotation(ann, window, ann['id'], img_info['id'])
            if new_ann['num_keypoints'] < args.min_kpts:
                continue
            img = cv2.imread(os.path.join(args.img_dir,
                                          img_info['file_name']))
            x1, y1, x2, y2 = window
            cv2.imwrite(os.path.join(img_out, img_info['file_name']),
                        img[y1:y2, x1:x2])
            images.append({**img_info, 'width': x2 - x1, 'height': y2 - y1})
            out_anns.append(new_ann)

        subset = {k: v for k, v in coco.items()
                  if k not in ('images', 'annotations')}
        subset['images'], subset['annotations'] = images, out_anns
        ann_path = os.path.join(args.out_dir, f'{tag}.json')
        with open(ann_path, 'w') as f:
            json.dump(subset, f)
        print(f'cut {cut}: {len(images)} images -> {ann_path}')


if __name__ == '__main__':
    main()
