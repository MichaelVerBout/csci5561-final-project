"""Build a single-person subset of a COCO keypoint annotation file and
optionally download just those images.

An image is kept when it contains exactly one person annotation of any kind
(crowd regions and unlabeled people count), that person is not a crowd, has
at least ``--min-kpts`` labeled keypoints and covers at least
``--min-area-frac`` of the image.

Example:
    python -m rtmo_sp.make_coco_subset \
        --ann data/coco/annotations/person_keypoints_train2017.json \
        --out data/coco/annotations/sp_train2017.json \
        --min-kpts 6 --download-to data/coco/train2017
"""
import argparse
import json
import os
import random
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed


def select_single_person(coco: dict, min_kpts: int, min_area_frac: float,
                         max_images: int, seed: int) -> dict:
    per_image = defaultdict(list)
    for ann in coco['annotations']:
        per_image[ann['image_id']].append(ann)
    images = {img['id']: img for img in coco['images']}

    keep = []
    for image_id, anns in per_image.items():
        if len(anns) != 1:
            continue
        ann = anns[0]
        img = images[image_id]
        if ann['iscrowd'] or ann['num_keypoints'] < min_kpts:
            continue
        if ann['area'] / (img['width'] * img['height']) < min_area_frac:
            continue
        keep.append(image_id)

    keep.sort()
    if max_images and len(keep) > max_images:
        keep = sorted(random.Random(seed).sample(keep, max_images))
    keep_set = set(keep)

    subset = {k: v for k, v in coco.items()
              if k not in ('images', 'annotations')}
    subset['images'] = [images[i] for i in keep]
    subset['annotations'] = [
        a for a in coco['annotations'] if a['image_id'] in keep_set
    ]
    return subset


def _fetch(url: str, dst: str, retries: int = 4) -> bool:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    tmp = dst + '.part'
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r, \
                    open(tmp, 'wb') as f:
                f.write(r.read())
            os.replace(tmp, dst)
            return True
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return False


def download_images(images: list, out_dir: str, workers: int) -> list:
    os.makedirs(out_dir, exist_ok=True)
    todo = [img for img in images
            if not os.path.exists(os.path.join(out_dir, img['file_name']))]
    print(f'{len(images) - len(todo)} images already present, '
          f'{len(todo)} to download')
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_fetch, img['coco_url'],
                        os.path.join(out_dir, img['file_name'])): img
            for img in todo
        }
        for n, fut in enumerate(as_completed(futures), 1):
            if not fut.result():
                failed.append(futures[fut]['file_name'])
            if n % 1000 == 0 or n == len(todo):
                print(f'  {n}/{len(todo)} done, {len(failed)} failed',
                      flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--ann', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--min-kpts', type=int, default=1)
    parser.add_argument('--min-area-frac', type=float, default=0.0)
    parser.add_argument('--max-images', type=int, default=0,
                        help='random cap on the number of images (0 = all)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--download-to', default=None)
    parser.add_argument('--workers', type=int, default=64)
    args = parser.parse_args()

    with open(args.ann) as f:
        coco = json.load(f)
    subset = select_single_person(coco, args.min_kpts, args.min_area_frac,
                                  args.max_images, args.seed)

    if args.download_to:
        failed = download_images(subset['images'], args.download_to,
                                 args.workers)
        if failed:
            print(f'dropping {len(failed)} images that failed to download')
            bad = set(failed)
            bad_ids = {i['id'] for i in subset['images']
                       if i['file_name'] in bad}
            subset['images'] = [i for i in subset['images']
                                if i['id'] not in bad_ids]
            subset['annotations'] = [a for a in subset['annotations']
                                     if a['image_id'] not in bad_ids]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(subset, f)
    print(f'wrote {args.out}: {len(subset["images"])} images, '
          f'{len(subset["annotations"])} annotations')


if __name__ == '__main__':
    main()
