"""Measure keypoint AP and per-frame latency on a COCO-format subset.

Models:
    rtmo:<path.onnx>   one-stage RTMO (our export or the official one)
    topdown-s          YOLOX-tiny (416) + RTMPose-s (256x192), via rtmlib
    topdown-m          YOLOX-m (640)    + RTMPose-m (256x192), via rtmlib
    topdown-x          YOLOX-x (640)    + RTMPose-x (384x288), via rtmlib

Latency is wall-clock per image including pre- and post-processing, on
this machine's CPU, excluding the first few warm-up images.

Example:
    python -m rtmo_sp.eval_coco --model rtmo:models/onnx/rtmo-s_body7_416.onnx \
        --ann data/coco/annotations/sp_val2017.json --img-dir data/coco/val2017
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

RTMLIB = 'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
TOPDOWN_PRESETS = {
    'topdown-s': (RTMLIB + 'yolox_tiny_8xb8-300e_humanart-6f3252f9.zip',
                  (416, 416),
                  RTMLIB + 'rtmpose-s_simcc-body7_pt-body7_420e-256x192-'
                  'acd4a1ef_20230504.zip', (192, 256)),
    'topdown-m': (RTMLIB + 'yolox_m_8xb8-300e_humanart-c2c7a14a.zip',
                  (640, 640),
                  RTMLIB + 'rtmpose-m_simcc-body7_pt-body7_420e-256x192-'
                  'e48f03d0_20230504.zip', (192, 256)),
    'topdown-x': (RTMLIB + 'yolox_x_8xb8-300e_humanart-a39d44ed.zip',
                  (640, 640),
                  RTMLIB + 'rtmpose-x_simcc-body7_pt-body7_700e-384x288-'
                  '71d7b7e9_20230629.zip', (288, 384)),
}


class TopDown:
    """Detector + single-person pose model. Person score is the mean
    keypoint confidence, since rtmlib's YOLOX does not return box scores."""

    def __init__(self, preset: str, threads=None):
        from rtmlib import YOLOX, RTMPose
        det_url, det_size, pose_url, pose_size = TOPDOWN_PRESETS[preset]
        self.det = YOLOX(det_url, model_input_size=det_size,
                         backend='onnxruntime', device='cpu')
        self.pose = RTMPose(pose_url, model_input_size=pose_size,
                            backend='onnxruntime', device='cpu')

    def __call__(self, img, mode='top1'):
        boxes = self.det(img)
        if len(boxes) == 0:
            return []
        if mode == 'top1':
            boxes = boxes[:1]
        kpts, scores = self.pose(img, bboxes=list(boxes))
        return [(b, float(s.mean()), k, s)
                for b, k, s in zip(boxes, kpts, scores)]


def build(model: str, threads=None):
    if model.startswith('rtmo:'):
        from rtmo_sp.onnx_runner import RTMOOnnx
        runner = RTMOOnnx(model[5:], threads=threads)

        def run(img, mode):
            return [(p.bbox, p.score, p.keypoints, p.keypoint_scores)
                    for p in runner(img, mode=mode)]
        return run
    if model in TOPDOWN_PRESETS:
        return TopDown(model, threads)
    raise ValueError(f'unknown model {model}')


def coco_eval(ann_file: str, results: list) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(ann_file)
    if not results:
        return {}
    dt = gt.loadRes(results)
    ev = COCOeval(gt, dt, 'keypoints')
    ev.params.useSegm = None
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    names = ['AP', 'AP50', 'AP75', 'APM', 'APL', 'AR', 'AR50', 'AR75', 'ARM',
             'ARL']
    return {n: float(v) for n, v in zip(names, ev.stats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--model', required=True)
    parser.add_argument('--ann', required=True)
    parser.add_argument('--img-dir', required=True)
    parser.add_argument('--mode', default='top1', choices=['top1', 'multi'])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--threads', type=int, default=None)
    parser.add_argument('--name', default=None)
    parser.add_argument('--out-dir', default='results')
    args = parser.parse_args()

    with open(args.ann) as f:
        images = json.load(f)['images']
    if args.limit:
        images = images[:args.limit]

    run = build(args.model, args.threads)
    results, times, misses = [], [], 0
    for n, img_info in enumerate(images):
        img = cv2.imread(os.path.join(args.img_dir, img_info['file_name']))
        t0 = time.perf_counter()
        people = run(img, args.mode)
        dt = time.perf_counter() - t0
        if n >= args.warmup:
            times.append(dt)
        if not people:
            misses += 1
        for bbox, score, kpts, kpt_scores in people:
            flat = np.concatenate(
                [kpts, np.ones((len(kpts), 1))], axis=1).reshape(-1)
            results.append({
                'image_id': img_info['id'],
                'category_id': 1,
                'keypoints': [round(float(v), 2) for v in flat],
                'score': score,
            })

    sub_ann = args.ann
    if args.limit:
        import tempfile
        with open(args.ann) as f:
            coco = json.load(f)
        ids = {i['id'] for i in images}
        coco['images'] = images
        coco['annotations'] = [a for a in coco['annotations']
                               if a['image_id'] in ids]
        sub_ann = tempfile.mktemp(suffix='.json')
        with open(sub_ann, 'w') as f:
            json.dump(coco, f)

    metrics = coco_eval(sub_ann, results)
    times_ms = np.array(times) * 1000
    summary = {
        'model': args.model,
        'mode': args.mode,
        'num_images': len(images),
        'no_detection': misses,
        'latency_ms_median': float(np.median(times_ms)),
        'latency_ms_mean': float(times_ms.mean()),
        'latency_ms_p90': float(np.percentile(times_ms, 90)),
        **metrics,
    }
    name = args.name or os.path.splitext(
        os.path.basename(args.model.split(':')[-1]))[0] + f'_{args.mode}'
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f'{name}.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
