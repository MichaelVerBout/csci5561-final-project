"""Evaluate pose models and the HPEEC posture classifier on our own videos.

Videos are named ``<subject>_<posture>_<condition>.<ext>``, for example
``joyal_slouch_laptop-dim.mov``. ``posture`` is ``correct`` for good posture
and anything else (``slouch``, ``forward``, ``lean``, ``elbows`` ...) for a
bad one; ``condition`` describes the setup and may contain dashes.

Steps:
    extract   sample frames from every video and write a frame manifest
    pose      run pose models on all frames and cache their keypoints
    evaluate  agreement with a reference model, posture accuracy, latency

Example:
    python -m posture.own_data extract --videos data/own/videos --out data/own
    python -m posture.own_data pose --manifest data/own/frames.csv
    python -m posture.own_data evaluate --manifest data/own/frames.csv
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd

MODELS = {
    'rtmo-s_640': 'rtmo:models/onnx/rtmo-s_body7_640.onnx',
    'rtmo-s_416': 'rtmo:models/onnx/rtmo-s_body7_416.onnx',
    'rtmo-s_320': 'rtmo:models/onnx/rtmo-s_body7_320.onnx',
    'rtmo-s_sp_416': 'rtmo:models/onnx/rtmo-s_sp_416.onnx',
    'rtmo-t_416': 'rtmo:models/official/rtmo-t_8xb32-600e_body7-416x416-'
                  'f48f75cb_20231219/end2end.onnx',
    'topdown-s': 'topdown-s',
    'topdown-m': 'topdown-m',
    'topdown-x': 'topdown-x',
}
REFERENCE = 'topdown-x'
UPPER_BODY = list(range(11))  # nose .. wrists: what a desk webcam sees
VIDEO_EXT = ('.mp4', '.mov', '.m4v', '.avi', '.mkv')


def parse_name(stem: str) -> dict:
    parts = stem.split('_')
    if len(parts) < 3:
        raise ValueError(f'{stem}: expected <subject>_<posture>_<condition>')
    return {'subject': parts[0], 'posture': parts[1],
            'condition': '_'.join(parts[2:]),
            'label': int(parts[1] == 'correct')}


def cmd_extract(args):
    rows = []
    videos = sorted(f for f in os.listdir(args.videos)
                    if f.lower().endswith(VIDEO_EXT))
    for fn in videos:
        stem = os.path.splitext(fn)[0]
        meta = parse_name(stem)
        cap = cv2.VideoCapture(os.path.join(args.videos, fn))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(int(round(fps / args.fps)), 1)
        start, stop = int(args.trim * fps), n - int(args.trim * fps)
        out_dir = os.path.join(args.out, 'frames', stem)
        os.makedirs(out_dir, exist_ok=True)
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if start <= idx < stop and (idx - start) % step == 0:
                h, w = frame.shape[:2]
                s = args.max_side / max(h, w)
                if s < 1:
                    frame = cv2.resize(frame, (int(w * s), int(h * s)),
                                       interpolation=cv2.INTER_AREA)
                path = os.path.join(out_dir, f'{idx:06d}.jpg')
                cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({'frame': path, 'video': stem,
                             't_sec': round(idx / fps, 2), **meta})
            idx += 1
        cap.release()
        print(f'{fn}: {sum(r["video"] == stem for r in rows)} frames')
    df = pd.DataFrame(rows)
    path = os.path.join(args.out, 'frames.csv')
    df.to_csv(path, index=False)
    print(f'wrote {path}: {len(df)} frames from {len(videos)} videos')


def cmd_pose(args):
    from rtmo_sp.eval_coco import build
    df = pd.read_csv(args.manifest)
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.models:
        out = os.path.join(args.out_dir, f'{name}.npz')
        if os.path.exists(out) and not args.overwrite:
            print(f'{name}: cached')
            continue
        run = build(MODELS[name])
        n = len(df)
        every = args.reference_every if name == REFERENCE else 1
        kpts = np.full((n, 17, 2), np.nan, np.float32)
        scores = np.zeros((n, 17), np.float32)
        det = np.zeros(n, np.float32)
        lat = np.full(n, np.nan, np.float32)
        ran = np.arange(n) % every == 0
        for i, path in enumerate(df.frame):
            if not ran[i]:
                continue
            img = cv2.imread(path)
            t0 = time.perf_counter()
            people = run(img, 'top1')
            lat[i] = (time.perf_counter() - t0) * 1000
            if people:
                _, s, k, ks = people[0]
                kpts[i], scores[i], det[i] = k, ks, s
            if (i + 1) % 200 == 0:
                print(f'  {name}: {i + 1}/{n}', flush=True)
        np.savez(out, kpts=kpts, scores=scores, det=det, latency_ms=lat,
                 ran=ran)
        print(f'{name}: median {np.nanmedian(lat[ran][5:]):.1f} ms/frame, '
              f'{int((det > 0).sum())}/{int(ran.sum())} frames with a '
              f'person')


def pck(pred, ref, ref_scores, thr=0.2, min_ref_score=0.3):
    """Fraction of upper-body joints within ``thr`` x shoulder width of the
    reference, over joints the reference is confident about."""
    sw = np.linalg.norm(ref[:, 5] - ref[:, 6], axis=-1)
    d = np.linalg.norm(pred[:, UPPER_BODY] - ref[:, UPPER_BODY], axis=-1)
    valid = (ref_scores[:, UPPER_BODY] >= min_ref_score) & \
        np.isfinite(d) & (sw[:, None] > 1)
    hit = (d <= thr * sw[:, None]) & valid
    missing = ~np.isfinite(d) & (ref_scores[:, UPPER_BODY] >= min_ref_score)
    return hit.sum() / max(valid.sum() + missing.sum(), 1)


def posture_probs(kpts: np.ndarray, mlp) -> np.ndarray:
    from posture.hpeec import coco17_to_hpeec15, normalize, predict_proba
    probs = np.full(len(kpts), np.nan)
    ok = np.isfinite(kpts).all(axis=(1, 2))
    if ok.any():
        x = [normalize(coco17_to_hpeec15(k)) for k in kpts[ok]]
        probs[ok] = predict_proba(mlp, x)
    return probs


def smooth_per_video(df: pd.DataFrame, probs: np.ndarray,
                     window: int) -> np.ndarray:
    s = pd.Series(probs, index=df.index)
    return s.groupby(df.video).transform(
        lambda v: v.rolling(window, center=True, min_periods=1).mean()
    ).values


def classification_metrics(y, prob):
    from sklearn.metrics import accuracy_score, f1_score
    has = np.isfinite(prob)
    pred = np.where(has, prob > 0.5, 0).astype(int)  # no person -> incorrect
    out = {'accuracy': float(accuracy_score(y, pred)),
           'macro_f1': float(f1_score(y, pred, average='macro',
                                      zero_division=0))}
    for cls, name in ((1, 'recall_correct'), (0, 'recall_incorrect')):
        m = y == cls
        out[name] = float((pred[m] == cls).mean()) if m.any() else None
    return out


def cmd_evaluate(args):
    import torch
    from posture.hpeec import MLP
    df = pd.read_csv(args.manifest)
    mlp = MLP()
    mlp.load_state_dict(torch.load(args.mlp, map_location='cpu'))
    mlp.eval()

    poses = {n: dict(np.load(os.path.join(args.pose_dir, f'{n}.npz')))
             for n in args.models
             if os.path.exists(os.path.join(args.pose_dir, f'{n}.npz'))}
    ref = poses.get(REFERENCE)
    y = df.label.values
    summary, per_condition = {}, []
    for name, p in poses.items():
        ran = p.get('ran', np.ones(len(df), bool))
        probs = posture_probs(p['kpts'], mlp)
        smoothed = smooth_per_video(df[ran], probs[ran], args.smooth)
        probs, full = probs[ran], np.full(len(df), np.nan)
        full[ran] = smoothed
        row = {
            'frames_evaluated': int(ran.sum()),
            'latency_ms_median': float(np.nanmedian(p['latency_ms'][ran][5:])),
            'detection_rate': float((p['det'][ran] > 0).mean()),
            'posture_frame': classification_metrics(y[ran], probs),
            'posture_smoothed': classification_metrics(y[ran], smoothed),
        }
        if ref is not None and name != REFERENCE:
            row['pck0.2_vs_reference'] = float(
                pck(p['kpts'], ref['kpts'], ref['scores']))
        summary[name] = row
        for cond, g in df[ran].groupby('condition'):
            idx = g.index.values
            r = {'model': name, 'condition': cond, 'frames': len(idx),
                 **{f'posture_{k}': v for k, v in classification_metrics(
                     y[idx], full[idx]).items()}}
            if ref is not None and name != REFERENCE:
                r['pck0.2'] = float(pck(p['kpts'][idx], ref['kpts'][idx],
                                        ref['scores'][idx]))
            per_condition.append(r)
        df[f'prob_{name}'] = full

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump({'frames': len(df), 'videos': int(df.video.nunique()),
                   'subjects': sorted(df.subject.unique().tolist()),
                   'correct_frames': int(y.sum()),
                   'smoothing_window': args.smooth, 'models': summary},
                  f, indent=2)
    pd.DataFrame(per_condition).to_csv(
        os.path.join(args.out_dir, 'per_condition.csv'), index=False)
    df.to_csv(os.path.join(args.out_dir, 'frame_predictions.csv'),
              index=False)

    print(f'{len(df)} frames, {df.video.nunique()} videos, '
          f'{int(y.sum())} correct-posture frames')
    print(f'{"model":16s} {"ms":>6s} {"det%":>6s} {"PCK":>6s} '
          f'{"acc":>6s} {"F1":>6s} {"acc_s":>6s} {"F1_s":>6s}')
    for name, r in summary.items():
        print(f'{name:16s} {r["latency_ms_median"]:6.1f} '
              f'{100 * r["detection_rate"]:6.1f} '
              f'{r.get("pck0.2_vs_reference", float("nan")):6.3f} '
              f'{r["posture_frame"]["accuracy"]:6.3f} '
              f'{r["posture_frame"]["macro_f1"]:6.3f} '
              f'{r["posture_smoothed"]["accuracy"]:6.3f} '
              f'{r["posture_smoothed"]["macro_f1"]:6.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('extract')
    p.add_argument('--videos', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--fps', type=float, default=2.0)
    p.add_argument('--trim', type=float, default=2.0,
                   help='seconds skipped at the start and end of each video')
    p.add_argument('--max-side', type=int, default=1280)

    p = sub.add_parser('pose')
    p.add_argument('--manifest', required=True)
    p.add_argument('--models', nargs='+', default=list(MODELS))
    p.add_argument('--out-dir', default='results/own/pose')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--reference-every', type=int, default=4,
                   help=f'run the slow {REFERENCE} reference on every Nth '
                   'frame only')

    p = sub.add_parser('evaluate')
    p.add_argument('--manifest', required=True)
    p.add_argument('--models', nargs='+', default=list(MODELS))
    p.add_argument('--pose-dir', default='results/own/pose')
    p.add_argument('--mlp', default='models/posture/hpeec_mlp_faithful.pt')
    p.add_argument('--smooth', type=int, default=5,
                   help='frames averaged per video for the smoothed metrics')
    p.add_argument('--out-dir', default='results/own')

    args = parser.parse_args()
    {'extract': cmd_extract, 'pose': cmd_pose,
     'evaluate': cmd_evaluate}[args.cmd](args)


if __name__ == '__main__':
    main()
