"""Reimplementation of the HPEEC posture classifier (Dibenedetto et al.,
"Human Pose Estimation for Explainable Corrective Feedbacks in Office Spaces",
UMAP Adjunct 2024) and the keypoint conversion that lets it run on RTMO.

HPEEC input: the first 15 joints of ViTPose's ``coco_25`` layout as
(y, x) pairs, min-max normalised jointly over both coordinates:

    0 nose, 1 l_eye, 2 r_eye, 3 l_ear, 4 r_ear, 5 neck, 6 l_shoulder,
    7 r_shoulder, 8 l_elbow, 9 r_elbow, 10 l_wrist, 11 r_wrist,
    12 l_hip, 13 r_hip, 14 hip (mid-hip)
"""
import os
import re
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

NUM_JOINTS = 15
LABELS = ['[INcorrect_posture]', '[correct_posture]']  # index 1 = correct


def coco17_to_hpeec15(kpts_xy: np.ndarray) -> np.ndarray:
    """(17, 2) COCO keypoints in (x, y) -> (15, 2) HPEEC joints in (y, x).
    Neck and mid-hip are midpoints of the shoulders and hips."""
    k = np.asarray(kpts_xy, dtype=np.float32)
    out = np.empty((NUM_JOINTS, 2), dtype=np.float32)
    out[0:5] = k[0:5]
    out[5] = (k[5] + k[6]) / 2
    out[6:14] = k[5:13]
    out[14] = (k[11] + k[12]) / 2
    return out[:, ::-1].copy()


def normalize(joints_yx: np.ndarray) -> np.ndarray:
    """HPEEC's normalisation: one min/max over all 30 values."""
    v = np.asarray(joints_yx, dtype=np.float32)
    lo, hi = v.min(), v.max()
    return (v - lo) / max(hi - lo, 1.0)


class MLP(nn.Module):
    """HPEEC's classifier: 30 -> 64 -> 32 -> 2 with a sigmoid output."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2 * NUM_JOINTS, 64), nn.ReLU(), nn.Linear(64, 32),
            nn.ReLU(), nn.Linear(32, num_classes))

    def forward(self, x):
        return torch.sigmoid(self.layers(x.flatten(start_dim=1)))


def load_hpeec(root: str) -> pd.DataFrame:
    """One row per keypoint file, with subject, augmentation flag, label and
    the normalised (15, 2) input. Augmented (vertically flipped) copies are
    kept only for correct postures, as in the paper."""
    labels = pd.read_csv(os.path.join(root, 'labels/result/labels_for_train.csv'))
    label_of = dict(zip(labels['filename'], labels['label']))
    rows = []
    for folder, augmented in (('keypoints', False),
                              ('keypoints_augmented', True)):
        for fn in sorted(os.listdir(os.path.join(root, folder))):
            m = re.match(r'(?:augmented_)?([a-zA-Z]+)_(\d+)_(\d+)\.jpg\.npy',
                         fn)
            if not m:
                continue
            label = label_of.get(fn.replace('augmented_', '')[:-4])
            if label is None or (augmented and label != LABELS[1]):
                continue
            kpts = np.load(os.path.join(root, folder, fn))
            rows.append({
                'file': fn,
                'subject': m.group(1),
                'clip': int(m.group(2)),
                'augmented': augmented,
                'label': LABELS.index(label),
                'x': normalize(kpts[:NUM_JOINTS, :2]),
            })
    return pd.DataFrame(rows)


def train_mlp(x: np.ndarray, y: np.ndarray, epochs: int = 1000,
              lr: float = 1e-3, batch_size: int = 20, seed: int = 42,
              faithful: bool = True) -> Tuple[MLP, list]:
    """Train the MLP.

    ``faithful=True`` follows the released code: BCE weighted by each class's
    training *frequency* (so the majority class gets the larger weight) and
    the final-epoch model is returned (the original keeps a reference, not a
    copy, of the "best" model). ``faithful=False`` uses inverse-frequency
    weights and returns the lowest-training-loss weights.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    freq = np.bincount(y, minlength=2) / len(y)
    w = freq if faithful else (1.0 / np.maximum(freq, 1e-6)) / 2
    loss_fn = nn.BCELoss(weight=torch.tensor(w, dtype=torch.float32))

    xt = torch.tensor(np.stack(x), dtype=torch.float32)
    yt = torch.nn.functional.one_hot(torch.tensor(y), 2).float()
    best_loss, best_state, history = np.inf, None, []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        total, batches = 0.0, 0
        for i in range(0, len(xt), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item()
            batches += 1
        avg = total / batches
        history.append(avg)
        if not faithful and avg < best_loss:
            best_loss = avg
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_proba(model: MLP, x: np.ndarray) -> np.ndarray:
    """Probability of the 'correct posture' class for (N, 15, 2) inputs."""
    out = model(torch.tensor(np.stack(x), dtype=torch.float32)).numpy()
    return out[:, 1] / np.clip(out.sum(axis=1), 1e-6, None)
