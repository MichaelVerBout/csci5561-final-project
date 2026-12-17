"""Data augmentation that imitates a laptop webcam looking at a seated person."""
from typing import Dict, Optional, Tuple

import numpy as np
from mmcv.transforms import BaseTransform
from mmcv.transforms.utils import cache_randomness

from mmpose.registry import TRANSFORMS

# COCO-17 indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12


def desk_crop_window(kpts: np.ndarray, vis: np.ndarray, bbox: np.ndarray,
                     img_w: int, img_h: int, cut: float, margin_left: float,
                     margin_right: float, margin_top: float,
                     min_crop_size: int = 32
                     ) -> Optional[Tuple[int, int, int, int]]:
    """Crop window (x1, y1, x2, y2) around one person, cut ``cut`` torso
    lengths below the shoulders, or None if the person lacks visible
    shoulders and hips."""
    if not (vis[L_SHOULDER] and vis[R_SHOULDER]):
        return None
    hips = [i for i in (L_HIP, R_HIP) if vis[i]]
    if not hips:
        return None

    shoulder_y = kpts[[L_SHOULDER, R_SHOULDER], 1].mean()
    hip_y = kpts[hips, 1].mean()
    torso = hip_y - shoulder_y
    if torso <= 1:
        return None

    cut_y = shoulder_y + cut * torso
    above = vis.astype(bool) & (kpts[:, 1] < cut_y)
    if above.sum() < 3:
        return None

    px1, px2 = kpts[above, 0].min(), kpts[above, 0].max()
    pw = max(px2 - px1, bbox[2] - bbox[0], 1.0)
    top = min(kpts[above, 1].min(), bbox[1])

    x1 = int(np.clip(px1 - margin_left * pw, 0, img_w - 1))
    x2 = int(np.clip(px2 + margin_right * pw, x1 + 1, img_w))
    y1 = int(np.clip(top - margin_top * torso, 0, img_h - 1))
    y2 = int(np.clip(cut_y, y1 + 1, img_h))
    if x2 - x1 < min_crop_size or y2 - y1 < min_crop_size:
        return None
    return x1, y1, x2, y2


@TRANSFORMS.register_module()
class DeskCrop(BaseTransform):
    """Crop the image around the largest person and cut it between the chest
    and just below the hips, so the lower body disappears as it would behind
    a desk.

    The cut height is ``shoulder_y + u * torso`` with ``u ~ U(cut_range)``.
    Keypoints that fall outside the crop are marked invisible, boxes are
    clipped to the crop, and instance areas are scaled by the fraction of the
    box that survives (COCO areas describe the visible part of a person).

    Must run before any geometric transform that adds ``warp_mat``.

    Args:
        prob: Probability of applying the crop.
        cut_range: Range of the cut height in torso lengths below the
            shoulders. 0.35 is mid-chest, 1.15 is just below the hips.
        side_margin: Range of horizontal padding around the person, as a
            fraction of the person's width.
        top_margin: Range of padding above the head, in torso lengths.
        min_crop_size: Skip the crop if it would be smaller than this (px).
    """

    def __init__(self,
                 prob: float = 0.5,
                 cut_range: Tuple[float, float] = (0.35, 1.15),
                 side_margin: Tuple[float, float] = (0.1, 0.6),
                 top_margin: Tuple[float, float] = (0.05, 0.5),
                 min_crop_size: int = 32) -> None:
        super().__init__()
        self.prob = prob
        self.cut_range = cut_range
        self.side_margin = side_margin
        self.top_margin = top_margin
        self.min_crop_size = min_crop_size

    @cache_randomness
    def _sample(self) -> Tuple[bool, float, float, float, float]:
        return (np.random.rand() < self.prob,
                np.random.uniform(*self.cut_range),
                np.random.uniform(*self.side_margin),
                np.random.uniform(*self.side_margin),
                np.random.uniform(*self.top_margin))

    def transform(self, results: Dict) -> Dict:
        params = self._sample()
        if not params[0]:
            return results
        kpts_all = results.get('keypoints')
        if kpts_all is None or len(kpts_all) == 0:
            return results

        vis_all = results['keypoints_visible']
        vis2d = vis_all[..., 0] if vis_all.ndim == 3 else vis_all
        bboxes = results['bbox']
        img_h, img_w = results['img'].shape[:2]

        main = int(np.argmax((bboxes[:, 2] - bboxes[:, 0]) *
                             (bboxes[:, 3] - bboxes[:, 1])))
        _, cut, m_left, m_right, m_top = params
        window = desk_crop_window(kpts_all[main], vis2d[main], bboxes[main],
                                  img_w, img_h, cut, m_left, m_right, m_top,
                                  self.min_crop_size)
        if window is None:
            return results
        x1, y1, x2, y2 = window

        results['img'] = results['img'][y1:y2, x1:x2]
        results['img_shape'] = results['img'].shape[:2]
        crop_w, crop_h = x2 - x1, y2 - y1

        kpts = kpts_all - np.array([x1, y1], dtype=kpts_all.dtype)
        outside = ((kpts[..., 0] < 0) | (kpts[..., 0] >= crop_w) |
                   (kpts[..., 1] < 0) | (kpts[..., 1] >= crop_h))
        vis_all = vis_all.copy()
        vis_all[outside] = 0
        results['keypoints'] = kpts
        results['keypoints_visible'] = vis_all

        old_wh = np.clip(bboxes[:, 2:] - bboxes[:, :2], 1e-6, None)
        new = bboxes - np.array([x1, y1, x1, y1], dtype=bboxes.dtype)
        new[:, 0::2] = new[:, 0::2].clip(0, crop_w)
        new[:, 1::2] = new[:, 1::2].clip(0, crop_h)
        new_wh = np.clip(new[:, 2:] - new[:, :2], 0, None)
        results['bbox'] = new

        if 'area' in results:
            frac = (new_wh.prod(axis=1) / old_wh.prod(axis=1)).astype(
                np.float32)
            results['area'] = results['area'] * frac
        if 'num_keypoints' in results:
            results['num_keypoints'] = [
                int(v) for v in (vis2d.astype(bool) & ~outside).sum(axis=1)
            ]
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(prob={self.prob}, '
                f'cut_range={self.cut_range})')
