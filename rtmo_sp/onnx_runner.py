"""Run RTMO ONNX models (our exports or the official MMDeploy ones)."""
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Person:
    bbox: np.ndarray        # (4,) x1, y1, x2, y2 in original image pixels
    score: float
    keypoints: np.ndarray   # (17, 2) in original image pixels
    keypoint_scores: np.ndarray  # (17,)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return np.array(keep, dtype=np.int64)


class RTMOOnnx:
    """Letterbox like MMPose's BottomupResize (top-left aligned, pad 114),
    run the model, then keep either the single best person (``top1``) or all
    people after NMS (``multi``)."""

    def __init__(self, path: str, threads: Optional[int] = None,
                 providers: Optional[List[str]] = None):
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            path, opts, providers=providers or ['CPUExecutionProvider'])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])
        if not isinstance(inp.shape[2], int) or inp.shape[2] != inp.shape[3]:
            raise ValueError(f'expected a fixed square input, got {inp.shape}')

    def preprocess(self, img: np.ndarray):
        h, w = img.shape[:2]
        ratio = min(self.size / h, self.size / w)
        nh, nw = int(round(h * ratio)), int(round(w * ratio))
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh),
                                      interpolation=cv2.INTER_LINEAR)
        tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        return tensor, ratio

    def infer_raw(self, tensor: np.ndarray):
        dets, kpts = self.session.run(None, {self.input_name: tensor})
        return dets[0], kpts[0]

    def __call__(self, img: np.ndarray, mode: str = 'top1',
                 score_thr: float = 0.1, nms_thr: float = 0.65
                 ) -> List[Person]:
        tensor, ratio = self.preprocess(img)
        dets, kpts = self.infer_raw(tensor)
        return self.postprocess(dets, kpts, ratio, mode, score_thr, nms_thr)

    @staticmethod
    def postprocess(dets, kpts, ratio, mode='top1', score_thr=0.1,
                    nms_thr=0.65) -> List[Person]:
        scores = dets[:, 4]
        valid = scores >= score_thr
        if mode == 'top1':
            if not valid.any():
                return []
            keep = np.array([int(np.argmax(scores))])
        elif mode == 'multi':
            idx = np.nonzero(valid)[0]
            keep = idx[nms(dets[idx, :4], scores[idx], nms_thr)]
        else:
            raise ValueError(mode)
        return [
            Person(bbox=dets[i, :4] / ratio, score=float(scores[i]),
                   keypoints=kpts[i, :, :2] / ratio,
                   keypoint_scores=kpts[i, :, 2]) for i in keep
        ]
