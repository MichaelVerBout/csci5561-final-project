"""Export an RTMO checkpoint to ONNX at a fixed square input size.

Unlike MMDeploy's export, the graph has no NMS: it returns the ``topk``
highest-scoring grid cells, already decoded. NMS (or top-1 selection for
single-person use) happens in ``rtmo_sp.onnx_runner``, which keeps the graph
small and supported by onnxruntime-web.

Input:  ``input``     float32 (1, 3, S, S), BGR, 0-255, letterboxed
Output: ``dets``      float32 (1, K, 5)     x1, y1, x2, y2, score
        ``keypoints`` float32 (1, K, 17, 3) x, y, visibility

Example:
    python -m rtmo_sp.export_onnx --config rtmo_sp/configs/rtmo-s_sp_coco.py \
        --checkpoint work_dirs/rtmo-s_sp_416/best_coco_AP_epoch_30.pth \
        --size 416 --out models/rtmo-s_sp_416.onnx
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn


class RTMOExportWrapper(nn.Module):

    def __init__(self, model: nn.Module, topk: int):
        super().__init__()
        self.model = model
        self.topk = topk

    def forward(self, img: torch.Tensor):
        from mmpose.structures.bbox import bbox_xyxy2cs

        head = self.model.head
        feats = self.model.extract_feat(img)
        cls_scores, bbox_preds, _, kpt_vis, pose_vecs = head.head_module(
            feats)[:5]

        scores = head._flatten_predictions(cls_scores).sigmoid()[..., 0]
        bboxes = head.decode_bbox(
            head._flatten_predictions(bbox_preds), head.flatten_priors,
            head.flatten_stride)
        vis = head._flatten_predictions(kpt_vis).sigmoid()
        vecs = head._flatten_predictions(pose_vecs)

        top_scores, idx = scores.topk(self.topk, dim=1)
        idx = idx[0]
        bboxes = bboxes[:, idx]
        vis = vis[:, idx]
        vecs = vecs[:, idx]
        grids = head.flatten_priors[idx].unsqueeze(0)

        bbox_cs = torch.cat(bbox_xyxy2cs(bboxes, head.bbox_padding), dim=-1)
        kpts = head.dcc.forward_test(vecs, bbox_cs, grids)
        if kpts.dim() == 3:
            kpts = kpts.unsqueeze(0)

        dets = torch.cat([bboxes, top_scores.unsqueeze(-1)], dim=-1)
        keypoints = torch.cat([kpts, vis.unsqueeze(-1)], dim=-1)
        return dets, keypoints


def build_model(config: str, checkpoint: str, size: int):
    from mmengine.config import Config
    from mmpose.apis import init_model
    from mmpose.utils import register_all_modules

    register_all_modules()
    cfg = Config.fromfile(config)
    cfg.model.test_cfg.input_size = (size, size)
    if cfg.model.backbone.get('init_cfg') is not None:
        cfg.model.backbone.init_cfg = None
    model = init_model(cfg, checkpoint, device='cpu')
    model.eval()
    model.switch_to_deploy()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--size', type=int, required=True)
    parser.add_argument('--topk', type=int, default=20)
    parser.add_argument('--out', required=True)
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()

    model = build_model(args.config, args.checkpoint, args.size)
    wrapper = RTMOExportWrapper(model, args.topk).eval()
    dummy = torch.randint(0, 255, (1, 3, args.size, args.size)).float()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with torch.no_grad():
        ref_dets, ref_kpts = wrapper(dummy)
        torch.onnx.export(
            wrapper,
            dummy,
            args.out,
            input_names=['input'],
            output_names=['dets', 'keypoints'],
            opset_version=args.opset,
            do_constant_folding=True)

    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(onnx.load(args.out))
    sess = ort.InferenceSession(args.out, providers=['CPUExecutionProvider'])
    dets, kpts = sess.run(None, {'input': dummy.numpy()})
    print(f'exported {args.out} '
          f'({os.path.getsize(args.out) / 1e6:.1f} MB); max |torch - onnx|: '
          f'dets {np.abs(dets - ref_dets.numpy()).max():.2e}, '
          f'keypoints {np.abs(kpts - ref_kpts.numpy()).max():.2e}')


if __name__ == '__main__':
    main()
