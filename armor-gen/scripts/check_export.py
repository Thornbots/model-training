#!/usr/bin/env python3
"""Check that an exported ONNX gives the same detections as its checkpoint on real images.

Same letterbox as eval_gate.py, both on the CPU in float32. The checkpoint runs with the
end-to-end head on, as export_onnx.py exports it. Rows at or above --conf are paired by
class and box; the exit code is 1 on any unpaired row or a difference over the limits.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from eval_gate import infer, iou


class Checkpoint:
    """The checkpoint behind the onnxruntime call that infer() makes."""

    def __init__(self, path):
        self.net = YOLO(str(path)).model.float().eval()
        head = self.net.model[-1]
        head.end2end, head.agnostic_nms = True, True

    def run(self, _names, feed):
        with torch.inference_mode():
            out = self.net(torch.from_numpy(feed['images']))
        return [(out[0] if isinstance(out, (tuple, list)) else out).numpy()]


def pair(a, b):
    """Pairs of rows with the same class and IoU >= 0.9, then the unpaired counts of a and b."""
    free, pairs = np.ones(len(b), bool), []
    for r in a:
        ov = np.where(free & (b[:, 5] == r[5]), iou(r[:4], b[:, :4]), -1) if len(b) else np.array([-1.0])
        k = int(np.argmax(ov))
        if ov[k] >= 0.9:
            free[k] = False
            pairs.append((r, b[k]))
    return pairs, len(a) - len(pairs), int(free.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights', type=Path)
    p.add_argument('onnx', type=Path)
    p.add_argument('images', type=Path, nargs='+')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--max-px', type=float, default=0.1)
    p.add_argument('--max-conf', type=float, default=0.005)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(a.onnx), opt, providers=['CPUExecutionProvider'])
    (inp,), (out,) = sess.get_inputs(), sess.get_outputs()
    _, _, h, w = inp.shape
    ckpt = Checkpoint(a.weights)
    n, lost, extra, box, kpt, conf = 0, 0, 0, [0.0], [0.0], [0.0]
    for path in a.images:
        bgr = cv2.imread(str(path))
        rows = [r[r[:, 4] >= a.conf] for r in (infer(ckpt, bgr, h, w), infer(sess, bgr, h, w))]
        pairs, only_pt, only_onnx = pair(*rows)
        n, lost, extra = n + len(pairs), lost + only_pt, extra + only_onnx
        for x, y in pairs:
            d = np.abs(x - y)
            box.append(float(d[:4].max()))
            kpt.append(float(d[[6, 7, 9, 10, 12, 13, 15, 16]].max()))
            conf.append(float(d[[4, 8, 11, 14, 17]].max()))
    res = dict(images=len(a.images), conf=a.conf, input=list(inp.shape), output=list(out.shape), same_detections=n,
               only_checkpoint=lost, only_onnx=extra, max_box_px=max(box), max_keypoint_px=max(kpt), max_conf_difference=max(conf))
    res['same'] = bool(n and not lost and not extra and max(box + kpt) <= a.max_px and max(conf) <= a.max_conf)
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.write_text(json.dumps(res, indent=2) + '\n')
    raise SystemExit(not res['same'])


if __name__ == '__main__':
    main()
