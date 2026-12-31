#!/usr/bin/env python3
"""Export a YOLO26 pose checkpoint to the robot's static ONNX: images [1,3,H,W] -> output0 [1,300,18].

Turns the end-to-end head on first: a checkpoint saved without it exports the raw head
([1,24,N]) without any error. Runs on the CPU and checks the shapes.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--shape', type=int, nargs=2, default=(960, 960), metavar=('H', 'W'))
    a = p.parse_args()
    h, w = a.shape
    with tempfile.TemporaryDirectory() as tmp:
        pt = Path(shutil.copy(a.weights, tmp))
        model = YOLO(str(pt))
        head = model.model.model[-1]
        head.end2end, head.agnostic_nms = True, True
        made = model.export(format='onnx', imgsz=[h, w], dynamic=False, nms=False, agnostic_nms=True, simplify=True, batch=1, device='cpu')
        onnx.checker.check_model(onnx.load(made))
        sess = ort.InferenceSession(made, providers=['CPUExecutionProvider'])
        (inp,), (out,) = sess.get_inputs(), sess.get_outputs()
        got = (inp.name, list(inp.shape), out.name, list(out.shape))
        if got != ('images', [1, 3, h, w], 'output0', [1, 300, 18]):
            raise SystemExit(f'wrong ONNX interface: {got}')
        if sess.run(['output0'], {'images': np.zeros((1, 3, h, w), np.float32)})[0].shape != (1, 300, 18):
            raise SystemExit('wrong output shape')
        shutil.move(made, a.out)
    print(a.out, got)


if __name__ == '__main__':
    main()
