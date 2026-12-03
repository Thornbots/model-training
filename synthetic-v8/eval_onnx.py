#!/usr/bin/env python3
"""Evaluate an end2end pose ONNX (output0 [1,300,18]) on a YOLO image list.

Reports box recall/precision (IoU >= 0.5, class-agnostic), plate-ID accuracy on
matched boxes, ID accuracy by plate width and false-alarm images, for each
--conf. Labels sit beside images (images/x.jpg -> labels/x.txt).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

WIDTH_BUCKETS = ((0, 10, '<10px'), (10, 20, '10-20px'), (20, 1e9, '20px+'))


def read_labels(path: Path, w: int, h: int):
    boxes, cids = [], []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                cid, cx, cy, bw, bh = map(float, line.split()[:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                cids.append(int(cid))
    return np.clip(np.array(boxes, float).reshape(-1, 4), 0, [w, h, w, h]), cids


def iou(box, boxes):
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area(box) + area(boxes) - inter, 1e-9)


def infer(sess, bgr, size):
    """Letterbox like the Isaac ROS encoder; return rows in image pixels."""
    h, w = bgr.shape[:2]
    s = min(size / w, size / h)
    rw, rh = int(w * s), int(h * s)
    px, py = (size - rw) // 2, (size - rh) // 2
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[py:py + rh, px:px + rw] = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None], np.float32) / 255
    (out,) = sess.run(['output0'], {'images': x})
    rows = out[0].copy()
    rows[:, [0, 2]] = (rows[:, [0, 2]] - px) / s
    rows[:, [1, 3]] = (rows[:, [1, 3]] - py) / s
    rows[:, :4] = np.clip(rows[:, :4], 0, [w, h, w, h])
    return rows[np.argsort(-rows[:, 4])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--list', required=True, type=Path, help='text file, one image path per line')
    p.add_argument('--conf', type=float, nargs='+', default=[0.25])
    p.add_argument('--out', type=Path)
    a = p.parse_args()

    sess = ort.InferenceSession(a.model, providers=ort.get_available_providers())
    size = sess.get_inputs()[0].shape[2]
    stats = {c: dict(labels=0, matched=0, preds=0, id_ok=0, empty_imgs=0, fp_empty_imgs=0,
                     width={b[2]: [0, 0] for b in WIDTH_BUCKETS}) for c in a.conf}
    for line in a.list.read_text().splitlines():
        if not line.strip():
            continue
        ip = Path(line.strip())
        bgr = cv2.imread(str(ip))
        h, w = bgr.shape[:2]
        truths, cids = read_labels(ip.parent.parent / 'labels' / f'{ip.stem}.txt', w, h)
        rows = infer(sess, bgr, size)
        for c, st in stats.items():
            kept = rows[rows[:, 4] >= c]
            st['labels'] += len(truths)
            st['preds'] += len(kept)
            if not len(truths):
                st['empty_imgs'] += 1
                st['fp_empty_imgs'] += bool(len(kept))
                continue
            free = np.ones(len(truths), bool)
            for r in kept:
                ov = iou(r[:4], truths)
                ov[~free] = -1
                k = int(np.argmax(ov))
                if ov[k] < 0.5:
                    continue
                free[k] = False
                st['matched'] += 1
                ok = int(r[5]) == cids[k]
                st['id_ok'] += ok
                bw = truths[k, 2] - truths[k, 0]
                name = next(n for lo, hi, n in WIDTH_BUCKETS if lo <= bw < hi)
                st['width'][name][0] += 1
                st['width'][name][1] += ok
    report = []
    for c, st in stats.items():
        report.append({
            'conf': c, 'images': sum(1 for l in a.list.read_text().splitlines() if l.strip()),
            'labels': st['labels'],
            'box_recall': st['matched'] / max(1, st['labels']),
            'box_precision': st['matched'] / max(1, st['preds']),
            'id_acc_matched': st['id_ok'] / max(1, st['matched']),
            'id_recall': st['id_ok'] / max(1, st['labels']),
            'id_acc_by_width': {n: (ok / m if m else None) for n, (m, ok) in st['width'].items()},
            'empty_imgs': st['empty_imgs'], 'fp_empty_imgs': st['fp_empty_imgs'],
        })
    text = json.dumps({'model': a.model, 'list': str(a.list), 'imgsz': size, 'results': report}, indent=2)
    if a.out:
        a.out.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
