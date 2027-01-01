#!/usr/bin/env python3
"""Evaluate an end2end pose ONNX (output0 [1,300,18]) on a rendered split list.

Letterboxes each image (black, centred) to the model's own input shape, square
or not. Per --conf: box recall/precision (IoU >= 0.5, class-agnostic), class
accuracy on matched boxes (and by plate width), false alarms on empty images and
unmatched boxes, keypoint error against the labels and IPPE pass rate (all 4
keypoint conf >= 0.5 and IPPE reprojection <= 3 px, intrinsics from truth/).
Also recall, class accuracy and keypoint error by distance, accuracy and confusion per
class, wrong-colour matches, and predictions that land on unlit panels.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

WIDTH_BUCKETS = ((0, 10, '<10px'), (10, 20, '10-20px'), (20, 1e9, '20px+'))
DIST_BUCKETS = ((0, 2, '0-2m'), (2, 4, '2-4m'), (4, 6, '4-6m'), (6, 8, '6-8m'), (8, 1e9, '8m+'))


def dist_bucket(d):
    return next(n for lo, hi, n in DIST_BUCKETS if lo <= d < hi)


def read_labels(path: Path, w: int, h: int):
    boxes, cids, kpts = [], [], []
    for line in path.read_text().splitlines():
        if line.strip():
            v = list(map(float, line.split()))
            cid, cx, cy, bw, bh = v[:5]
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            cids.append(int(cid))
            kpts.append(np.array(v[5:17] if len(v) == 17 else [0.0] * 12).reshape(4, 3) * [w, h, 1])  # real labels may have no corners
    return np.clip(np.array(boxes, float).reshape(-1, 4), 0, [w, h, w, h]), cids, kpts


def iou(box, boxes):
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area(box) + area(boxes) - inter, 1e-9)


def left_out(image: Path):
    """Boxes where a detection counts neither way: lit panels too hidden or thin to label (truth's `skipped`),
    or, for real frames, the boxes in ignore/."""
    truth, marked = image.parent.parent / 'truth' / f'{image.stem}.json', image.parent.parent / 'ignore' / f'{image.stem}.txt'
    boxes = []
    if truth.is_file():
        for q in json.loads(truth.read_text()).get('skipped', []):
            boxes += [q['box'], q['seen_box']] if q['ignore'] else []
    if marked.is_file():
        boxes += [list(map(float, line.split())) for line in marked.read_text().splitlines() if line.strip()]
    return np.array(boxes, float).reshape(-1, 4)


def on_left_out(box, ignore):
    """True if an unmatched detection sits on a left-out panel: IoU >= 0.3, or half of the detection inside it."""
    if not len(ignore):
        return False
    w = np.clip(np.minimum(box[2], ignore[:, 2]) - np.maximum(box[0], ignore[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], ignore[:, 3]) - np.maximum(box[1], ignore[:, 1]), 0, None)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    return bool(iou(box, ignore).max() >= 0.3 or (w * h / area).max() >= 0.5)


def infer(sess, bgr, in_h, in_w):
    """Centred black letterbox to (in_h, in_w); rows mapped back to image pixels."""
    h, w = bgr.shape[:2]
    s = min(in_w / w, in_h / h)
    rw, rh = int(w * s), int(h * s)
    px, py = (in_w - rw) // 2, (in_h - rh) // 2
    canvas = np.zeros((in_h, in_w, 3), np.uint8)
    canvas[py:py + rh, px:px + rw] = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None], np.float32) / 255
    (out,) = sess.run(['output0'], {'images': x})
    rows = out[0].copy()
    rows[:, [0, 2, 6, 9, 12, 15]] = (rows[:, [0, 2, 6, 9, 12, 15]] - px) / s
    rows[:, [1, 3, 7, 10, 13, 16]] = (rows[:, [1, 3, 7, 10, 13, 16]] - py) / s
    rows[:, :4] = np.clip(rows[:, :4], 0, [w, h, w, h])
    return rows[np.argsort(-rows[:, 4])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--list', required=True, type=Path)
    p.add_argument('--conf', type=float, nargs='+', default=[0.25])
    p.add_argument('--keypoints', type=Path, help='armor-gen keypoints.json (default: beside the split)')
    p.add_argument('--out', type=Path)
    a = p.parse_args()

    sess = ort.InferenceSession(a.model, providers=['CPUExecutionProvider'])
    _, _, in_h, in_w = sess.get_inputs()[0].shape
    imgs = [Path(l.strip()) for l in a.list.read_text().splitlines() if l.strip()]
    kp_json = a.keypoints or imgs[0].parents[2] / 'keypoints.json'
    obj = np.array(json.loads(kp_json.read_text())['keypoints_panel_m'], np.float64)
    obj = obj[:, :3] * [1, -1, 1]  # panel y-up -> image y-down for IPPE
    obj[:, 2] = 0.0
    st = {c: dict(labels=0, matched=0, preds=0, fp=0, id_ok=0, empty=0, fp_empty=0, ippe=0, kpt_err=[],
                  width={b[2]: [0, 0] for b in WIDTH_BUCKETS},
                  dist={b[2]: dict(labels=0, matched=0, id_ok=0, err=[]) for b in DIST_BUCKETS}, cls=np.zeros((8, 9), int), dark=0, on_dark=0) for c in a.conf}
    for ip in imgs:
        bgr = cv2.imread(str(ip))
        h, w = bgr.shape[:2]
        truth = json.loads((ip.parent.parent / 'truth' / f'{ip.stem}.json').read_text())
        f = w / (2 * np.tan(np.radians(truth['hfov_degrees']) / 2))
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
        boxes, cids, kpts = read_labels(ip.parent.parent / 'labels' / f'{ip.stem}.txt', w, h)
        dists = [dist_bucket(float(np.linalg.norm(q['position']))) for q in truth['panels']]
        dark = np.array([u['box'] for u in truth.get('unlabelled', [])], float).reshape(-1, 4)
        rows, ignore = infer(sess, bgr, in_h, in_w), left_out(ip)
        for c, s in st.items():
            kept = rows[rows[:, 4] >= c]
            kept = kept[[not on_left_out(r[:4], ignore) or bool(len(boxes) and iou(r[:4], boxes).max() >= 0.5) for r in kept]] if len(kept) else kept
            s['labels'] += len(boxes)
            s['preds'] += len(kept)
            s['dark'] += len(dark)
            for d, k in zip(dists, cids):
                s['dist'][d]['labels'] += 1
                s['cls'][k, 8] += 1
            if not len(boxes):
                s['empty'] += 1
                s['fp_empty'] += bool(len(kept))
                s['fp'] += len(kept)
                s['on_dark'] += sum(len(dark) > 0 and iou(r[:4], dark).max() >= 0.5 for r in kept)
                continue
            free = np.ones(len(boxes), bool)
            for r in kept:
                ov = iou(r[:4], boxes)
                ov[~free] = -1
                k = int(np.argmax(ov))
                if ov[k] < 0.5:
                    s['fp'] += 1
                    s['on_dark'] += len(dark) > 0 and iou(r[:4], dark).max() >= 0.5
                    continue
                free[k] = False
                s['matched'] += 1
                ok = int(r[5]) == cids[k]
                s['id_ok'] += ok
                s['cls'][cids[k], int(r[5])] += 1
                db = s['dist'][dists[k]]
                db['matched'] += 1
                db['id_ok'] += ok
                bw = boxes[k, 2] - boxes[k, 0]
                name = next(n for lo, hi, n in WIDTH_BUCKETS if lo <= bw < hi)
                s['width'][name][0] += 1
                s['width'][name][1] += ok
                pk = r[6:18].reshape(4, 3)
                vis = kpts[k][:, 2] > 0
                err = np.linalg.norm(pk[vis, :2] - kpts[k][vis, :2], axis=1).tolist()
                s['kpt_err'].extend(err)
                db['err'].extend(err)
                if np.all(pk[:, 2] >= 0.5):
                    okp, rv, tv, _ = cv2.solvePnPGeneric(obj, pk[:, :2].astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
                    if okp and rv:
                        proj, _ = cv2.projectPoints(obj, rv[0], tv[0], K, None)
                        if np.mean(np.linalg.norm(proj.reshape(-1, 2) - pk[:, :2], axis=1)) <= 3.0:
                            s['ippe'] += 1
    report = []
    for c, s in st.items():
        e = np.array(s['kpt_err']) if s['kpt_err'] else np.zeros(1)
        report.append({
            'conf': c, 'images': len(imgs), 'labels': s['labels'], 'preds': s['preds'], 'matched': s['matched'],
            'box_recall': s['matched'] / max(1, s['labels']),
            'box_precision': s['matched'] / max(1, s['preds']),
            'cls_acc_matched': s['id_ok'] / max(1, s['matched']),
            'id_acc_by_width': {n: (ok / m if m else None) for n, (m, ok) in s['width'].items()},
            'plates_by_width': {n: m for n, (m, ok) in s['width'].items()},
            'false_positives': s['fp'], 'empty_imgs': s['empty'], 'fp_empty_imgs': s['fp_empty'],
            'ippe_pass_rate': s['ippe'] / max(1, s['matched']),
            'kpt_err_px_median': float(np.median(e)), 'kpt_err_px_p90': float(np.percentile(e, 90)),
            'kpt_err_px_mean': float(e.mean()),
            'by_distance': {n: dict(labels=b['labels'], recall=b['matched'] / max(1, b['labels']), cls_acc=b['id_ok'] / max(1, b['matched']),
                                    kpt_err_px_median=float(np.median(b['err'])) if b['err'] else None) for n, b in s['dist'].items()},
            'by_class': [dict(cls=i, labels=int(c[8]), recall=int(c[:8].sum()) / max(1, int(c[8])), cls_acc=int(c[i]) / max(1, int(c[:8].sum())),
                              predicted_as=c[:8].tolist()) for i, c in enumerate(s['cls'])],
            'colour_acc_matched': float(s['cls'][:4, :4].sum() + s['cls'][4:, 4:8].sum()) / max(1, s['matched']),
            'unlit_panels': s['dark'], 'detections_on_unlit': int(s['on_dark']),
        })
    text = json.dumps({'model': a.model, 'list': str(a.list), 'input_hw': [in_h, in_w], 'results': report}, indent=2)
    if a.out:
        a.out.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
