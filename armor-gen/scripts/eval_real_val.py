#!/usr/bin/env python3
"""Box evaluation on val_real_26_midseason (real RealSense/RM images, information only for v4).

Copied from armor-synthetic-v8/eval_real_val.py; letterboxes to the model's own
input shape (square or rectangular). Dependencies come from ARMOR_EVAL_DEPS.
"""
import argparse
import ctypes
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Robot decoder (yolo26.dylib), onnx_armor_inference.py and eval_bench.py,
# copied from /tmp/yolo26-demo.GElmug and armor-synthetic-v4.
DEMO = Path(os.environ.get('ARMOR_EVAL_DEPS', '/Users/blaise/ros2_ws/scratch/armor-gen/eval-deps'))
sys.path.insert(0, str(DEMO))
import eval_bench
from onnx_armor_inference import decode_output

NAMES = ['blue_1', 'blue_2', 'blue_3', 'blue_sentry', 'red_1', 'red_2', 'red_3', 'red_sentry']

HALF_W = 0.135 / 2.0
HALF_H = 0.055 / 2.0
OBJ_PTS = np.array([
    [-HALF_W, -HALF_H, 0.0],
    [ HALF_W, -HALF_H, 0.0],
    [ HALF_W,  HALF_H, 0.0],
    [-HALF_W,  HALF_H, 0.0],
], dtype=np.float64)
K_DEFAULT = np.array([
    [615.0,   0.0, 320.0],
    [  0.0, 615.0, 240.0],
    [  0.0,   0.0,   1.0],
], dtype=np.float64)


def read_yolo_boxes(lp: Path, w: int, h: int) -> tuple[np.ndarray, list[int]]:
    boxes, cids = [], []
    if not lp.exists():
        return np.zeros((0, 4), dtype=float), cids
    for line in lp.read_text().splitlines():
        if not line.strip():
            continue
        cid, cx, cy, bw, bh = map(float, line.split()[:5])
        boxes.append([
            max(0.0, (cx - bw / 2) * w),
            max(0.0, (cy - bh / 2) * h),
            min(float(w), (cx + bw / 2) * w),
            min(float(h), (cy + bh / 2) * h),
        ])
        cids.append(int(cid))
    return np.asarray(boxes, dtype=float).reshape(-1, 4), cids


def letterbox_hw(image: np.ndarray, in_h: int, in_w: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(in_w / width, in_h / height)
    w, h = int(width * scale), int(height * scale)
    resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    padded = np.zeros((in_h, in_w, 3), dtype=np.uint8)
    x, y = (in_w - w) // 2, (in_h - h) // 2
    padded[y:y + h, x:x + w] = resized
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--list', type=Path, default=Path('/Users/blaise/ros2_ws/scratch/armor-jobs/val_real_26_midseason.txt'))
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--save-fps', type=Path, default=None)
    a = p.parse_args()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get('ORT_INTRA_OP_THREADS', '4'))
    avail_p = ort.get_available_providers()
    providers = [p for p in ('CoreMLExecutionProvider', 'CPUExecutionProvider') if p in avail_p] or ['CPUExecutionProvider']
    sess = ort.InferenceSession(str(a.model), opts, providers=providers)
    dec = ctypes.CDLL(str(DEMO / 'yolo26.dylib'))
    _, _, in_h, in_w = sess.get_inputs()[0].shape

    imgs = [Path(l.strip()) for l in a.list.read_text().splitlines() if l.strip()]
    tot_labels = matched = unmatched_fp = 0
    cls_matched = cls_total = 0
    iou_sum = 0.0
    kpt_gate_pass = ippe_gate_pass = 0
    reproj_errs = []
    off_imgs = off_fp_imgs = off_fp_boxes = 0
    miss_reasons = Counter()
    flagged_fps = []

    for ip in imgs:
        bgr = cv2.imread(str(ip))
        h, w = bgr.shape[:2]
        truths, gt_cids = read_yolo_boxes(ip.parent.parent / 'labels' / f'{ip.stem}.txt', w, h)
        scale = min(in_w / w, in_h / h)
        pad = np.array([(in_w - int(w * scale)) // 2, (in_h - int(h * scale)) // 2])
        inp = letterbox_hw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), in_h, in_w)
        (out,) = sess.run(['output0'], {'images': inp})
        rows = decode_output(dec, out, a.conf)

        if len(truths) == 0:
            off_imgs += 1
            if len(rows):
                off_fp_imgs += 1
                off_fp_boxes += len(rows)

        tot_labels += len(truths)
        cls_total += len(truths)
        avail = np.ones(len(truths), dtype=bool)
        pred_boxes = []
        img_fps = []
        img_matched = []
        for r in sorted(rows, key=lambda x: x[4], reverse=True):
            c, ex = r[:2], r[2:4]
            box = (np.array([*(c - ex / 2), *(c + ex / 2)]) - np.tile(pad, 2)) / scale
            box = np.clip(box, 0, np.tile([w, h], 2))
            pred_boxes.append(box)
            ovs = eval_bench.ious(box, truths) if len(truths) else np.zeros((0,), dtype=float)
            is_fp = True
            if len(ovs):
                ovs[~avail] = -1
                best = int(np.argmax(ovs))
                if ovs[best] >= 0.5:
                    matched += 1
                    iou_sum += float(ovs[best])
                    avail[best] = False
                    is_fp = False
                    if int(r[5]) == gt_cids[best]:
                        cls_matched += 1
                    kpts_raw = r[6:18].reshape(4, 3)
                    kpts_xy = (kpts_raw[:, :2] - pad) / scale
                    kpt_ok = bool(np.all(kpts_raw[:, 2] >= 0.5))
                    if kpt_ok:
                        kpt_gate_pass += 1
                    ok_pnp, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                        OBJ_PTS, kpts_xy.astype(np.float64), K_DEFAULT, None, flags=cv2.SOLVEPNP_IPPE
                    )
                    if ok_pnp and rvecs:
                        proj, _ = cv2.projectPoints(OBJ_PTS, rvecs[0], tvecs[0], K_DEFAULT, None)
                        r_err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - kpts_xy, axis=1)))
                        reproj_errs.append(r_err)
                        if kpt_ok and r_err <= 3.0:
                            ippe_gate_pass += 1
                    if a.save_fps is not None:
                        cid = int(r[5])
                        img_matched.append({
                            'cls_id': cid,
                            'cls_name': NAMES[cid],
                            'conf': round(float(r[4]), 4),
                            'iou': round(float(ovs[best]), 2),
                            'xyxy': [round(float(x), 1) for x in box],
                        })
                else:
                    unmatched_fp += 1
            else:
                unmatched_fp += 1
            if is_fp and a.save_fps is not None:
                cid = int(r[5])
                img_fps.append({
                    'cls_id': cid,
                    'cls_name': NAMES[cid],
                    'conf': round(float(r[4]), 4),
                    'xyxy': [round(float(x), 1) for x in box],
                })
        if img_fps and a.save_fps is not None:
            flagged_fps.append({
                'val_image': str(ip),
                'stem': ip.stem,
                'n_gt': len(truths),
                'max_fp_conf': max(x['conf'] for x in img_fps),
                'fps': img_fps,
                'matched_preds': img_matched,
                'gt_boxes': [[round(float(x), 1) for x in b] for b in truths],
                'gt_cids': gt_cids,
            })

        if len(truths):
            p_arr = np.asarray(pred_boxes).reshape(-1, 4)
            for idx, miss in enumerate(avail):
                if not miss:
                    continue
                if not len(p_arr):
                    miss_reasons['no_pred'] += 1
                elif np.max(eval_bench.ious(truths[idx], p_arr)) > 0:
                    miss_reasons['low_iou'] += 1
                else:
                    miss_reasons['zero_overlap'] += 1

    preds = matched + unmatched_fp
    box_rec = matched / tot_labels if tot_labels else 0.0
    box_prec = matched / preds if preds else 0.0
    cls_acc = cls_matched / matched if matched else 0.0
    mean_iou = iou_sum / matched if matched else 0.0
    # Box+cls loss proxy on real_test (lower is better; real_test has no pose keypoints)
    real_loss = (
        (1.0 - box_rec) * 1.5
        + (unmatched_fp / max(1, tot_labels)) * 1.0
        + (matched * (1.0 - mean_iou) / max(1, tot_labels))
        + (matched * (1.0 - cls_acc) / max(1, tot_labels))
    )
    res = {
        'model': str(a.model),
        'conf': a.conf,
        'input_hw': [in_h, in_w],
        'images': len(imgs),
        'labels': tot_labels,
        'matched': matched,
        'unmatched_fp': unmatched_fp,
        'box_recall': box_rec,
        'box_precision': box_prec,
        'cls_acc_on_matched': cls_acc,
        'cls_recall': cls_matched / cls_total if cls_total else 0.0,
        'real_loss': round(real_loss, 4),
        'off_empty_imgs': off_imgs,
        'off_fp_imgs': off_fp_imgs,
        'off_fp_boxes': off_fp_boxes,
        'kpt_conf_ge_0_5_rate': round(kpt_gate_pass / max(1, matched), 4),
        'ippe_pass_rate_kpt05_reproj3px': round(ippe_gate_pass / max(1, matched), 4),
        'reproj_err_px_median': round(float(np.median(reproj_errs)), 3) if reproj_errs else None,
        'miss_reasons': dict(miss_reasons),
    }
    if a.out:
        a.out.write_text(json.dumps(res, indent=2) + '\n')
    if a.save_fps:
        a.save_fps.parent.mkdir(parents=True, exist_ok=True)
        flagged_fps.sort(key=lambda x: x['max_fp_conf'], reverse=True)
        fp_rep = {
            'model': str(a.model),
            'conf': a.conf,
            'total_images': len(imgs),
            'flagged_images': len(flagged_fps),
            'total_fp_boxes': sum(len(x['fps']) for x in flagged_fps),
            'empty_gt_flagged_images': sum(1 for x in flagged_fps if x['n_gt'] == 0),
            'items': flagged_fps,
        }
        tmp_fps = a.save_fps.with_suffix('.json.tmp')
        tmp_fps.write_text(json.dumps(fp_rep, indent=2) + '\n')
        tmp_fps.replace(a.save_fps)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
