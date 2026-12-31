#!/usr/bin/env python3
"""Rank candidate ONNX models on one or more labelled test sets with the armor v5 rule.

Each set is scored and ranked on its own. A model's operating point is its highest --conf with
precision >= 0.976 and recall >= 0.909. It is rejected without one, with more than 1% cross-colour
matches, or with a mean keypoint error above 4 px. Passing models rank by
J = recall - 3 * (1 - precision), then lower keypoint error, then fewer 3/not-3 mix-ups.
Models at 2 to 4 px miss the target and rank below all passing ones. Low far recall is only flagged.
Lit panels too hidden to label, listed in truth/ or ignore/, count neither as missed nor as false detections.
Matching is that of eval_gate.py: class-agnostic, IoU >= 0.5, most confident first. Pixels are at 960x540.
The official score takes the model's output as is. A second score first drops the less confident box of any
two with IoU >= 0.6, whatever their classes, and counts the panels this loses.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from eval_gate import infer, iou, left_out, on_left_out, read_labels

MIN_PRECISION, MIN_RECALL, MIN_FAR_RECALL = 0.976, 0.909, 0.85
MAX_CROSS, MAX_KPT, REJECT_KPT = 0.01, 2.0, 4.0
FAR_PX = 15.0
DUPLICATE_IOU = 0.6
THREE = 2  # class % 4 of the 3s; class // 4 is the colour


def panel_width(k):
    """Mean length of the keypoint rectangle's top (TL-TR) and bottom (BR-BL) edges."""
    return float(np.linalg.norm(k[0, :2] - k[1, :2]) + np.linalg.norm(k[3, :2] - k[2, :2])) / 2


def image_list(path: Path):
    """Images of a list file, or of a folder holding images/ and labels/."""
    if path.is_dir():
        return sorted((path / 'images').glob('*.jpg'))
    return [Path(x) for x in path.read_text().split()]


def dedupe(r, thr=DUPLICATE_IOU):
    """Keep a box only if its IoU with every more confident box already kept is below thr. Same rule as train/val_report.py."""
    r, keep = r[np.argsort(-r[:, 4], kind='stable')], []
    for j in range(len(r)):
        if not keep or iou(r[j, :4], r[keep, :4]).max() < thr:
            keep.append(j)
    return r[keep]


def label_overlap(images):
    """(highest IoU between two labelled panels of one image, that image, pairs the duplicate rule could merge)."""
    top, where, risky = 0.0, None, 0
    for ip in images:
        h, w = cv2.imread(str(ip)).shape[:2]
        boxes = read_labels(ip.parent.parent / 'labels' / f'{ip.stem}.txt', w, h)[0]
        for i in range(1, len(boxes)):
            ov = iou(boxes[i], boxes[:i])
            risky += int((ov >= DUPLICATE_IOU).sum())
            if ov.max() > top:
                top, where = float(ov.max()), str(ip)
    return top, where, risky


def match(rows, boxes, cids, kpts, wide, scale, first, ignore=()):
    """Predictions of one image as (conf, None or match), most confident first; `first` numbers its first label."""
    out, free = [], np.ones(len(boxes), bool)
    for r in rows:
        ov = np.where(free, iou(r[:4], boxes), -1.0) if len(boxes) else np.array([-1.0])
        k = int(np.argmax(ov))
        if ov[k] < 0.5:
            if not on_left_out(r[:4], ignore):
                out.append((float(r[4]), None))
            continue
        free[k] = False
        vis = kpts[k][:, 2] > 0
        err = np.linalg.norm(r[6:18].reshape(4, 3)[vis, :2] - kpts[k][vis, :2], axis=1) * scale
        out.append((float(r[4]), dict(label=first + k, true=cids[k], pred=int(r[5]), width=wide[k], err=err.tolist())))
    return out


def detect(model, images, min_conf, threads):
    """(widths of all labelled panels, predictions as is, predictions with duplicates removed)."""
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    sess = ort.InferenceSession(model, opt, providers=['CPUExecutionProvider'])
    _, _, in_h, in_w = sess.get_inputs()[0].shape
    if list(sess.get_outputs()[0].shape) != [1, 300, 18]:
        raise ValueError(f'{model}: output is {sess.get_outputs()[0].shape}, not [1, 300, 18]; use export_onnx.py')
    widths, preds, unique = [], [], []
    for ip in images:
        bgr = cv2.imread(str(ip))
        h, w = bgr.shape[:2]
        scale = 960 / w
        boxes, cids, kpts = read_labels(ip.parent.parent / 'labels' / f'{ip.stem}.txt', w, h)
        wide = [panel_width(k) * scale for k in kpts]
        rows = np.array([r for r in infer(sess, bgr, in_h, in_w) if r[4] >= min_conf]).reshape(-1, 18)
        ignore = left_out(ip)
        preds += match(rows, boxes, cids, kpts, wide, scale, len(widths), ignore)
        unique += match(dedupe(rows), boxes, cids, kpts, wide, scale, len(widths), ignore)
        widths += wide
    return widths, preds, unique


def lost(preds, unique, conf):
    """Panels found as is at conf but no longer found once duplicates are removed."""
    a, b = ({m['label'] for c, m in v if m and c >= conf} for v in (preds, unique))
    return len(a - b)


def metrics(widths, preds, conf):
    kept = [m for c, m in preds if c >= conf]
    hit = [m for m in kept if m]
    n = max(1, len(hit))
    err = [e for m in hit for e in m['err']]
    far = sum(x < FAR_PX for x in widths)
    same = [m for m in hit if m['true'] // 4 == m['pred'] // 4]
    precision, recall = len(hit) / max(1, len(kept)), len(hit) / max(1, len(widths))
    return dict(
        conf=conf, panels=len(widths), predictions=len(kept), matched=len(hit), recall=recall, precision=precision,
        far_panels=far, far_recall=sum(m['width'] < FAR_PX for m in hit) / far if far else None,
        cross_colour=(len(hit) - len(same)) / n, cross_colour_count=len(hit) - len(same),
        kpt_mean=float(np.mean(err)) if err else None, kpt_p95=float(np.percentile(err, 95)) if err else None,
        class_acc=sum(m['true'] == m['pred'] for m in hit) / n,
        three_mixups=sum((m['true'] % 4 == THREE) != (m['pred'] % 4 == THREE) for m in same),
        three_as_other=sum(m['true'] % 4 == THREE != m['pred'] % 4 for m in same),
        other_as_three=sum(m['pred'] % 4 == THREE != m['true'] % 4 for m in same),
        j=recall - 3 * (1 - precision))


def choose(rows):
    """Operating point, verdict and reasons for one model on one set."""
    ok = [r for r in rows if r['precision'] >= MIN_PRECISION and r['recall'] >= MIN_RECALL]
    if not ok:
        return dict(conf=None, verdict='reject', reasons=['no threshold passes precision and recall'])
    r = max(ok, key=lambda r: r['conf'])
    reject, note = [], []
    if r['cross_colour'] > MAX_CROSS:
        reject.append(f"cross-colour {r['cross_colour']:.1%} > {MAX_CROSS:.0%}")
    if r['kpt_mean'] > REJECT_KPT:
        reject.append(f"mean keypoint error {r['kpt_mean']:.2f} px > {REJECT_KPT} px")
    elif r['kpt_mean'] > MAX_KPT:
        note.append(f"mean keypoint error {r['kpt_mean']:.2f} px > {MAX_KPT} px")
    verdict = 'reject' if reject else 'below target' if note else 'pass'
    if r['far_recall'] is not None and r['far_recall'] < MIN_FAR_RECALL:
        note.append(f"far recall {r['far_recall']:.3f} < {MIN_FAR_RECALL} (not a reason to reject)")
    return dict(r, verdict=verdict, reasons=reject + note)


def ranking(chosen):
    """Names of the models that were not rejected, best first."""
    left = [(c['verdict'] != 'pass', -c['j'], c['kpt_mean'], c['three_mixups'], n) for n, c in chosen.items() if c['verdict'] != 'reject']
    return [x[-1] for x in sorted(left)]


def table(name, rows, chosen):
    f = lambda v, s: '-' if v is None else format(v, s)
    out = [f'### {name}', '', '| Model | Conf | Recall | Far recall | Precision | Cross-colour | Kpt mean px | Kpt p95 px | Class acc | 3 as other / other as 3 | J |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for m, rs in rows.items():
        for r in rs:
            pick = ' (chosen)' if r['conf'] == chosen[m]['conf'] else ''
            out.append(f"| {m} | {r['conf']:.2f}{pick} | {r['recall']:.3f} | {f(r['far_recall'], '.3f')} | {r['precision']:.3f} | "
                       f"{r['cross_colour']:.2%} ({r['cross_colour_count']}) | {f(r['kpt_mean'], '.2f')} | {f(r['kpt_p95'], '.2f')} | "
                       f"{r['class_acc']:.3f} | {r['three_as_other']} / {r['other_as_three']} | {r['j']:.3f} |")
    first = next(iter(rows.values()))[0]
    out += ['', f"{first['panels']} labelled panels, {first['far_panels']} of them far (under {FAR_PX:.0f} px wide).", '']
    order = ranking(chosen)
    out += [f'{i}. {m}: {chosen[m]["verdict"]}, conf {chosen[m]["conf"]:.2f}, J {chosen[m]["j"]:.3f}'
            + ''.join(f'; {x}' for x in chosen[m]['reasons']) for i, m in enumerate(order, 1)]
    out += [f'- {m}: rejected; ' + '; '.join(c['reasons']) for m, c in chosen.items() if m not in order]
    if not any(c['verdict'] == 'pass' for c in chosen.values()):
        out.append('- **No model meets every minimum.**')
    return '\n'.join(out) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', nargs='+', required=True, metavar='NAME=ONNX')
    p.add_argument('--set', nargs='+', required=True, metavar='NAME=PATH', help='list file, or folder with images/ and labels/')
    p.add_argument('--conf', type=float, nargs='+', default=[0.25, 0.35, 0.45, 0.55])
    p.add_argument('--jobs', type=int, default=2, help='models scored at once')
    p.add_argument('--threads', type=int, default=4, help='CPU threads per model')
    p.add_argument('--out', type=Path, required=True, help='writes <out>.json and <out>.md')
    a = p.parse_args()
    models, sets = (dict(x.split('=', 1) for x in v) for v in (a.model, a.set))
    images = {s: image_list(Path(q)) for s, q in sets.items()}
    for s, v in images.items():
        if not v:
            raise SystemExit(f'{s}: no images')
    with ProcessPoolExecutor(a.jobs) as ex:
        jobs = {(s, m): ex.submit(detect, q, images[s], min(a.conf), a.threads) for s in sets for m, q in models.items()}
        found = {k: j.result() for k, j in jobs.items()}
    report, text = {}, []
    for s in sets:
        report[s] = dict(source=sets[s], images=len(images[s]))
        for key, title, n in (('as_is', s, 1), ('duplicates_removed', f'{s}, duplicates removed (not the official score)', 2)):
            rows = {m: [metrics(found[s, m][0], found[s, m][n], c) for c in sorted(a.conf)] for m in models}
            chosen = {m: choose(r) for m, r in rows.items()}
            report[s][key] = dict(rows=rows, chosen=chosen, ranking=ranking(chosen))
            text.append(table(title, rows, chosen))
        top, where, risky = label_overlap(images[s])
        gone = {m: {c: lost(*found[s, m][1:], c) for c in sorted(a.conf)} for m in models}
        report[s]['duplicate_rule'] = dict(max_label_iou=top, image=where, label_pairs_at_or_above=risky, panels_lost=gone)
        text.append(f'Duplicate rule on {s}: highest IoU between two labelled panels {top:.2f}, {risky} pairs at {DUPLICATE_IOU} or more. Panels lost: '
                    + '; '.join(f'{m} ' + ', '.join(f'{n} at {c:.2f}' for c, n in v.items()) for m, v in gone.items()) + '.\n')
    Path(f'{a.out}.json').write_text(json.dumps(dict(models=models, sets=report), indent=1) + '\n')
    Path(f'{a.out}.md').write_text('\n'.join(text))
    print('\n'.join(text))


if __name__ == '__main__':
    main()
