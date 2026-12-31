#!/usr/bin/env python3
"""Rank candidate ONNX models on one or more labelled test sets with the armor v5 rule.

Each set is scored and ranked on its own. A model's operating point is its highest --conf with
precision >= 0.976 and recall >= 0.909. It is rejected without one, with more than 1% cross-colour
matches, or with a mean keypoint error above 4 px. Passing models rank by
J = recall - 3 * (1 - precision), then lower keypoint error, then fewer 3/not-3 mix-ups.
Models at 2 to 4 px miss the target and rank below all passing ones. Low far recall is only flagged.
Matching is that of eval_gate.py: class-agnostic, IoU >= 0.5, most confident first. Pixels are at 960x540.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from eval_gate import infer, iou, read_labels

MIN_PRECISION, MIN_RECALL, MIN_FAR_RECALL = 0.976, 0.909, 0.85
MAX_CROSS, MAX_KPT, REJECT_KPT = 0.01, 2.0, 4.0
FAR_PX = 15.0
THREE = 2  # class % 4 of the 3s; class // 4 is the colour


def panel_width(k):
    """Mean length of the keypoint rectangle's top (TL-TR) and bottom (BR-BL) edges."""
    return float(np.linalg.norm(k[0, :2] - k[1, :2]) + np.linalg.norm(k[3, :2] - k[2, :2])) / 2


def image_list(path: Path):
    """Images of a list file, or of a folder holding images/ and labels/."""
    if path.is_dir():
        return sorted((path / 'images').glob('*.jpg'))
    return [Path(x) for x in path.read_text().split()]


def detect(model, images, min_conf, threads):
    """(widths of all labelled panels, predictions as (conf, None or match))."""
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    sess = ort.InferenceSession(model, opt, providers=['CPUExecutionProvider'])
    _, _, in_h, in_w = sess.get_inputs()[0].shape
    if list(sess.get_outputs()[0].shape) != [1, 300, 18]:
        raise ValueError(f'{model}: output is {sess.get_outputs()[0].shape}, not [1, 300, 18]; use export_onnx.py')
    widths, preds = [], []
    for ip in images:
        bgr = cv2.imread(str(ip))
        h, w = bgr.shape[:2]
        scale = 960 / w
        boxes, cids, kpts = read_labels(ip.parent.parent / 'labels' / f'{ip.stem}.txt', w, h)
        wide = [panel_width(k) * scale for k in kpts]
        widths += wide
        free = np.ones(len(boxes), bool)
        for r in infer(sess, bgr, in_h, in_w):
            if r[4] < min_conf:
                break
            ov = np.where(free, iou(r[:4], boxes), -1.0) if len(boxes) else np.array([-1.0])
            k = int(np.argmax(ov))
            if ov[k] < 0.5:
                preds.append((float(r[4]), None))
                continue
            free[k] = False
            vis = kpts[k][:, 2] > 0
            err = np.linalg.norm(r[6:18].reshape(4, 3)[vis, :2] - kpts[k][vis, :2], axis=1) * scale
            preds.append((float(r[4]), dict(true=cids[k], pred=int(r[5]), width=wide[k], err=err.tolist())))
    return widths, preds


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
        rows = {m: [metrics(*found[s, m], c) for c in sorted(a.conf)] for m in models}
        chosen = {m: choose(r) for m, r in rows.items()}
        report[s] = dict(source=sets[s], images=len(images[s]), rows=rows, chosen=chosen, ranking=ranking(chosen))
        text.append(table(s, rows, chosen))
    Path(f'{a.out}.json').write_text(json.dumps(dict(models=models, sets=report), indent=1) + '\n')
    Path(f'{a.out}.md').write_text('\n'.join(text))
    print('\n'.join(text))


if __name__ == '__main__':
    main()
