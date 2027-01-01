#!/usr/bin/env python3
"""Score models that read old and LED panels: recall, precision and class accuracy with duplicates removed.

  score_v6.py detect MODEL.onnx OUT.npz LIST.txt          cache every detection with confidence >= 0.05
  score_v6.py set DET.npz SET [--part dev] [--iou 0.3]    one set, with distance and width tables
  score_v6.py compare BASE.npz OTHER.npz ... --old SET ... --led SET ... --real SET
  score_v6.py accept LIMITS.json SETS DETECTIONS MODEL    every target as pass or fail

A SET folder has images/ and labels/, and for renders truth/. Two boxes of one image with IoU over 0.6 count as one
detection: the more confident. Detections are matched most confident first, each label once, whatever the class.
Unmatched ones on left-out panels (see eval_gate.left_out) count neither way.

A folder of real photos may add three files, kept outside this repository:
  split.json    image name -> part, such as dev or final
  groups.json   image name -> [clip number, ...]; photos of one clip are resampled together
  sorted.json   false detections sorted by eye: [image name, box, kind]
"""
import argparse
import collections
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_gate import infer, iou, left_out, on_left_out, read_labels  # noqa: E402

SAME_PANEL_IOU = 0.6
ROBOTS = 8  # classes from here on are a base or an outpost
METRES = ((0, 3), (3, 5), (5, 8), (8, 1e9))
WIDTHS = ((0, 12), (12, 16), (16, 1e9))  # label box, pixels of the original image
# Kinds of false detection on real photos that the second and third precision leave out.
REAL_PANELS = ('lettered tile', 'unlabelled panel')
NOT_ON_FIELD = REAL_PANELS + ('broadcast overlay', 'base armour')
COUNTS = ('labels', 'found', 'right', 'false', 'structure', 'false_2', 'false_3', 'mixed', *(f'{k}_{lo}' for lo, _ in WIDTHS for k in ('found', 'right')))


def dedupe(rows, limit=SAME_PANEL_IOU):
    """Most confident first; drop a box that overlaps a kept one by more than the limit."""
    kept = []
    for r in rows[np.argsort(-rows[:, 4])]:
        if not kept or iou(r[:4], np.array(kept)[:, :4]).max() <= limit:
            kept.append(r)
    return np.array(kept).reshape(-1, rows.shape[1])


def is_red(c):
    """Ids: four blue robots, four red, then blue base and outpost, red base and outpost."""
    return int(c) // 4 == 1 if c < ROBOTS else int(c) >= ROBOTS + 2


def match(rows, boxes, ignore, conf, min_iou):
    """(label index, or None for a false detection; row) for each counted detection, duplicates removed."""
    rows, free, out = dedupe(rows[rows[:, 4] >= conf]), np.ones(len(boxes), bool), []
    for r in rows:
        k = None
        if len(boxes):
            overlap = iou(r[:4], boxes)
            overlap[~free] = -1
            k = int(overlap.argmax()) if overlap.max() >= min_iou else None
        if k is not None:
            free[k] = False
        elif on_left_out(r[:4], ignore):
            continue
        out.append((k, r))
    return out


def count(matches, boxes, classes, kinds=()):
    """COUNTS of one image. kinds: (box, kind) of false detections sorted by eye."""
    n = dict.fromkeys(COUNTS, 0)
    n['labels'] = len(boxes)
    for k, r in matches:
        if k is None and int(r[5]) >= ROBOTS:
            n['structure'] += 1  # read as a base or outpost: no robot, so no false number
            continue
        if k is None:
            kind = next((name for box, name in kinds if iou(r[:4], np.asarray(box, float)[None])[0] > 0.3), '')
            n['false'] += 1
            n['false_2'] += kind not in REAL_PANELS
            n['false_3'] += kind not in NOT_ON_FIELD
            continue
        right, width = int(r[5]) == classes[k], boxes[k][2] - boxes[k][0]
        lo = next(lo for lo, hi in WIDTHS if lo <= width < hi)
        n['found'] += 1
        n['right'] += right
        n['mixed'] += is_red(r[5]) != is_red(classes[k])
        n[f'found_{lo}'] += 1
        n[f'right_{lo}'] += right
    return np.array([n[k] for k in COUNTS], float)


def metrics(n):
    """Shares from COUNTS in the last axis."""
    at = {k: n[..., i] for i, k in enumerate(COUNTS)}

    def share(a, b):
        return a / np.maximum(1, b)
    return dict(recall=share(at['found'], at['labels']), precision=share(at['found'], at['found'] + at['false']),
                klass=share(at['right'], at['found']), read=share(at['right'], at['labels']),
                class_16=share(at['right_16'], at['found_16']), class_12_16=share(at['right_12'], at['found_12']),
                class_0_12=share(at['right_0'], at['found_0']),
                precision_2=share(at['found'], at['found'] + at['false_2']), precision_3=share(at['found'], at['found'] + at['false_3']))


def load(path):
    """Cached detections: image path -> rows."""
    d = np.load(path)
    rows, ends = d['rows'], np.cumsum(d['n'])  # each d['rows'] would unpack the file again
    return {str(f): rows[e - n:e] for f, n, e in zip(d['files'], d['n'], ends)}


def set_file(folder, name):
    return json.loads((folder / name).read_text()) if (folder / name).is_file() else None


def find_rows(det, folder):
    """Detections of one set by image name. Files were cached under any root, or by name alone."""
    tail = (folder.resolve().name, 'images')
    out = {Path(f).name: r for f, r in det.items() if Path(f).parts[-3:-1] == tail}
    return out or {f: r for f, r in det.items() if '/' not in f}


class Image:
    """Labels and left-out panels of one image."""

    def __init__(self, folder, name):
        path = folder / 'images' / name
        h, w = cv2.imread(str(path)).shape[:2]
        self.boxes, self.classes, self.corners = read_labels(folder / 'labels' / f'{path.stem}.txt', w, h)
        self.ignore = left_out(path)
        truth = folder / 'truth' / f'{path.stem}.json'
        self.metres = [float(np.linalg.norm(q['position'])) for q in json.loads(truth.read_text())['panels']] if truth.is_file() else None
        assert self.metres is None or len(self.metres) == len(self.boxes), path


def detect(model, out, listing, jobs):
    files = [line.strip() for line in open(listing) if line.strip()]
    with Pool(jobs, _open, (model,)) as p:
        rows = p.map(_detect, files, chunksize=8)
    np.savez_compressed(out, files=np.array(files), n=np.array([len(r) for r in rows]), rows=np.concatenate(rows))
    print(len(files), 'images,', sum(map(len, rows)), 'detections')


def _open(model):
    global _session
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 2
    _session = ort.InferenceSession(model, o, providers=['CPUExecutionProvider'])
    cv2.setNumThreads(1)


def _detect(f):
    _, _, h, w = _session.get_inputs()[0].shape
    rows = infer(_session, cv2.imread(f), h, w)
    return rows[rows[:, 4] >= 0.05]


def score_set(det, folder, conf, min_iou, part=None):
    """Scores of one set at one confidence; det as from load()."""
    rows, split = find_rows(det, folder), set_file(folder, 'split.json')
    if part:
        names = [f for f, p in split.items() if p == part]
    else:
        names = sorted(p.name for p in (folder / 'images').iterdir())
    assert names and not set(names) - set(rows), f'{folder.name}: no detections cached for {len(set(names) - set(rows))} of {len(names)} images'
    kinds = collections.defaultdict(list)
    for f, box, kind in set_file(folder, 'sorted.json') or ():
        kinds[f].append((box, kind))
    total, far, errors = np.zeros(len(COUNTS)), np.zeros((len(METRES), 3)), []
    for f in names:
        im = Image(folder, f)
        m = match(rows[f], im.boxes, im.ignore, conf, min_iou)
        total += count(m, im.boxes, im.classes, kinds[f])
        band = [next(i for i, (lo, hi) in enumerate(METRES) if lo <= d < hi) for d in im.metres or ()]
        for b in band:
            far[b, 0] += 1
        for k, r in m:
            if k is None:
                continue
            if band:
                far[band[k], 1:] += 1, int(r[5]) == im.classes[k]
            if (im.corners[k][:, 2] > 0).all():
                errors += np.linalg.norm(r[6:18].reshape(4, 3)[:, :2] - im.corners[k][:, :2], axis=1).tolist()
    out = {k: float(v) for k, v in metrics(total).items()}
    out.update({k: int(v) for k, v in zip(COUNTS, total) if k in ('labels', 'found', 'false', 'structure', 'false_2', 'false_3', 'mixed')}, images=len(names))
    out['by_metres'] = [dict(metres=m, labels=int(n), recall=f / max(1, n), klass=c / max(1, f)) for m, (n, f, c) in zip(METRES, far)]
    out['corner_px'] = [float(np.percentile(errors, q)) for q in (50, 90)] if errors else None
    return out


def print_set(name, conf, s):
    print(f"{name} conf {conf}: recall {s['recall']:.4f} precision {s['precision']:.4f} class {s['klass']:.4f} | {s['labels']} labels, "
          f"{s['false']} false, {s['mixed']} red/blue mix-ups, {s['images']} images")
    if s['structure']:
        print(f"  {s['structure']} more unmatched boxes read as a base or outpost")
    print(f"  class by width: under 12 px {s['class_0_12']:.3f}, 12 to 16 {s['class_12_16']:.3f}, 16 and over {s['class_16']:.3f}")
    if any(b['labels'] for b in s['by_metres']):
        print('  recall/class by distance: ' + ', '.join(f"{b['metres'][0]}{'-%d' % b['metres'][1] if b['metres'][1] < 1e9 else '+'} m {b['recall']:.3f}/{b['klass']:.3f}" for b in s['by_metres']))
    if s['corner_px']:
        print('  corner error px: median {:.2f}, 90% {:.2f}'.format(*s['corner_px']))
    if s['false_2'] != s['false']:
        print(f"  precision without lettered tiles and unlabelled panels {s['precision_2']:.4f}, also without graphics and base armour {s['precision_3']:.4f}")


def _compare_one(job):
    folder, name, rows, confs, min_iou, kinds = job
    im = Image(folder, name)
    return np.array([[count(match(r, im.boxes, im.ignore, c, min_iou), im.boxes, im.classes, kinds) for c in confs] for r in rows])


def scene_counts(paths, sets, confs, kind):
    """(scenes, models, confidences, COUNTS): four renders share a scene, photos of one clip count as one."""
    det, jobs, scenes = [load(p) for p in paths], [], []
    for folder in sets:
        rows = [find_rows(d, folder) for d in det]
        groups, kinds = set_file(folder, 'groups.json') or {}, collections.defaultdict(list)
        for f, box, name in set_file(folder, 'sorted.json') or ():
            kinds[f].append((box, name))
        for f in rows[0]:
            jobs.append((folder, f, [r[f] for r in rows], confs, 0.3 if kind == 'real' else 0.5, kinds[f]))
            scenes.append((folder.name, groups[f][0] if f in groups else f if kind == 'real' else int(Path(f).stem) // 4))
    with Pool(min(8, os.cpu_count())) as p:
        per_image = p.map(_compare_one, jobs, chunksize=32)
    total = collections.defaultdict(float)
    for s, n in zip(scenes, per_image):
        total[s] = total[s] + n
    return np.stack(list(total.values()))


def compare(paths, groups, confs=(0.25, 0.35), draws=1000):
    """Each model against the first, with the 95% range of the difference over resampled scenes."""
    rng = np.random.default_rng(0)
    for kind, sets in groups:
        if not sets:
            continue
        n = scene_counts(paths, sets, confs, kind)
        weight = rng.multinomial(len(n), np.ones(len(n)) / len(n), draws)
        print(f'== {kind}: {len(n)} scenes, {int(n[:, 0, 0, 0].sum())} panels')
        for c, conf in enumerate(confs):
            at, spread = metrics(n.sum(0)[:, c]), metrics(np.einsum('ds,smk->dmk', weight, n[:, :, c]))
            keys = [k for k in at if kind == 'real' or k not in ('precision_2', 'precision_3')]
            for i, p in enumerate(paths):
                print(f'{Path(p).stem:12s} conf {conf} ' + ' '.join(f'{k} {at[k][i]:.3f}' for k in keys))
                if i:
                    print(' ' * 13 + 'difference ' + ' '.join(difference(k, at[k][i] - at[k][0], spread[k][:, i] - spread[k][:, 0]) for k in keys))


def difference(name, d, drawn):
    """In points; * marks a difference larger than its own range."""
    half = (np.percentile(drawn, 97.5) - np.percentile(drawn, 2.5)) / 2
    return f"{name} {100 * d:+.1f}±{100 * half:.1f}{'*' if abs(d) > half else ''}"


def equal_precision(paths, groups, draws=300):
    """Recall and class where each model's precision first reaches the first model's at 0.25 and 0.35."""
    confs, rng = tuple(np.round(np.arange(0.10, 0.62, 0.02), 2)), np.random.default_rng(0)
    for kind, sets in groups:
        if not sets:
            continue
        n = scene_counts(paths, sets, confs, kind)
        weight = np.vstack([np.ones(len(n)), rng.multinomial(len(n), np.ones(len(n)) / len(n), draws)])
        m = metrics(np.einsum('ds,smck->dmck', weight, n))
        precision, keys = m['precision_2' if kind == 'real' else 'precision'], ('recall', 'klass', 'read', 'class_16', 'class_12_16')
        print('==', kind)
        for conf in (0.25, 0.35):
            goal, base = precision[:, 0, int(np.argmin(abs(np.array(confs) - conf)))], None
            for i, p in enumerate(paths):
                reached = precision[:, i] >= goal[:, None] - 1e-9
                at = np.where(reached.any(1), reached.argmax(1), len(confs) - 1)
                v = {k: m[k][np.arange(len(at)), i, at] for k in keys}
                base = base or v
                print(f'{Path(p).stem:12s} precision {goal[0]:.3f} at conf {confs[at[0]]:.2f} ' + ' '.join(f'{k} {v[k][0]:.3f}' for k in keys)
                      + (' | ' + ' '.join(difference(k, v[k][0] - base[k][0], v[k][1:] - base[k][1:]) for k in keys) if i else ''))


def verdict(line, scores):
    """(passed, text) of one target; None if something it needs was not scored.

    scores: model -> set -> score_set() result. A line gives a set and a metric with `at_least`, or `of` another model
    with `within` (may be lower by that much) or `better: true`."""
    new = scores.get('new', {}).get(line['set'])
    other = scores.get(line['of'], {}).get(line['set']) if 'of' in line else {}
    name = f"{line['set']} {line['metric']}"
    if new is None or other is None:
        return None, f'{name}: not scored'
    value = new[line['metric']]
    if 'at_least' in line:
        return value >= line['at_least'], f"{name} {value:.4f}, needs {line['at_least']}"
    if 'at_most' in line:
        return value <= line['at_most'], f"{name} {value}, at most {line['at_most']}"
    theirs = other[line['metric']]
    if line.get('better'):
        return value > theirs, f"{name} {value:.4f}, must beat {line['of']} {theirs:.4f}"
    return value >= theirs - line['within'] - 1e-9, f"{name} {value:.4f}, {line['of']} {theirs:.4f} minus {line['within']}"


def accept(limits, sets, detections, model):
    """DETECTIONS holds <model>_<set>.npz for the new model and for the ones it is compared with."""
    want, scores = json.loads(limits.read_text()), collections.defaultdict(dict)
    others = {line['of'] for line in want['lines'] if 'of' in line}
    for name, s in want['sets'].items():
        for label, stem in [('new', model)] + [(o, o) for o in sorted(others)]:
            path = detections / f'{stem}_{name}.npz'
            if path.is_file():
                scores[label][name] = score_set(load(path), sets / s['folder'], want['confidence'], s.get('iou', 0.5), s.get('part'))
    results = [verdict(line, scores) for line in want['lines']]
    for passed, text in results:
        print({True: 'PASS', False: 'FAIL', None: 'OPEN'}[passed], text)
    return all(passed for passed, _ in results)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='do', required=True)
    q = sub.add_parser('detect')
    q.add_argument('model')
    q.add_argument('out')
    q.add_argument('list')
    q.add_argument('--jobs', type=int, default=4)
    q = sub.add_parser('set')
    q.add_argument('detections')
    q.add_argument('set', type=Path)
    q.add_argument('--conf', type=float, nargs='+', default=[0.25, 0.35])
    q.add_argument('--iou', type=float, default=0.5)
    q.add_argument('--part')
    q.add_argument('--json', type=Path)
    q.add_argument('--source', help='with --json: where the model is described')
    q.add_argument('--notes', help='with --json: model, input size, confidence')
    q = sub.add_parser('compare')
    q.add_argument('detections', nargs='+')
    for k in ('old', 'led', 'real'):
        q.add_argument(f'--{k}', type=Path, nargs='+', default=[])
    q.add_argument('--equal-precision', action='store_true', help="compare where each model reaches the first one's precision")
    q = sub.add_parser('accept')
    q.add_argument('limits', type=Path)
    q.add_argument('sets', type=Path)
    q.add_argument('detections', type=Path)
    q.add_argument('model')
    a = p.parse_args()
    if a.do == 'detect':
        detect(a.model, a.out, a.list, a.jobs)
    elif a.do == 'set':
        det, out = load(a.detections), {}
        for c in a.conf:
            out[c] = score_set(det, a.set, c, a.iou, a.part)
            print_set(a.set.name, c, out[c])
        if a.json:
            text = {k: getattr(a, k) for k in ('source', 'notes') if getattr(a, k)}
            a.json.write_text(json.dumps({**text, **out}, indent=1) + '\n')
    elif a.do == 'compare':
        (equal_precision if a.equal_precision else compare)(a.detections, [(k, getattr(a, k)) for k in ('old', 'led', 'real')])
    elif not accept(a.limits, a.sets, a.detections, a.model):
        sys.exit(1)


if __name__ == '__main__':
    main()
