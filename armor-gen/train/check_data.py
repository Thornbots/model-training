"""check_data.py DATA_YAML [WIDTH HEIGHT]: quick independent check of a published set, whose corners span WIDTH x HEIGHT m.
Reads only train and val images; test and gate by name."""
import collections, json, random, sys
from pathlib import Path
import cv2, numpy as np, yaml
from val_report import NAMES, load_truth, read_list
W, H = map(float, sys.argv[2:4]) if len(sys.argv) > 2 else (.10931, .08359)  # default: the LED face's own corners
y = yaml.safe_load(open(sys.argv[1])); root = Path(y.get('path', '.'))
P = {s: read_list(root / y[s]) for s in ('train', 'val', 'test') if y.get(s)}
for f in sorted(root.glob('*.txt')):
    if f.stem.split('-')[0] in ('val', 'test', 'gate'): P[f.stem] = read_list(f)
S = {s: {str(p.resolve()) for p in v} for s, v in P.items()}
shared = lambda X: [(a, b, len(X[a] & X[b])) for a in X for b in X if a < b and X[a] & X[b] and not (a == 'val' and b.startswith('val-') and S[b] <= S[a])]  # val may be the sum of its parts
bad = [f'{a}&{b} share {n}' for a, b, n in shared(S)]
bad += [f'{s} holds {len(x)} real, smoke or old-panel images' for s in S for x in [[p for p in S[s] if any(w in p.lower() for w in ('real', 'smoke', 'old-panels', 'speed'))]] if x]
scene = {s: {(p.parts[-4], p.parent.parent.name, int(p.stem) // 4) for p in v} for s, v in P.items() if all(p.stem.isdigit() for p in v)}
bad += [f'{a}&{b} share {n} scenes' for a, b, n in shared(scene)]
print({s: len(v) for s, v in P.items()}, 'duplicates', {s: len(v) - len(S[s]) for s, v in P.items()}, 'names', y['names'], 'overlap', bad or 'none')
def corners(s):
    """Corner order for every image, from the 3D truth: TL TR BR BL is clockwise seen from the front, long side first."""
    n = part = wind = sides = flip = other = 0
    for p in P[s]:
        t = json.loads((p.parent.parent / 'truth' / f'{p.stem}.json').read_text())
        f = p.parent.parent / 'labels' / f'{p.stem}.txt'
        k = np.array([l.split()[5:] for l in f.read_text().splitlines() if l.strip()], float).reshape(-1, 4, 3)
        part += int((k[..., 2] == 0).any(1).sum())
        k = k[(k[..., 2] > 0).all(1)][..., :2] * [t['width'], t['height']]  # corners off the image are stored as 0,0
        fl = t['width'] / (2 * np.tan(np.radians(t['hfov_degrees']) / 2))
        c3 = [np.array(q['keypoints_camera']) for q in t['panels']]
        uv = [c[:, :2] / c[:, 2:] * fl + [t['width'] / 2, t['height'] / 2] for c in c3 if (c[:, 2] > 0).all()]
        c3 = [c for c in c3 if (c[:, 2] > 0).all()]
        for q in k:
            n += 1
            a, b = q[1] - q[0], q[3] - q[0]
            wind += a[0] * b[1] - a[1] * b[0] <= 0
            flip += b[1] < 0
            e = [np.abs(u - q).max() for u in uv]
            if not e or min(e) > 3: other += 1; continue
            c = c3[int(np.argmin(e))]
            sides += not (abs(np.linalg.norm(c[1] - c[0]) - W) < .006 and abs(np.linalg.norm(c[3] - c[0]) - H) < .006)
    print(s, 'corner order over', n, 'fully visible panels,', part, 'partly outside skipped: mirrored', wind, 'rotated 90', sides, 'left column pointing up', flip, 'no truth match', other)


for s in [k for k in P if k == 'train' or k.startswith('val')]:
    corners(s)
    c, d, prof, miss, empty, col = collections.Counter(), [], collections.Counter(), 0, 0, []
    smp = random.Random(0).sample(P[s], min(600, len(P[s])))
    for p in P[s]:
        prof[p.parent.parent.name] += 1
        f = p.parent.parent / 'labels' / f'{p.stem}.txt'
        if not f.exists(): miss += 1; continue
        l = [x.split() for x in f.read_text().splitlines() if x.strip()]
        empty += not l; c.update(int(x[0]) for x in l)
        for x in l:
            if len(x) != 17 or not 0 <= int(x[0]) < 8: miss += 1
    for p in smp:
        im = cv2.imread(str(p))
        if im is None: miss += 1; continue
        h, w = im.shape[:2]; b, k, _, di, _ = load_truth(p, w, h); d += list(di)
        for bb, cc in zip(b.astype(int), k):
            q = im[bb[1]:bb[3], bb[0]:bb[2]].reshape(-1, 3).astype(float)
            if len(q) > 60:
                q = q[q.sum(1) >= np.percentile(q.sum(1), 60)].mean(0); col.append((q[0] > q[2]) == (cc < 4))
    print(s, 'classes', {NAMES[i]: c[i] for i in range(8)}, 'empty', empty, 'bad', miss, 'colour matches class', round(np.mean(col), 3),
          'dist hist 0-2-4-6-8+', np.histogram(np.nan_to_num(d, nan=-1), [-2, 0, 2, 4, 6, 8, 99])[0].tolist(), dict(prof))
