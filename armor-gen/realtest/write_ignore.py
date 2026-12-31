"""Step 5: write ignore/<stem>.txt (pixel x0 y0 x1 y1) from the by-eye picks, and a sheet of every box to check.
usage: write_ignore.py REALTEST_DIR OUT_DIR
NOT and PICK are by-eye choices for this test set: indices into cands.json that are not panels, and into
ends.json that are. They only fit the frames that build.py makes from the 26 clips and drop.txt."""
import collections
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
NOT = {36, 37}  # the robot's yellow light bar
PICK = [4, 11, 18, 27, 29, 35, 39, 43, 47, 52, 60, 62, 65, 69, 82, 88, 90, 92, 98, 101,
        137, 138, 148, 152, 158, 179, 181, 184, 196]
cands = json.loads((out / 'cands.json').read_text())
ends = json.loads((out / 'ends.json').read_text())
info = {}
for f in src.glob('real-*/labels/*.txt'):
    v = np.array([l.split() for l in f.read_text().split('\n') if l], float)
    info[f.stem] = (f.parent.parent.name, v[:, 1:3] * [960, 540], v[:, 3:5] * [960, 540])


def grow(stem, b):
    """a sliver's box covers at least most of a panel's height, so a detector's box mostly lands inside"""
    _, c, wh = info[stem]
    ph, pw = wh[:, 1].max(), None
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    cy = float(np.clip(cy, c[:, 1].mean() - .25 * ph, c[:, 1].mean() + .25 * ph))
    w, h = max(b[2] - b[0] + 4, .42 * ph), max(b[3] - b[1] + 4, 1.0 * ph)
    return [int(max(0, cx - w / 2)), int(max(0, cy - h / 2)), int(min(960, cx + w / 2 + 1)), int(min(540, cy + h / 2 + 1))]


boxes = collections.defaultdict(list)
for i, k in enumerate(cands):
    if i not in NOT:
        boxes[k[1]].append(grow(k[1], k[2:6]))
for i in PICK:
    s, stem, x0, y0, x1, y1, ph = ends[i]
    im = cv2.imread(str(src / s / 'images' / f'{stem}.jpg')).astype(np.float32)
    y0, y1 = max(0, int((y0 + y1) / 2 - .6 * ph)), int((y0 + y1) / 2 + .6 * ph)
    x0, x1 = max(0, x0), min(960, x1)
    cx = float(info[stem][1][0, 0])  # start 1.4 panel heights out, clear of the labelled panel's glow
    x0, x1 = (x0, min(x1, int(cx - 1.4 * ph))) if x0 < cx else (max(x0, int(cx + 1.4 * ph)), x1)
    z = cv2.GaussianBlur(im[y0:y1, x0:x1], (3, 3), 0)
    b, g, r = z[..., 0], z[..., 1], z[..., 2]
    ch = r - np.maximum(g, b) if stem[0] == 'r' else b - np.maximum(g, r)
    m = (ch > max(8, .45 * np.percentile(ch, 99.5))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3), np.uint8)))
    if n < 2:
        print("no lit colour, skipped:", i, stem)
        continue
    k = 1 + int(np.argmax([ch[(lab == j) & (m > 0)].sum() for j in range(1, n)]))
    x, y, w, h, _ = st[k]
    boxes[stem].append(grow(stem, [x0 + x, y0 + y, x0 + x + w, y0 + y + h]))

boxes['r7_3m_f00342'].append([0, 383, 8, 422])  # a few px of a mirrored lit panel at the left edge


def merge(bs):
    res = []
    for b in bs:
        for o in res:
            if min(b[2], o[2]) > max(b[0], o[0]) and min(b[3], o[3]) > max(b[1], o[1]):
                o[:] = [min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3])]
                break
        else:
            res.append(list(b))
    return res


for s in ('real-dev', 'real-final'):
    d = src / s / 'ignore'
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir()
count = collections.Counter()
tiles = []
for stem in sorted(boxes):
    s = info[stem][0]
    bs = merge(boxes[stem])
    (src / s / 'ignore' / f'{stem}.txt').write_text(''.join(f'{a} {b} {c} {d}\n' for a, b, c, d in bs))
    count[s] += len(bs)
    im = cv2.imread(str(src / s / 'images' / f'{stem}.jpg'))
    for x0, y0, x1, y1 in bs:
        p = cv2.copyMakeBorder(im, 60, 60, 60, 60, cv2.BORDER_CONSTANT)
        cx, cy = (x0 + x1) // 2 + 60, (y0 + y1) // 2 + 60
        h = max(36, int((y1 - y0) * .9))
        z = cv2.resize(p[cy - h:cy + h, cx - h:cx + h], (192, 192), interpolation=cv2.INTER_CUBIC)
        k = 96 / h
        cv2.rectangle(z, (int(96 - (x1 - x0) / 2 * k), int(96 - (y1 - y0) / 2 * k)),
                      (int(96 + (x1 - x0) / 2 * k), int(96 + (y1 - y0) / 2 * k)), (0, 255, 255), 1)
        cv2.putText(z, stem, (2, 10), 0, .32, (0, 255, 255), 1)
        tiles.append(z)
for k in range(0, len(tiles), 80):
    t = tiles[k:k + 80] + [np.zeros_like(tiles[0])] * (80 - len(tiles[k:k + 80]))
    cv2.imwrite(str(out / f'ig_{k // 80:02d}.jpg'), np.vstack([np.hstack(t[j:j + 10]) for j in range(0, 80, 10)]))
# left and right edges of the 3 m frames, where mirrored copies of the robot can sit
strips = []
for stem in sorted(info):
    if '_3m' not in stem:
        continue
    s, c, wh = info[stem]
    im = cv2.imread(str(src / s / 'images' / f'{stem}.jpg'))
    cy, ph = int(c[:, 1].mean()), int(wh[:, 1].max())
    p = cv2.copyMakeBorder(im, 60, 60, 0, 0, cv2.BORDER_CONSTANT)[cy + 60 - ph:cy + 60 + ph]
    t = np.hstack([cv2.resize(p[:, :70], (140, 116)), np.full((116, 3, 3), (0, 200, 0), np.uint8),
                   cv2.resize(p[:, -70:], (140, 116))])
    cv2.putText(t, stem, (2, 10), 0, .32, (0, 255, 255), 1)
    strips.append(t)
for k in range(0, len(strips), 72):
    t = strips[k:k + 72] + [np.zeros_like(strips[0])] * (72 - len(strips[k:k + 72]))
    cv2.imwrite(str(out / f'edge_{k // 72:02d}.jpg'), np.vstack([np.hstack(t[j:j + 6]) for j in range(0, 72, 6)]))
print(dict(count), len(tiles), 'boxes', len(boxes), 'frames', len(strips), '3m frames')
