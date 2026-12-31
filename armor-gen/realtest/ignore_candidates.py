"""Step 3: propose ignore boxes: lit-colour patches at panel height that no label covers. 
usage: ignore_candidates.py REALTEST_DIR OUT_DIR"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
cands = []
for f in sorted(glob.glob(f'{src}/real-*/images/*.jpg'), key=lambda f: Path(f).name):
    f = Path(f)
    im = cv2.imread(str(f))
    v = np.array([l.split() for l in (f.parent.parent / 'labels' / f'{f.stem}.txt').read_text().split('\n') if l], float)
    c, wh = v[:, 1:3] * [960, 540], v[:, 3:5] * [960, 540]
    ph = wh[:, 1].max()
    y0, y1 = (c[:, 1] - wh[:, 1] / 2).min() - .3 * ph, (c[:, 1] + wh[:, 1] / 2).max() + .3 * ph
    b, g, r = (im[..., i].astype(int) for i in range(3))
    mask = (((r > 45) & (r > 1.6 * g) & (r - b > 8)) if f.stem[0] == 'r'
            else ((b > 50) & (b > 1.45 * r) & (b - g > 10)))
    mask = mask.astype(np.uint8)
    for (cx, cy), (w, h) in zip(c, wh):  # labelled panel and its glow
        mask[max(0, int(cy - h * .62)):int(cy + h * .62) + 1, max(0, int(cx - w * .65)):int(cx + w * .65) + 1] = 0
    mask[:max(0, int(y0))] = 0
    mask[int(y1) + 1:] = 0
    merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(merged)
    for k in range(1, n):
        x, y, w, h, _ = st[k]
        if mask[lab == k].sum() >= 6 and h >= .2 * ph and np.min(np.abs(c[:, 0] - (x + w / 2))) < 4.5 * ph:
            near = float(np.min(np.abs(c[:, 0] - (x + w / 2))))
            cands.append([f.parent.parent.name, f.stem, int(x), int(y), int(x + w), int(y + h), near / ph])
out.mkdir(parents=True, exist_ok=True)
(out / 'cands.json').write_text(json.dumps(cands))
tiles = []
for i, (s, stem, x0, y0, x1, y1, _) in enumerate(cands):
    im = cv2.imread(f'{src}/{s}/images/{stem}.jpg')
    p = cv2.copyMakeBorder(im, 60, 60, 60, 60, cv2.BORDER_CONSTANT)
    cx, cy = (x0 + x1) // 2 + 60, (y0 + y1) // 2 + 60
    z = cv2.resize(p[cy - 30:cy + 30, cx - 45:cx + 45], (240, 160), interpolation=cv2.INTER_CUBIC)
    k = 240 / 90
    a = (int((x0 + 60 - (cx - 45)) * k) - 2, int((y0 + 60 - (cy - 30)) * k) - 2)
    b_ = (int((x1 + 60 - (cx - 45)) * k) + 2, int((y1 + 60 - (cy - 30)) * k) + 2)
    cv2.rectangle(z, a, b_, (0, 255, 255), 1)
    cv2.putText(z, f'{i} {stem}', (2, 10), 0, .35, (0, 255, 255), 1)
    tiles.append(z)
for k in range(0, len(tiles), 64):
    t = tiles[k:k + 64] + [np.zeros_like(tiles[0])] * (64 - len(tiles[k:k + 64]))
    cv2.imwrite(str(out / f'cand_{k // 64:02d}.jpg'), np.vstack([np.hstack(t[j:j + 8]) for j in range(0, 64, 8)]))
print(len(cands), 'candidates')
