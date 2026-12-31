"""Step 4: larger view of each unmarked end of single-label robots, to pick lit side panels by eye.
usage: ignore_ends.py REALTEST_DIR OUT_DIR   (OUT_DIR as in step 3)"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
cands = json.loads((out / 'cands.json').read_text())
ends, tiles = [], []
for f in sorted(glob.glob(f'{src}/real-*/images/*.jpg'), key=lambda f: Path(f).name):
    f = Path(f)
    v = np.array([l.split() for l in (f.parent.parent / 'labels' / f'{f.stem}.txt').read_text().split('\n') if l], float)
    if len(v) != 1:
        continue
    im = cv2.imread(str(f))
    cx, cy = v[0, 1] * 960, v[0, 2] * 540
    pw, ph = v[0, 3] * 960, v[0, 4] * 540
    for side in (-1, 1):
        a, b = sorted([cx + side * .62 * pw, cx + side * (.62 * pw + 2.6 * ph)])
        if any(k[1] == f.stem and a - 4 < (k[2] + k[4]) / 2 < b + 4 for k in cands):
            continue
        r = [int(a), int(cy - .9 * ph), int(b), int(cy + .9 * ph)]
        p = cv2.copyMakeBorder(im, 100, 100, 100, 100, cv2.BORDER_CONSTANT)
        z = cv2.resize(p[r[1] + 100:r[3] + 100, r[0] + 100:r[2] + 100], (260, 180), interpolation=cv2.INTER_CUBIC)
        cv2.putText(z, f'{len(ends)} {f.stem}', (2, 10), 0, .33, (0, 255, 255), 1)
        cv2.rectangle(z, (0, 0), (259, 179), (0, 160, 0), 1)
        ends.append([f.parent.parent.name, f.stem, *r, float(ph)])
        tiles.append(z)
(out / 'ends.json').write_text(json.dumps(ends))
for k in range(0, len(tiles), 56):
    t = tiles[k:k + 56] + [np.zeros_like(tiles[0])] * (56 - len(tiles[k:k + 56]))
    cv2.imwrite(str(out / f'e2_{k // 56:02d}.jpg'), np.vstack([np.hstack(t[j:j + 7]) for j in range(0, 56, 7)]))
print(len(ends), 'unmarked ends')
