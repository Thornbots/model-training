"""Step 2: scale candidate frames to our camera, write YOLO pose labels, split by clip, draw contact sheets.
usage: build.py WORK_DIR OUT_DIR [drop.txt]   (drop.txt: image stems rejected by eye)"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refine as RF

cv2.setNumThreads(2)
CLS = {'b1': 0, 'b4': 1, 'b3': 2, 'b7': 3, 'r1': 4, 'r4': 5, 'r3': 6, 'r7': 7}
NAMES = ['blue_1', 'blue_4', 'blue_3', 'blue_7', 'red_1', 'red_4', 'red_3', 'red_7']
ORDER = ['b1', 'b3', 'b4', 'b7', 'r1', 'r3', 'r4', 'r7']
PER_CLIP, W, H = 12, 960, 540
KP = np.array([(-54.655, 41.795), (54.655, 41.795), (54.655, -41.795), (-54.655, -41.795)])
BOX = np.array([(-59.7, 53.2), (59.7, 53.2), (59.7, -53.2), (-59.7, -53.2)])


def split_of(clip):
    c, dist = clip[:2], clip.split('_')[1]
    if clip in ('b7_3m_4', 'r7_3m_2'):  # second clip of the same class and distance
        return 'real-final'
    if c == 'r1' and dist != '5m':  # r1_3m yields only 2 frames: swapped so both splits get enough red_1
        return 'real-final' if dist == '2m' else 'real-dev'
    return 'real-dev' if (ORDER.index(c) + ['2m', '3m', '5m'].index(dist)) % 2 == 0 else 'real-final'


def project(Hm, q):
    v = np.c_[q, np.ones(len(q))] @ np.array(Hm).T
    return v[:, :2] / v[:, 2:]


def inside(a, b):
    return a[0] >= b[0] - 6 and a[1] >= b[1] - 6 and a[0] + a[2] <= b[0] + b[2] + 6 and a[1] + a[3] <= b[1] + b[3] + 6


def sane(p):
    """a panel is near enough a parallelogram at these ranges, and its corners fill the lit blob"""
    k = project(p['H'], KP)
    top, right, bottom, left = k[1] - k[0], k[2] - k[1], k[2] - k[3], k[3] - k[0]
    ln = np.linalg.norm
    ang = lambda a, b: np.degrees(np.arccos(np.clip(a @ b / ln(a) / ln(b), -1, 1)))
    if not (.8 < ln(top) / ln(bottom) < 1.25 and .83 < ln(left) / ln(right) < 1.2):
        return False
    if ang(top, bottom) > 13 or ang(left, right) > 13 or left[1] <= 0 or right[1] <= 0 or top[0] <= 0:
        return False
    rel = np.ptp(k, axis=0) / p['box'][2:]
    centre = (k.mean(0) - p['box'][:2]) / p['box'][2:]
    return .66 < rel[0] < 1.08 and .66 < rel[1] < 1.04 and (np.abs(centre - .5) < .12).all()


def main():
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    drop = set(Path(sys.argv[3]).read_text().split()) if len(sys.argv) > 3 else set()
    if out.exists():
        sys.exit(f'{out} exists, give a new directory')
    for s in ('real-dev', 'real-final'):
        for d in ('images', 'labels'):
            (out / s / d).mkdir(parents=True)
    sheets = out / 'sheets'
    sheets.mkdir()
    report = {}
    for cd in sorted((work / 'cand').iterdir()):
        name = cd.name
        dist = int(name.split('_')[1][0])
        res = json.loads((cd / 'fit.json').read_text())
        ok = []
        for r in res:
            # a blob inside a fitted panel is its digit, not another panel
            r['suspicious'] = [u for u in r['suspicious'] if not any(inside(u['box'], p['box']) for p in r['panels'])]
            if not r['panels']:
                continue
            bgr = cv2.imread(str(cd / f'{r["frame"]:05d}.jpg'))
            F = RF.core_image(bgr, name[0] == 'r')
            good = True
            for p in r['panels']:
                f = RF.refine(F, p['H'])
                if f is None or f[1] > 1.0 or f[2] < 24:
                    q = RF.climb(bgr[..., ::-1], p['H'], name[1], name[0] == 'r', p['box'])
                    if q is None:
                        good = False
                        break
                    p.update(q)
                    continue
                p['H'], p['rms_mm'] = f[0], f[1]
            for u in r['suspicious'] if good else []:
                q = RF.rescue(bgr[..., ::-1], F, u['box'], name[1], name[0] == 'r')
                if q is None:
                    good = False
                    break
                r['panels'].append(q)
            if good and all(sane(p) for p in r['panels']):
                ok.append(r)
        if not ok:
            report[name] = 0
            continue
        cols = []
        for r in ok:
            main_ = max(r['panels'], key=lambda p: p['box'][3] * p['box'][2])
            k = project(main_['H'], KP)
            cols.append((np.linalg.norm(k[3] - k[0]) + np.linalg.norm(k[2] - k[1])) / 2)
        s = 615 * 0.08359 / dist / float(np.median(cols))
        made = []
        for r in ok:
            stem = f'{name}_f{r["frame"]:05d}'
            if stem in drop:
                continue
            im = cv2.imread(str(cd / f'{r["frame"]:05d}.jpg'))
            small = cv2.resize(im, (round(3840 * s), round(2160 * s)), interpolation=cv2.INTER_AREA)
            sh, sw = small.shape[:2]
            quads = [((project(p['H'], KP) + .5) * s, (project(p['H'], BOX) + .5) * s) for p in r['panels']]
            centre = max(quads, key=lambda q: np.ptp(q[1][:, 1]))[1].mean(0)
            # crop if the scaled frame is larger than the camera image, else centre it and mirror the edges
            all_ = np.vstack([q[1] for q in quads])
            lo_, hi_ = all_.min(0), all_.max(0)

            wide = max(np.ptp(q[1][:, 0]) for q in quads)

            def place(size, small_, a, b, c, prefer):
                if small_ > size:  # crop
                    return -int(np.clip(c - size / 2, 0, small_ - size))
                # pad: a panel closer to an edge than the pad is wide gets mirrored. Keep its glow out too.
                for m in (wide, wide / 2, wide / 4, 0):
                    low = max(0, int(np.ceil(size - 2 * small_ + b + m)))
                    high = min(size - small_, int(a - m))
                    if low <= high:
                        return int(np.clip(prefer, low, high))
            ox = place(W, sw, lo_[0], hi_[0], centre[0], (W - sw) // 2)
            oy = place(H, sh, lo_[1], hi_[1], centre[1], H - sh)  # pad above: walls, not floor near the robot
            if ox is None or oy is None:
                continue
            cut = small[max(0, -oy):max(0, -oy) + min(H, sh), max(0, -ox):max(0, -ox) + min(W, sw)]
            top, left = max(0, oy), max(0, ox)
            canvas = cv2.copyMakeBorder(cut, top, H - top - cut.shape[0], left, W - left - cut.shape[1],
                                        cv2.BORDER_REFLECT_101)
            lines, keep = [], []
            bad = False
            for kp, bx in quads:
                kp, bx = kp + [ox, oy], bx + [ox, oy]
                lo, hi = bx.min(0), bx.max(0)
                # a panel cut by the crop, or close enough to a padded edge to be mirrored into it
                if (lo < 0).any() or (hi > [W, H]).any():
                    bad = True
                c, wh = (lo + hi) / 2, hi - lo
                v = [str(CLS[name[:2]])] + [f'{x:.6f}' for x in (c[0] / W, c[1] / H, wh[0] / W, wh[1] / H)]
                for x, y in kp:
                    v += [f'{x / W:.6f}', f'{y / H:.6f}', '2']
                lines.append(' '.join(v))
                keep.append((kp, bx))
            if not bad:
                made.append((stem, canvas, lines, keep, r))
        if len(made) > PER_CLIP:
            made = [made[i] for i in np.linspace(0, len(made) - 1, PER_CLIP).round().astype(int)]
        report[name] = len(made)
        split = split_of(name)
        tiles = []
        for stem, canvas, lines, keep, r in made:
            cv2.imwrite(str(out / split / 'images' / f'{stem}.jpg'), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / split / 'labels' / f'{stem}.txt').write_text('\n'.join(lines) + '\n')
            # left: whole frame with boxes. right: every labelled panel enlarged, TL red, TR green, BR blue, BL white
            whole = canvas.copy()
            for kp, bx in keep:
                cv2.polylines(whole, [bx.round().astype(np.int32)], True, (0, 255, 0), 1)
            tile = [cv2.resize(whole, (640, 360), interpolation=cv2.INTER_AREA)]
            for i in range(3):
                z = np.zeros((360, 360, 3), np.uint8)
                if i < len(keep):
                    kp, bx = keep[i]
                    c = bx.mean(0)
                    n = max(np.ptp(bx, axis=0).max() * 1.35, 16)
                    A = np.float32([[360 / n, 0, 180 - c[0] * 360 / n], [0, 360 / n, 180 - c[1] * 360 / n]])
                    z = cv2.warpAffine(canvas, A, (360, 360), flags=cv2.INTER_LANCZOS4)
                    for (x, y), col in zip(kp, [(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 255)]):
                        p = (A @ [x, y, 1]).round().astype(int)
                        cv2.drawMarker(z, (int(p[0]), int(p[1])), col, cv2.MARKER_CROSS, 14, 1)
                tile.append(z)
            t = np.hstack(tile)
            cv2.putText(t, f'{stem} {split} n={len(keep)}', (6, 16), 0, .5, (0, 255, 255), 1)
            tiles.append(t)
        for i in range(0, len(tiles), 6):
            cv2.imwrite(str(sheets / f'{name}_{i // 6}.jpg'), np.vstack(tiles[i:i + 6]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / 'counts.json').write_text(json.dumps(report, indent=1))
    summary = {s: len(list((out / s / 'images').glob('*.jpg'))) for s in ('real-dev', 'real-final')}
    print(report, summary)


if __name__ == '__main__':
    main()
