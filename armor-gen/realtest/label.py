"""Step 1: decode candidate frames from the official clips, convert HLG to sRGB, find and fit every panel.
usage: label.py VIDEO_DIR WORK_DIR [clip ...]"""
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
import cv2
import numpy as np

cv2.setNumThreads(1)
P = 6.43
NCAND = 30
GLYPH = {
    '1': '....###... ...####... ..#####... .######... .##.###... ....###... ....###... ....###... ....###... ....###... ....###... ....###...',
    '3': '..######.. .########. .##....##. .......##. .......##. ...#####.. ...#####.. .......##. .......##. .##....##. .########. ..######..',
    '4': '.......##. ......###. .....####. ....#####. ...##.###. ..##..###. .##...###. ##....###. ########## ########## ......###. ......###.',
    '7': '.########. .########. .########. ......###. ......###. ......###. ......###. ......###. ......###. ......###. ......###. ......###.',
}
BORDER = ([(s * (i + .5) * P, t * 48.225) for i in range(8) for s in (-1, 1) for t in (-1, 1)]
          + [(s * 54.655, t * (i + .5) * P) for i in range(7) for s in (-1, 1) for t in (-1, 1)]
          + [(s * 51.44, t * 45.01) for s in (-1, 1) for t in (-1, 1)])
BORDER = np.array(BORDER)
assert len(BORDER) == 64


def leds(d):
    on, off = [], []
    for r, row in enumerate(GLYPH[d].split()):
        for c, ch in enumerate(row):
            (on if ch == '#' else off).append(((c - 4.5) * P, (5.5 - r) * P))
    return np.array(on), np.array(off)


def to_srgb(x):
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    lut = np.arange(65536, dtype=np.float32) / 65535
    lut = np.where(lut <= .5, lut * lut / 3, (np.exp((lut - c) / a) + b) / 12).astype(np.float32)
    L = lut[x]
    Y = L @ np.array([.2627, .6780, .0593], np.float32)
    L *= (np.power(np.maximum(Y, 1e-6), .2) * 3.77)[..., None]
    M = np.array([[1.6605, -.5876, -.0728], [-.1246, 1.1329, -.0083], [-.0182, -.1006, 1.1187]], np.float32)
    L = np.clip(L @ M.T, 0, 1)
    s = np.where(L <= .0031308, L * 12.92, 1.055 * np.power(L, 1 / 2.4) - .055)
    return (s * 255 + .5).astype(np.uint8)


def litmask(rgb, red):
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    m = (r > 120) & (r - g > 60) & (r - b > 40) if red else (b > 140) & (b - r > 80)
    return m.astype(np.uint8)


def template(d, T):
    on, _ = leds(d)
    w, h = int(140 * T), int(124 * T)
    im = np.zeros((h, w), np.float32)
    S = np.array([[T, 0, w / 2], [0, -T, h / 2], [0, 0, 1]], float)  # mm (y up) -> template px
    px = lambda q: (q @ S[:2, :2].T + S[:2, 2])
    ring = np.array([(-48.225, 48.225), (48.225, 48.225), (54.655, 41.795), (54.655, -41.795), (48.225, -48.225),
                     (-48.225, -48.225), (-54.655, -41.795), (-54.655, 41.795)])
    cv2.polylines(im, [px(ring).round().astype(np.int32)], True, 1.0, max(1, int(round(4 * T))))
    for p in px(on):
        cv2.circle(im, (int(round(p[0])), int(round(p[1]))), max(1, int(round(3.2 * T))), 1.0, -1)
    return cv2.GaussianBlur(im, (0, 0), 1.2 * T), S


def project(H, q):
    v = np.c_[q, np.ones(len(q))] @ H.T
    return v[:, :2] / v[:, 2:]


def sample(F, pts):
    """best lit value in a 3x3 neighbourhood"""
    out = []
    h, w = F.shape
    for x, y in pts:
        x, y = int(round(x)), int(round(y))
        out.append(F[y - 1:y + 2, x - 1:x + 2].max() if 1 <= x < w - 1 and 1 <= y < h - 1 else 0.)
    return np.array(out)


def fit(F, box, d, rect):
    """fit the LED pattern to one colour blob; returns (score, H mm->image, stats) or None"""
    x, y, w, h = box
    m = int(.25 * max(w, h)) + 6
    x0, y0 = max(0, x - m), max(0, y - m)
    crop = cv2.GaussianBlur(F[y0:y + h + m, x0:x + w + m], (0, 0), max(1.0, h / 110))
    T = float(np.clip(h / 102, .6, 3.0))
    tmpl, S = template(d, T)
    c, (rw, rh), ang = rect
    if ang > 45:
        ang, rw, rh = ang - 90, rh, rw
    elif ang < -45:
        ang, rw, rh = ang + 90, rh, rw
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    on, off = leds(d)
    # off positions away from lit LEDs, so blur and glow do not count against a good fit
    off = off[np.min(np.linalg.norm(off[:, None] - on[None], axis=2), axis=1) > 1.2 * P]
    gap = np.array([(s * 40.0, v) for s in (-1, 1) for v in np.arange(-32, 33, P)])
    off = np.vstack([off, gap])
    best = None
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-5)
    for k in (1.0, .92, 1.08):
        sx, sy = rw * k / (112.5 if rw > 8 else 112.5), rh * k / 101.0
        A = np.array([[ca * sx, -sa * sy, c[0] - x0], [sa * sx, ca * sy, c[1] - y0], [0, 0, 1]], float)
        A = A @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], float)  # mm y up -> image y down
        W = (A @ np.linalg.inv(S)).astype(np.float32)
        try:
            _, Wa = cv2.findTransformECC(tmpl, crop, W[:2].copy(), cv2.MOTION_AFFINE, crit, None, 5)
            W = np.vstack([Wa, [0, 0, 1]]).astype(np.float32)
            cc, W = cv2.findTransformECC(tmpl, crop, W, cv2.MOTION_HOMOGRAPHY, crit, None, 3)
        except cv2.error:
            continue
        H = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float) @ W.astype(float) @ S
        H /= H[2, 2]
        k4 = project(H, np.array([(-54.655, 41.795), (54.655, 41.795), (54.655, -41.795), (-54.655, -41.795)]))
        top, left, right = k4[1] - k4[0], k4[3] - k4[0], k4[2] - k4[1]
        roll = np.degrees(np.arctan2(top[1], top[0]))
        hl, hr = np.linalg.norm(left), np.linalg.norm(right)
        if top[0] <= 0 or left[1] <= 0 or right[1] <= 0 or abs(roll) > 30 or not .75 < hl / hr < 1.33:
            continue
        if not .12 < np.linalg.norm(top) / ((hl + hr) / 2) < 1.7:
            continue
        b = float((sample(F, project(H, BORDER)) > 0).mean())
        g = float((sample(F, project(H, on)) > 0).mean())
        pts = project(H, off)
        o = float(np.mean([F[int(np.clip(round(v), 0, F.shape[0] - 1)), int(np.clip(round(u), 0, F.shape[1] - 1))]
                           for u, v in pts]))
        score = b + g - o + cc
        if best is None or score > best[0]:
            best = (score, H, dict(border=round(b, 3), glyph=round(g, 3), off=round(o, 3), cc=round(float(cc), 3)))
        if b > .97 and g > .97 and cc > .7:
            break
    return best


def find(rgb, name):
    red, d = name[0] == 'r', name[1]
    F = litmask(rgb, red).astype(np.float32)
    closed = cv2.morphologyEx(F.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    good, bad = [], []
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        if h < 40 or h > 600 or w < 6 or w > 2.2 * h:
            continue
        r = fit(F, (x, y, w, h), d, cv2.minAreaRect(c)) if w >= .2 * h else None
        # far panels: glow fills the gaps between dots, so "dark" positions cannot be tested
        if r and (r[2]['border'] >= .72 and r[2]['glyph'] >= .8 and r[2]['off'] <= .3 and r[2]['cc'] >= .55
                  or h < 110 and r[2]['border'] >= .92 and r[2]['glyph'] >= .92 and r[2]['cc'] >= .35):
            good.append(dict(H=r[1].tolist(), box=[x, y, w, h], **r[2]))
        else:
            bad.append(dict(box=[x, y, w, h], fill=round(float(F[y:y + h, x:x + w].mean()), 3), fit=r[2] if r else None))
    return good, bad


def suspicious(good, bad):
    """unfitted blobs that could be a lit panel next to a fitted one"""
    out = []
    for b in bad:
        x, y, w, h = b['box']
        for g in good:
            gx, gy, gw, gh = g['box']
            near = abs(x + w / 2 - gx - gw / 2) < 7 * gh and abs(y + h / 2 - gy - gh / 2) < 2 * gh
            inside = x >= gx - 5 and y >= gy - 5 and x + w <= gx + gw + 5 and y + h <= gy + gh + 5
            if near and not inside and .65 * gh < h < 1.45 * gh and w > .07 * h:
                out.append(b)
                break
    return out


def clip(args):
    path, work = args
    name = path.stem
    out = work / 'cand' / name
    out.mkdir(parents=True, exist_ok=True)
    n = int(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=nb_frames',
                            '-of', 'csv=p=0', str(path)], capture_output=True, text=True).stdout.strip().strip(','))
    idx = [int(v) for v in np.linspace(12, n - 13, NCAND)]
    sel = '+'.join(f'eq(n\\,{i})' for i in idx)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path), '-filter_threads', '1', '-vf',
                          f'select={sel},scale=in_color_matrix=bt2020:in_range=tv:out_range=pc,format=rgb48le',
                          '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    res = []
    for i in idx:
        raw = p.stdout.read(3840 * 2160 * 6)
        if len(raw) < 3840 * 2160 * 6:
            break
        rgb = to_srgb(np.frombuffer(raw, '<u2').reshape(2160, 3840, 3))
        good, bad = find(rgb, name)
        sus = suspicious(good, bad)
        cv2.imwrite(str(out / f'{i:05d}.jpg'), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        res.append(dict(frame=i, panels=good, suspicious=sus))
    p.wait()
    (out / 'fit.json').write_text(json.dumps(res))
    print(name, 'frames', len(res), 'usable', sum(bool(r['panels']) and not r['suspicious'] for r in res),
          'panels', sum(len(r['panels']) for r in res), flush=True)


if __name__ == '__main__':
    vd, work = Path(sys.argv[1]), Path(sys.argv[2])
    clips = [vd / f'{c}.mp4' for c in sys.argv[3:]] or sorted(vd.glob('*.mp4'))
    with Pool(min(4, len(clips))) as pool:
        pool.map(clip, [(c, work) for c in clips], chunksize=1)
