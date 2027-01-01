"""Snap a coarse panel homography to the LED cores: at each of the 64 border LEDs, find the core across the
ring, then refit (robust Gauss-Newton on the distance across the ring, so merged strokes work too)."""
import cv2
import numpy as np

import label as R

B = R.BORDER


def normals():
    n = np.zeros_like(B)
    for i, (x, y) in enumerate(B):
        if abs(y) > 47:
            n[i] = (0, np.sign(y))
        elif abs(x) > 53:
            n[i] = (np.sign(x), 0)
        else:
            n[i] = (np.sign(x) * .7071, np.sign(y) * .7071)
    return n


N = normals()


def core_image(bgr, red):
    """candidate images to refine on. green picks the LED core over the halo. pure red has no green and grey
    glare does, so red panels also try redness"""
    f = bgr.astype(np.float32)
    out = [f[..., 1] + .4 * f.max(2)] + ([np.clip(f[..., 2] - .6 * f[..., 0], 0, None)] if red else [])
    return [cv2.GaussianBlur(v, (0, 0), .8) for v in out]


def refine(Fs, H0):
    """best of the candidate images: many LEDs found and a small residual"""
    got = [f for f in (_refine(F, H0) for F in Fs) if f]
    return max(got, key=lambda f: f[2] - 40 * f[1]) if got else None


def _refine(F, H0):
    """returns (H, rms of the residual across the ring in mm, number of LEDs used)"""
    H = np.array(H0, float)
    rms, used = 99., 0
    for it, reach in enumerate((6.0, 5.0, 3.5, 3.0, 2.5)):
        p = R.project(H, B)
        out = R.project(H, B + N) - p  # one mm outward, in pixels
        along = R.project(H, B + N[:, ::-1] * [-1, 1]) - p  # one mm along the ring
        u = np.c_[-along[:, 1], along[:, 0]] / np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
        u *= np.where((u * out).sum(1) < 0, -1, 1)[:, None]  # the edge's image normal, pointing outward
        per_mm = np.maximum((out * u).sum(1), 1e-3)  # pixels across the edge per mm of panel
        t = np.linspace(-1, 1, 41)
        # never narrower than a few pixels, or a foreshortened side column cannot be caught
        span = np.maximum(reach * per_mm, min(reach, 1.2 * reach * float(np.median(per_mm))))
        pos = p[:, None, :] + u[:, None, :] * (t[None, :] * span[:, None])[..., None]
        v = cv2.remap(F, pos[..., 0].astype(np.float32), pos[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        lo, hi = v.min(1), v.max(1)
        w = np.clip(v - (lo + .6 * (hi - lo))[:, None], 0, None)
        off = (w * t).sum(1) / np.maximum(w.sum(1), 1e-6) * span  # pixels along u
        ok = hi - lo > 25
        if ok.sum() < 16:
            return None
        obs = p + u * off[:, None]
        h = H.ravel()[:8].copy()

        def resid(h):
            q = R.project(np.append(h, 1).reshape(3, 3), B)
            return ((q - obs) * u).sum(1)[ok]
        for _ in range(4):
            r = resid(h)
            c = max(.6, 1.5 * np.median(np.abs(r)))
            wt = np.where(np.abs(r) < c, 1.0, c / np.maximum(np.abs(r), 1e-9)) * (np.abs(r) < 4 * c)
            J = np.empty((len(r), 8))
            for k in range(8):
                step = 1e-6 * max(abs(h[k]), 1e-3)
                d = h.copy()
                d[k] += step
                J[:, k] = (resid(d) - r) / step
            s = np.linalg.norm(J, axis=0) + 1e-9
            A = (J / s) * wt[:, None]
            h = h - np.linalg.lstsq(A, r * wt, rcond=1e-6)[0] / s
        H = np.append(h, 1).reshape(3, 3)
        r = resid(h) / per_mm[ok]
        keep = np.abs(r) < 3
        rms, used = float(np.sqrt(np.mean(r[keep] ** 2))) if keep.any() else 99., int(keep.sum())
    return H, rms, used


C4 = np.float32([(-54.655, 41.795), (54.655, 41.795), (54.655, -41.795), (-54.655, -41.795)])


def climb(rgb, H0, d, red, box):
    """move the four corners until lit LED positions are bright and dark ones are dark; returns a panel or None"""
    x, y, w, h = box
    x0, y0 = max(0, x - 40), max(0, y - 40)
    crop = rgb[y0:y + h + 40, x0:x + w + 40]
    lit = R.litmask(crop, red).astype(np.float32)
    core = crop[..., 1].astype(np.float32) / 255
    F = cv2.GaussianBlur(lit, (0, 0), 1.6) + .7 * cv2.GaussianBlur(core, (0, 0), .8) * cv2.dilate(lit, np.ones((5, 5)))
    on, off = R.leds(d)
    off = off[np.min(np.linalg.norm(off[:, None] - on[None], axis=2), axis=1) > 1.2 * R.P]
    off = np.vstack([off, [(s * 43.0, v) for s in (-1, 1) for v in np.arange(-32, 33, R.P)]])
    pts = np.vstack([B, on, off])
    wt = np.r_[np.full(len(B), 1 / len(B)), np.full(len(on), 1 / len(on)), np.full(len(off), -1 / len(off))]

    def score(c):
        H = cv2.getPerspectiveTransform(C4, np.float32(c - [x0, y0]))
        q = R.project(H, pts).astype(np.float32)
        return float(cv2.remap(F, q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR)[0] @ wt)
    c = R.project(np.array(H0, float), C4)
    best = score(c)
    for step in (6, 4, 2.5, 1.5, .8, .4):
        for _ in range(12):
            moved = False
            # single corners, then whole sides, so a column can slide without the others
            for idx in ((0,), (1,), (2,), (3,), (0, 3), (1, 2), (0, 1), (2, 3), (0, 1, 2, 3)):
                for axis in (0, 1):
                    for sign in (1, -1):
                        n = c.copy()
                        n[list(idx), axis] += sign * step
                        v = score(n)
                        if v > best + 1e-5:
                            c, best, moved = n, v, True
            if not moved:
                break
    H = cv2.getPerspectiveTransform(C4, np.float32(c - [x0, y0]))
    hit = lambda q: float((R.sample(lit, R.project(H, q)) > 0).mean())
    b, g = hit(B), hit(on)
    q = R.project(H, off).astype(np.float32)
    o = float(cv2.remap(lit, q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR)[0].mean())
    top, left, right = c[1] - c[0], c[3] - c[0], c[2] - c[1]
    if b < .88 or g < .88 or o > .5 or top[0] <= 0 or left[1] <= 0 or right[1] <= 0:
        return None
    if abs(np.degrees(np.arctan2(top[1], top[0]))) > 50 or not .7 < np.linalg.norm(left) / np.linalg.norm(right) < 1.43:
        return None
    return dict(H=cv2.getPerspectiveTransform(C4, np.float32(c)), box=box, border=b, glyph=g, off=o, climbed=True)


def rescue(rgb, F, box, d, red):
    """side panels too foreshortened for the pattern search: start from the ring's four extreme points"""
    x, y, w, h = box
    m = R.litmask(rgb[y:y + h, x:x + w], red)
    cs, _ = cv2.findContours(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    q = max(cs, key=cv2.contourArea)[:, 0, :].astype(float) + [x, y]
    u = (q - q.min(0)) / np.maximum(np.ptp(q, axis=0), 1)  # so tall thin rings keep four distinct corners
    s, t = u[:, 0] + u[:, 1], u[:, 0] - u[:, 1]
    ext = np.array([q[s.argmin()], q[t.argmax()], q[s.argmax()], q[t.argmin()]])
    H0 = cv2.getPerspectiveTransform(np.float32([(-52.5, 46), (52.5, 46), (52.5, -46), (-52.5, -46)]), np.float32(ext))
    return climb(rgb, H0, d, red, box)
