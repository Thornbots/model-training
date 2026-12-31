#!/usr/bin/env python3
"""Reject images whose LED colours drift from the official panel video, measured on the final JPEG.

For every labelled panel at least 12 px wide, the median-direction hue of its lit pixels must be
195 to 235 degrees (blue) or -28 to 22 (red). Every labelled panel of any size must also show
its team colour inside its own corners: at least 3 pixels and 5% of its box.
At most 10% of a blue panel's lit pixels may be green-cyan, which the median misses when only
the number is green. Measurements are cached in <root>/farm/colour2.jsonl.
Needs NumPy and Pillow. Run as a script to measure whole folders.
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MIN_WIDTH_PX = 12
MIN_LIT_PX, MIN_LIT_SHARE = 3, 0.05
VISIBLE = {'blue': (185.0, 260.0), 'red': (-35.0, 35.0)}  # wide: any recognisable team colour
MAX_GREENISH = 0.10  # share of lit pixels with a hue of 90 to 186 degrees
LIMITS = {'blue': (195.0, 235.0), 'red': (-28.0, 22.0)}  # real reds turn slightly pink at 5 m


def lit_hue(im):
    """Mean direction of the hue of lit, coloured pixels in degrees, or None if fewer than 8."""
    a = np.asarray(im.convert('HSV')).astype(float)
    h, s, v = a[..., 0] * 360 / 255, a[..., 1] / 255, a[..., 2] / 255
    m = (v > max(0.35, 0.6 * v.max())) & (s > 0.25)
    if m.sum() < 8:
        return None
    x = np.deg2rad(h[m])
    return float(np.rad2deg(np.arctan2(np.sin(x).mean(), np.cos(x).mean())))


def greenish(im) -> float:
    """Share of lit, coloured pixels that are green to cyan; 0 if fewer than 8 are lit."""
    a = np.asarray(im.convert('HSV')).astype(float)
    lit = (a[..., 2] > 150) & (a[..., 1] > 76)
    h = a[..., 0][lit] * 360 / 255
    return float(((h > 90) & (h < 186)).mean()) if len(h) >= 8 else 0.0


def shows_colour(im, corners, box_area, team) -> bool:
    """True if the panel's own area, not a neighbour in its box, shows its team colour."""
    cx, cy = (sum(c[i] for c in corners) / 4 for i in (0, 1))
    poly = [(cx + 1.08 * (x - cx), cy + 1.08 * (y - cy)) for x, y in corners]  # include the border LEDs' glow
    x0, y0 = max(0, int(min(x for x, _ in poly)) - 1), max(0, int(min(y for _, y in poly)) - 1)
    x1, y1 = min(im.width, int(max(x for x, _ in poly)) + 2), min(im.height, int(max(y for _, y in poly)) + 2)
    if x1 <= x0 or y1 <= y0:
        return False
    mask = Image.new('L', (x1 - x0, y1 - y0))
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in poly], fill=1, outline=1)
    a = np.asarray(im.crop((x0, y0, x1, y1)).convert('HSV')).astype(float)
    h = a[..., 0] * 360 / 255
    lo, hi = VISIBLE[team]
    if team == 'red':
        h = (h + 180) % 360 - 180
    n = ((np.asarray(mask) > 0) & (h >= lo) & (h <= hi) & (a[..., 1] > 0.35 * 255) & (a[..., 2] > 0.18 * 255)).sum()
    return n >= max(MIN_LIT_PX, MIN_LIT_SHARE * box_area)


def inspect(image: Path):
    """(hues, invisible, green): [(team, hue)] of measurable panels, panels showing no team colour, largest greenish share."""
    hues, invisible, green = [], [], 0.0
    lines = [x.split() for x in (image.parent.parent / 'labels' / f'{image.stem}.txt').read_text().splitlines() if x.strip()]
    if not lines:
        return hues, invisible, green
    truth = json.loads((image.parent.parent / 'truth' / f'{image.stem}.json').read_text())
    im = Image.open(image).convert('RGB')
    w, h = im.size
    f = w / (2 * math.tan(math.radians(truth['hfov_degrees']) / 2))
    for v, panel in zip(lines, truth['panels'], strict=True):
        team = 'blue' if int(v[0]) < 4 else 'red'
        x, y, bw, bh = map(float, v[1:5])
        corners = [(w / 2 + f * k[0] / k[2], h / 2 + f * k[1] / k[2]) for k in panel['keypoints_camera']]
        if not shows_colour(im, corners, bw * w * bh * h, team):
            invisible.append([int(v[0]), round(bw * w, 1)])
        if bw * w < MIN_WIDTH_PX:
            continue
        crop = im.crop((int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w) + 1, int((y + bh / 2) * h) + 1))
        if team == 'blue':
            green = max(green, greenish(crop))
        hue = lit_hue(crop)
        if hue is not None:
            hues.append((team, hue % 360 if team == 'blue' else hue))
    return hues, invisible, green


def reasons(hues, invisible, green) -> list[str]:
    out = ['hue'] if any(not LIMITS[t][0] <= h <= LIMITS[t][1] for t, h in hues) else []
    return out + ['no_colour'] * bool(invisible) + ['greenish'] * (green > MAX_GREENISH)


def verdicts(root: Path, items):
    """{(split, index): [reasons to drop]} for merged images, measuring only new ones."""
    cache = root / 'farm/colour2.jsonl'
    known = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            known[r['split'], r['index']] = reasons(r['hues'], r['invisible'], r['green'])
    new = [i for i in items if i not in known]
    paths = [next(p for p in (root / d / s / 'images' / f'{i:06d}.jpg' for d in ('data', 'held')) if p.exists()) for s, i in new]
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as ex, open(cache, 'a') as f:
        for (s, i), (hues, invisible, green) in zip(new, ex.map(inspect, paths, chunksize=32)):
            known[s, i] = reasons(hues, invisible, green)
            f.write(json.dumps(dict(split=s, index=i, drop=known[s, i], hues=[[t, round(h, 1)] for t, h in hues], invisible=invisible, green=round(green, 3))) + '\n')
    return {k: known[k] for k in items}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dirs', nargs='+', type=Path, help='folders searched for images/*.jpg')
    p.add_argument('--list', type=Path, help='write the dropped images here')
    a = p.parse_args()
    files = [f for d in a.dirs for f in sorted(d.rglob('images/*.jpg'))]
    with ProcessPoolExecutor(6) as ex:
        found = list(ex.map(inspect, files, chunksize=16))
    drop = [reasons(*x) for x in found]
    hues = [x[0] for x in found]
    print(f'{len(files)} images, dropped {sum(map(bool, drop))}: hue {sum("hue" in d for d in drop)}, no colour {sum("no_colour" in d for d in drop)}, greenish {sum("greenish" in d for d in drop)}')
    if a.list:
        a.list.write_text(''.join(json.dumps(dict(file=str(f), drop=d, hues=x[0], invisible=x[1])) + '\n' for f, d, x in zip(files, drop, found) if d))
    for team, (lo, hi) in LIMITS.items():
        v = np.array([h for hs in hues for t, h in hs if t == team])
        if len(v):
            q = np.percentile(v, [1, 5, 50, 95, 99]).round().astype(int).tolist()
            print(f'{team}: {len(v)} panels, 1/5/50/95/99% {q}, below {lo:.0f}: {(v < lo).mean():.1%}, above {hi:.0f}: {(v > hi).mean():.1%}')


if __name__ == '__main__':
    main()
