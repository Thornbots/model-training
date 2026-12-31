"""Sheet of match-hard or objects images: each full frame with its labels, plus unmarked zooms of two panels or objects."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ['b1', 'b4', 'b3', 'b7', 'r1', 'r4', 'r3', 'r7']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--cols', type=int, default=5)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--count', type=int, default=60)
    p.add_argument('--scale', type=float, default=0.5)
    a = p.parse_args()
    tiles = []
    for ip in sorted((a.split / 'images').glob('*.jpg'))[a.start:a.start + a.count]:
        im = cv2.imread(str(ip))
        h, w = im.shape[:2]
        side = json.loads((a.split / 'truth' / f'{ip.stem}.json').read_text())
        note, objects = side.get('match_hard') or {}, side.get('objects')
        rows = [list(map(float, x.split())) for x in (a.split / 'labels' / f'{ip.stem}.txt').read_text().splitlines()]
        full = cv2.resize(im, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        fh, fw = full.shape[:2]
        zoom = np.zeros((fh, fh // 2, 3), np.uint8)
        for n, v in enumerate(sorted(rows, key=lambda v: abs(v[1] - 0.5))[:2]):  # the two panels nearest the middle
            half = max(v[3] * w, v[4] * h) * 0.75
            z = fh // 2 / (2 * half)
            m = np.array([[z, 0, fh / 4 - z * v[1] * w], [0, z, fh / 4 - z * v[2] * h]])
            zoom[n * (fh // 2):(n + 1) * (fh // 2)] = cv2.warpAffine(im, m, (fh // 2, fh // 2), flags=cv2.INTER_NEAREST)
            cv2.putText(zoom, f'{NAMES[int(v[0])]} {v[3] * w:.0f}px', (3, n * (fh // 2) + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
        for n, o in enumerate(sorted(objects['seen'], key=lambda o: abs(o['at'][0] / w - 0.5))[:2] if objects else ()):
            z = fh // 2 / max(30.0, 2.4 * o['width_px'])
            m = np.array([[z, 0, fh / 4 - z * o['at'][0]], [0, z, fh / 4 - z * o['at'][1]]])
            zoom[n * (fh // 2):(n + 1) * (fh // 2)] = cv2.warpAffine(im, m, (fh // 2, fh // 2), flags=cv2.INTER_NEAREST)
            cv2.putText(zoom, f"{o['colour']} {o['kind']} {o['width_px']:.0f}px", (3, n * (fh // 2) + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
        for v in rows:
            x0, y0, x1, y1 = [int(c * a.scale) for c in ((v[1] - v[3] / 2) * w, (v[2] - v[4] / 2) * h, (v[1] + v[3] / 2) * w, (v[2] + v[4] / 2) * h)]
            cv2.rectangle(full, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (0, 255, 0), 1)
            cv2.putText(full, NAMES[int(v[0])], (x0 - 2, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
        text = f"{ip.stem} " + ', '.join(note.get('light') if e == 'light' else note.get('cover') if e == 'cover' else e for e in note.get('effects', ['empty'])) + (' +objects' if note.get('decoys') else '')
        if objects:
            text = f"{ip.stem} {'lit robots' if rows else 'no lit panel'}, {len(objects['seen'])} coloured objects"
        cv2.putText(full, text + (f" {note['distance']}m {note['turn_degrees']:.0f}deg" if note else ''), (4, fh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
        tiles.append(np.hstack([full, zoom]))
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(a.out), np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == '__main__':
    main()
