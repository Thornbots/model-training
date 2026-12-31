"""Contact sheet of labelled panels sorted by width: raw crop beside the same crop with its label drawn."""
import argparse
from pathlib import Path

import cv2
import numpy as np

KP_COLOURS = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0)]  # TL TR BR BL (BGR)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--count', type=int, default=24)
    p.add_argument('--cols', type=int, default=4)
    p.add_argument('--tile', type=int, default=240)
    a = p.parse_args()
    items = []
    for ip in sorted((a.split / 'images').glob('*.jpg')):
        for line in (a.split / 'labels' / f'{ip.stem}.txt').read_text().splitlines():
            items.append((float(line.split()[3]), ip, list(map(float, line.split()))))
    items.sort(key=lambda t: -t[0])
    pick = [items[i] for i in np.unique(np.linspace(0, len(items) - 1, a.count).astype(int))]
    tiles = []
    for _, ip, v in pick:
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        half = max(v[3] * w, v[4] * h, 12) * 0.75
        s = a.tile / (2 * half)
        m = np.array([[s, 0, a.tile / 2 - s * v[1] * w], [0, s, a.tile / 2 - s * v[2] * h]])
        raw = cv2.warpAffine(img, m, (a.tile, a.tile), flags=cv2.INTER_NEAREST if s > 1 else cv2.INTER_AREA)
        lab = raw.copy()
        to = lambda x, y: tuple(int(round(c)) for c in m @ [x * w, y * h, 1])
        cv2.rectangle(lab, to(v[1] - v[3] / 2, v[2] - v[4] / 2), to(v[1] + v[3] / 2, v[2] + v[4] / 2), (255, 255, 255), 1)
        for i in range(4):
            if v[7 + 3 * i] > 0:
                cv2.circle(lab, to(v[5 + 3 * i], v[6 + 3 * i]), 3, KP_COLOURS[i], 1)
        cv2.putText(lab, f'{ip.stem} c{int(v[0])} {v[3] * w:.0f}px', (3, a.tile - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(np.hstack([raw, lab]))
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(a.out), np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]))


if __name__ == '__main__':
    main()
