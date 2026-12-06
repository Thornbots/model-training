"""Draw YOLO-pose labels (box, class, TL/TR/BR/BL keypoints) onto a contact sheet."""
import argparse
from pathlib import Path

import cv2
import numpy as np

NAMES = ['blue_1', 'blue_2', 'blue_3', 'blue_sentry', 'red_1', 'red_2', 'red_3', 'red_sentry']
KP_COLOURS = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0)]  # TL TR BR BL (BGR)


def draw(img_path: Path, crop: bool) -> np.ndarray:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    label = img_path.parent.parent / 'labels' / f'{img_path.stem}.txt'
    boxes = []
    for line in label.read_text().splitlines():
        if not line.strip():
            continue
        v = list(map(float, line.split()))
        cx, cy, bw, bh = v[1] * w, v[2] * h, v[3] * w, v[4] * h
        x0, y0, x1, y1 = int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)
        boxes.append((x0, y0, x1, y1))
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1)
        cv2.putText(img, NAMES[int(v[0])], (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        for i in range(4):
            kx, ky, kv = v[5 + 3 * i:8 + 3 * i]
            if kv > 0:
                cv2.circle(img, (round(kx * w), round(ky * h)), 2, KP_COLOURS[i], -1)
    if crop and boxes:
        x0, y0, x1, y1 = boxes[0]
        m = max(40, (x1 - x0))
        img = img[max(0, y0 - m):min(h, y1 + m), max(0, x0 - m):min(w, x1 + m)]
        img = cv2.resize(img, (480, 270))
    else:
        img = cv2.resize(img, (480, 270))
    cv2.putText(img, img_path.stem, (4, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--count', type=int, default=16)
    p.add_argument('--crop', action='store_true', help='zoom on the first labelled panel')
    p.add_argument('--cols', type=int, default=4)
    a = p.parse_args()
    imgs = [ip for ip in sorted((a.split / 'images').glob('*.jpg'))
            if (a.split / 'labels' / f'{ip.stem}.txt').read_text().strip() or not a.crop][:a.count]
    tiles = [draw(ip, a.crop) for ip in imgs]
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
    cv2.imwrite(str(a.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(a.out)


if __name__ == '__main__':
    main()
