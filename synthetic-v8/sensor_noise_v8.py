"""Apply v8 camera imperfections + optional black vertical letterboxing (exact geometry preserved)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def motion_kernel(k: int, angle_deg: float) -> np.ndarray:
    ker = np.zeros((k, k), dtype=np.float32)
    ker[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    s = ker.sum()
    return ker / s if s > 1e-6 else np.eye(k, dtype=np.float32) / k


def pad_black_vertical(dataset_dir: Path, stem: str, img: np.ndarray, target_h: int = 640) -> np.ndarray:
    h, w = img.shape[:2]
    if w != 640 or h >= target_h:
        return img
    pad_top = (target_h - h) // 2
    canvas = np.zeros((target_h, w, 3), dtype=img.dtype)
    canvas[pad_top:pad_top + h, :] = img

    lbl_path = dataset_dir / 'labels' / f'{stem}.txt'
    lines = [l.strip() for l in lbl_path.read_text().splitlines() if l.strip()]
    new_lines = []
    for l in lines:
        vals = list(map(float, l.split()))
        cls = int(vals[0])
        cx, cy, bw, bh = vals[1:5]
        cy = (cy * h + pad_top) / target_h
        bh = (bh * h) / target_h
        kpts = []
        for i in range(4):
            kx, ky, kv = vals[5 + 3 * i:8 + 3 * i]
            ky = (ky * h + pad_top) / target_h
            kpts.extend([kx, ky, int(kv)])
        new_lines.append(' '.join(map(str, [cls, cx, cy, bw, bh] + kpts)))
    lbl_path.write_text('\n'.join(new_lines) + '\n' if new_lines else '')

    truth_path = dataset_dir / 'truth' / f'{stem}.json'
    if truth_path.exists():
        t = json.loads(truth_path.read_text())
        t['height'] = target_h
        truth_path.write_text(json.dumps(t, indent=2) + '\n')
    return canvas


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('dataset', type=Path, help='Dataset root containing images/, labels/, truth/')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--start-index', type=int, default=0)
    p.add_argument('--end-index', type=int, default=None)
    p.add_argument('--black-pad-prob', type=float, default=0.0, help='Probability to pad 640x{360,480} with black bars to 640x640')
    a = p.parse_args()

    img_dir = a.dataset / 'images'
    paths = sorted(img_dir.glob('*.jpg'))
    if a.end_index is not None:
        paths = [pt for pt in paths if a.start_index <= int(pt.stem) < a.end_index]

    vignette_cache = {}
    for path in paths:
        idx = int(path.stem) if path.stem.isdigit() else 0
        rng = np.random.default_rng(a.seed * 100000 + idx)
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        image = image.astype(np.float32)
        h, w = image.shape[:2]

        if (h, w) not in vignette_cache:
            cy, cx = h / 2.0, w / 2.0
            y_grid, x_grid = np.ogrid[:h, :w]
            r2 = ((x_grid - cx) / cx) ** 2 + ((y_grid - cy) / cy) ** 2
            vignette_cache[(h, w)] = np.clip(r2 / 2.0, 0.0, 1.0).astype(np.float32)
        vignette_base = vignette_cache[(h, w)]

        # 3ms RealSense manual exposure keeps blur mild
        roll = rng.random()
        if roll < 0.14:
            image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(0.35, 0.85)))
        elif roll < 0.24:
            k = int(rng.choice((3, 5)))
            ker = motion_kernel(k, float(rng.uniform(0.0, 180.0)))
            image = cv2.filter2D(image, -1, ker)

        if rng.random() < 0.20:
            shift_x = int(rng.choice((-1, 1)))
            ch = 2 if rng.random() < 0.5 else 0
            s_dir = 1 if ch == 2 else -1
            image[:, :, ch] = np.roll(image[:, :, ch], s_dir * shift_x, axis=1)

        wb = rng.uniform(0.90, 1.12, size=(1, 1, 3)).astype(np.float32)
        gamma = float(rng.uniform(0.90, 1.18))
        gain = float(rng.uniform(0.86, 1.14))
        image = 255.0 * np.power(np.clip(image / 255.0, 0.0, 1.0), gamma)
        image = image * wb * gain

        if rng.random() < 0.45:
            strength = float(rng.uniform(0.10, 0.30))
            image = image * (1.0 - strength * vignette_base)[:, :, None]

        # RealSense gain=64 luminance + coarse chroma sensor noise
        if rng.random() < 0.85:
            read_sig = float(rng.uniform(1.4, 4.2))
            shot_scale = float(rng.uniform(0.03, 0.09))
            sigma_map = np.sqrt(read_sig ** 2 + shot_scale * np.clip(image, 0.0, 255.0))
            image = image + rng.normal(0.0, 1.0, image.shape).astype(np.float32) * sigma_map
            chroma_coarse = rng.normal(0.0, float(rng.uniform(1.2, 3.2)), (max(1, h // 2), max(1, w // 2), 3)).astype(np.float32)
            image = image + cv2.resize(chroma_coarse, (w, h), interpolation=cv2.INTER_LINEAR)

        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
        if w == 640 and h < 640 and rng.random() < a.black_pad_prob:
            image = pad_black_vertical(a.dataset, path.stem, image, 640)

        q = int(rng.integers(52, 93))
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, q]):
            raise OSError(path)


if __name__ == '__main__':
    main()
