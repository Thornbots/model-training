"""RealSense colour sensor model for armor-gen renders, in place (port of synthetic-v8 sensor_noise_v8.py).

Mild blur or motion blur (3 ms exposure), chroma shift, white balance, gamma/gain,
vignette, gain-64 read/shot noise with coarse chroma grain, then JPEG at q 52-92.
Geometry is unchanged, so labels stay valid. Deterministic per image index.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def motion_kernel(k: int, angle_deg: float) -> np.ndarray:
    ker = np.zeros((k, k), dtype=np.float32)
    ker[k // 2, :] = 1.0
    m = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    ker = cv2.warpAffine(ker, m, (k, k))
    s = ker.sum()
    return ker / s if s > 1e-6 else np.eye(k, dtype=np.float32) / k


def process(path: Path, seed: int, blur_p: float, wb_range: tuple[float, float] = (0.90, 1.12), green_max: float = 0.0,
            gain_range: tuple[float, float] = (0.86, 1.14)) -> None:
    rng = noise_rng = np.random.default_rng(seed * 100000 + int(path.stem))
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    image = image.astype(np.float32)
    h, w = image.shape[:2]
    extra = {}  # set by the match-hard profile: noise gain, contrast and haze
    robots = False  # whole-robot pictures: the render holds the true motion blur, and thin far panels need a fine JPEG
    sidecar = path.parent.parent / 'truth' / f'{path.stem}.json'
    if sidecar.exists():
        truth = json.loads(sidecar.read_text())
        extra = truth.get('match_hard', {}).get('sensor') or {}
        robots = 'sequence' in truth or 'views' in truth
        if 'sequence' in truth:  # one look for all its frames; only the noise is new in each
            rng = np.random.default_rng([seed, truth['sequence']['scene']])
            noise_rng = np.random.default_rng(seed * 100000 + int(path.stem))
    cy, cx = h / 2.0, w / 2.0
    yg, xg = np.ogrid[:h, :w]
    vignette = np.clip((((xg - cx) / cx) ** 2 + ((yg - cy) / cy) ** 2) / 2.0, 0.0, 1.0).astype(np.float32)

    # v8 split blur_p 0.24 as 0.14 Gaussian, 0.10 motion.
    roll = rng.random()
    if roll < blur_p * 14 / 24:
        image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(0.35, 0.85)))
    elif roll < blur_p and not robots:
        image = cv2.filter2D(image, -1, motion_kernel(int(rng.choice((3, 5))), float(rng.uniform(0.0, 180.0))))

    if rng.random() < 0.20:
        shift = int(rng.choice((-1, 1)))
        ch = 2 if rng.random() < 0.5 else 0
        image[:, :, ch] = np.roll(image[:, :, ch], (1 if ch == 2 else -1) * shift, axis=1)

    wb = rng.uniform(*wb_range, size=(1, 1, 3)).astype(np.float32)
    if green_max:  # BGR: keep blue LEDs from turning turquoise
        wb[..., 1] = np.minimum(wb[..., 1], green_max * wb[..., 0])
    gamma = float(rng.uniform(0.90, 1.18))
    gain = float(rng.uniform(*gain_range))
    image = 255.0 * np.power(np.clip(image / 255.0, 0.0, 1.0), gamma) * wb * gain

    if rng.random() < 0.45:
        image = image * (1.0 - float(rng.uniform(0.10, 0.30)) * vignette)[:, :, None]

    if extra:
        image = image * extra['contrast'] + extra['lift']
    if rng.random() < 0.85:
        read_sig = float(rng.uniform(1.4, 4.2)) * extra.get('noise', 1.0)
        shot = float(rng.uniform(0.03, 0.09))
        sigma = np.sqrt(read_sig ** 2 + shot * np.clip(image, 0.0, 255.0))
        image = image + noise_rng.normal(0.0, 1.0, image.shape).astype(np.float32) * sigma
        chroma = noise_rng.normal(0.0, float(rng.uniform(1.2, 3.2)), (max(1, h // 2), max(1, w // 2), 3)).astype(np.float32)
        image = image + cv2.resize(chroma, (w, h), interpolation=cv2.INTER_LINEAR)

    q = int(rng.integers(52, 93))
    how = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444] if robots else [cv2.IMWRITE_JPEG_QUALITY, q]
    if not cv2.imwrite(str(path.with_suffix('.jpg')), np.clip(image, 0.0, 255.0).astype(np.uint8), how):
        raise OSError(path)
    if path.suffix == '.png':
        path.unlink()


def _job(args):
    process(*args)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path, help='split directory containing images/')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--blur-p', type=float, default=0.24, help='probability of Gaussian or motion blur (v8: 0.24)')
    p.add_argument('--wb', type=float, nargs=2, default=(0.90, 1.12), help='per-channel white-balance gain range')
    p.add_argument('--green-max', type=float, default=0.0, help='largest green gain relative to blue (0: no limit)')
    p.add_argument('--gain', type=float, nargs=2, default=(0.86, 1.14), help='overall gain range, applied after clipping')
    p.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    a = p.parse_args()
    cv2.setNumThreads(1)
    paths = sorted(q for q in (a.dataset / 'images').iterdir() if q.suffix in ('.jpg', '.png'))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(_job, [(pt, a.seed, a.blur_p, tuple(a.wb), a.green_max, tuple(a.gain)) for pt in paths], chunksize=32))
    print(f'[sensor_noise] {a.dataset.name}: {len(paths)} images')


if __name__ == '__main__':
    main()
