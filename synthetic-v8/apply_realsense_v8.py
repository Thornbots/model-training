"""Convert existing rendered splits in place to RealSense 3ms/gain-64 exposure look (smooth linear light)."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def _emissive_mask(bgr_f: np.ndarray) -> np.ndarray:
    b, g, r = bgr_f[:, :, 0], bgr_f[:, :, 1], bgr_f[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    sat = (maxc - minc) / (maxc + 1e-4)
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    led = np.clip((maxc - 0.72) / 0.22, 0.0, 1.0) * np.clip((sat - 0.45) / 0.25, 0.0, 1.0)
    hot = np.clip((luma - 0.92) / 0.07, 0.0, 1.0)
    return np.clip(np.maximum(led, hot * 0.92), 0.0, 1.0).astype(np.float32)


def transform_realsense(bgr_u8: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = bgr_u8.shape[:2]
    srgb = bgr_u8.astype(np.float32) / 255.0
    lin = np.power(np.clip(srgb, 0.0, 1.0), 2.2)

    cur_mean = float(cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).mean())
    roll = rng.random()
    if roll < 0.25:
        target_mean = float(rng.uniform(16.0, 27.0))
    elif roll < 0.80:
        target_mean = float(rng.uniform(27.0, 48.0))
    else:
        target_mean = float(rng.uniform(48.0, 68.0))

    # Attenuate ambient smoothly without crushing highlights or quantizing bright white walls
    scale_srgb = float(np.clip(target_mean / max(cur_mean, 8.0), 0.22, 1.05))
    amb_scale = float(np.clip(scale_srgb ** 2.2, 0.035, 1.10))

    em = _emissive_mask(srgb)
    em_soft = cv2.GaussianBlur(em, (0, 0), sigmaX=1.2)
    halo = cv2.GaussianBlur(lin * em_soft[:, :, None], (0, 0), sigmaX=float(rng.uniform(4.5, 9.5)))

    # Smooth preservation of LEDs/ceiling lamps relative to darkened room
    hi_gain = float(rng.uniform(1.05, 1.65))
    halo_gain = float(rng.uniform(0.35, 0.75))
    out_lin = lin * (amb_scale + (hi_gain - amb_scale) * em_soft[:, :, None]) + halo * halo_gain

    # Subtle lens vignetting matching RealSense wide FOV
    cy, cx = h / 2.0, w / 2.0
    yg, xg = np.ogrid[:h, :w]
    r2 = ((xg - cx) / cx) ** 2 + ((yg - cy) / cy) ** 2
    vig = 1.0 - float(rng.uniform(0.08, 0.24)) * np.clip(r2 / 2.0, 0.0, 1.0).astype(np.float32)
    out_lin = out_lin * vig[:, :, None]

    # Soft highlight roll-off then linear->sRGB before analog/ADC gain=64 sensor noise
    out_lin = out_lin / (1.0 + 0.12 * np.maximum(out_lin - 0.85, 0.0))
    out_srgb = 255.0 * np.power(np.clip(out_lin, 0.0, 1.0), 1.0 / 2.2)

    wb = rng.uniform(0.93, 1.08, size=(1, 1, 3)).astype(np.float32)
    out_srgb = out_srgb * wb

    # D435 gain=64 read + shot + coarse chroma grain in float space
    read_sig = float(rng.uniform(1.5, 3.8))
    shot_scale = float(rng.uniform(0.025, 0.075))
    sigma_map = np.sqrt(read_sig ** 2 + shot_scale * np.clip(out_srgb, 0.0, 255.0))
    noise = rng.normal(0.0, 1.0, out_srgb.shape).astype(np.float32) * sigma_map
    chroma = rng.normal(0.0, float(rng.uniform(1.2, 2.8)), (max(1, h // 2), max(1, w // 2), 3)).astype(np.float32)
    out_srgb = out_srgb + noise + cv2.resize(chroma, (w, h), interpolation=cv2.INTER_LINEAR)

    return np.clip(out_srgb, 0.0, 255.0).astype(np.uint8)


def _worker(args: tuple[str, int]) -> bool:
    path_s, base_seed = args
    path = Path(path_s)
    bgr = cv2.imread(str(path))
    if bgr is None:
        return False
    stem_i = abs(hash(path.stem)) & 0x7FFFFFFF
    out = transform_realsense(bgr, base_seed * 1000003 + stem_i)
    q = int(np.random.default_rng(base_seed + stem_i).integers(58, 92))
    return bool(cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, q]))


def process_dataset(ds: Path, seed: int, workers: int) -> tuple[int, int]:
    marker = ds / '.realsense_applied'
    if marker.exists():
        print(f'[apply_realsense] {ds.name}: already converted, skipping.')
        return 0, 0
    imgs = sorted((ds / 'images').glob('*.jpg'))
    if not imgs:
        return 0, 0
    tasks = [(str(p), seed) for p in imgs]
    ok = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_worker, tasks, chunksize=64):
            if res:
                ok += 1
    marker.write_text(f'seed={seed} count={ok}\n')
    print(f'[apply_realsense] {ds.name}: converted {ok}/{len(imgs)} images.')
    return ok, len(imgs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('datasets', nargs='+', type=Path)
    p.add_argument('--seed', type=int, default=808)
    p.add_argument('--workers', type=int, default=min(10, os.cpu_count() or 8))
    p.add_argument('--preview', type=Path, default=None, help='Save before/after 6-tile grid without modifying datasets')
    a = p.parse_args()

    if a.preview:
        imgs = sorted((a.datasets[0] / 'images').glob('*.jpg'))
        picks = [imgs[i * max(1, len(imgs) // 6)] for i in range(min(6, len(imgs)))]
        top, bot = [], []
        for idx, pth in enumerate(picks):
            raw = cv2.imread(str(pth))
            conv = transform_realsense(raw, a.seed + idx)
            r_m = float(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).mean())
            c_m = float(cv2.cvtColor(conv, cv2.COLOR_BGR2GRAY).mean())
            t0 = cv2.resize(raw, (320, 240))
            t1 = cv2.resize(conv, (320, 240))
            cv2.putText(t0, f'Orig m={r_m:.1f}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(t1, f'RS3ms m={c_m:.1f}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 255), 2)
            top.append(t0)
            bot.append(t1)
        grid = np.vstack([np.hstack(top), np.hstack(bot)])
        cv2.imwrite(str(a.preview), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f'[apply_realsense] Wrote preview: {a.preview}')
        return

    for i, ds in enumerate(a.datasets):
        process_dataset(ds, a.seed + i * 17, a.workers)


if __name__ == '__main__':
    main()