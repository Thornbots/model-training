#!/usr/bin/env python3
"""Build a v6 training set from rendered LED and old-panel images. Refuses to touch an existing set.

  build_v6_set.py OUT --old CHUNKS [--old LIST.txt] --led LIST.txt [--led-labels DIR] [options]

--old  a folder of rendered chunks (<split>_<start>/{images,labels,truth}), or a list of training images. A chunk's
       split name decides its use: *_val and *_val_hard become check lists, *_gate*, *_test_* lists for scoring only, and
       everything else is for training.
--led  training images with their own LED corners; labels/ and truth/ are beside images/. Their corners move to where an
       old panel's bar ends would be (--bar-size), from the 3D corners in truth/. --led-labels DIR takes ready ones
       instead: DIR/<split>/{labels,truth}, as `render_armor.py --truth-only --corners bars` writes them.
--led-val and --led-val-hard are check lists; they need --led-labels. --check-from SET copies another set's check lists.

Images are hard links. Corner visibility in labels: 2 old, 1 LED, 0 hidden or outside."""
import argparse
import collections
import json
import math
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

NEAR_M = 0.4  # closer panels than the robot ever aims at
NAMES = '[blue_1, blue_2_or_4, blue_3, blue_sentry_or_7, red_1, red_2_or_4, red_3, red_sentry_or_7]'
CHECKS = {'val': 'val-old', 'val_hard': 'val-old-hard'}


def beside(image, folder, suffix):
    return image.parent.parent / folder / f'{image.stem}{suffix}'


def bar_corners(truth, labels, size):
    """LED label lines with the corners an old panel would have in the same plane. Classes and boxes stay."""
    w, h, out = truth['width'], truth['height'], []
    focal = w / 2 / np.tan(np.radians(truth['hfov_degrees']) / 2)
    assert len(labels) == len(truth['panels'])
    for panel, line in zip(truth['panels'], labels):
        v, own = list(map(float, line.split())), np.array(panel['keypoints_camera'])
        right, up = own[1] - own[0] + own[2] - own[3], own[0] - own[3] + own[1] - own[2]
        right, up = right / np.linalg.norm(right), up / np.linalg.norm(up)
        fields = [int(v[0]), *v[1:5]]
        for i, (sx, sy) in enumerate(((-1, 1), (1, 1), (1, -1), (-1, -1))):
            x0, y0, z0 = own[i]
            seen = z0 > 0.05 and 0 <= x0 / z0 * focal / w + 0.5 < 1 and 0 <= y0 / z0 * focal / h + 0.5 < 1
            hidden = v[7 + 3 * i] == 0 and seen  # something covers the LED corner
            p = own.mean(0) + sx * right * size[0] / 2 + sy * up * size[1] / 2
            x, y = (p[0] / p[2] * focal / w + 0.5, p[1] / p[2] * focal / h + 0.5) if p[2] > 0.05 else (-1, -1)
            fields += [x, y, 1] if 0 <= x < 1 and 0 <= y < 1 and not hidden else [0, 0, 0]
        out.append(' '.join(map(str, fields)))
    return out


def read(job, size):
    """(use, kind/split, image, label lines, truth path, nearest panel in metres)"""
    use, kind, split, image, label, truth = job
    lines = [x.strip() for x in label.read_text().splitlines() if x.strip()]
    t = json.loads(truth.read_text())
    assert len(lines) == len(t['panels']), label
    near = min((math.dist(q['position'], (0, 0, 0)) for q in t['panels']), default=math.inf)
    if size:
        near = min((float(np.linalg.norm(np.mean(q['keypoints_camera'], 0))) for q in t['panels']), default=math.inf)
        lines = bar_corners(t, lines, size)
    return use, f'{kind}/{split}', image, lines, truth, near


def use_of(split):
    """Training, a check list or a scoring list, from an old split's name."""
    rest = split.split('_', 1)[1]
    return CHECKS.get(rest) or ('test-old' if 'test' in rest else {'gate': 'gate-old', 'gate_hard': 'gate-old-hard'}.get(rest, 'train'))


def old_jobs(source):
    if source.is_file():
        images = [(Path(x).parts[-3], Path(x)) for x in source.read_text().split()]
        return [('train', 'old', s, i, beside(i, 'labels', '.txt'), beside(i, 'truth', '.json')) for s, i in images]
    jobs = []
    for chunk in sorted(c for c in source.iterdir() if c.is_dir() and '.' not in c.name):
        split = chunk.name.rsplit('_', 1)[0]
        jobs += [(use_of(split), 'old', split, i, beside(i, 'labels', '.txt'), beside(i, 'truth', '.json')) for i in sorted((chunk / 'images').glob('*.jpg'))]
    return jobs


def led_jobs(listing, use, labels):
    jobs = []
    for i in map(Path, listing.read_text().split()):
        split = i.parts[-3]
        own = labels / split if labels else i.parent.parent
        jobs.append((use, 'led', split, i, own / 'labels' / f'{i.stem}.txt', own / 'truth' / f'{i.stem}.json'))
    return jobs


def half_black(path):
    """An image whose floor is pure black below a lit top: two floors rendered at one height (fixed in render_armor.py)."""
    import cv2
    g = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return bool((g[90:] < 6).mean() > 0.5 and g[:60].mean() > 8)


def scene(path):
    return path.parent, int(path.stem) // 4


def put(out, row):
    _, folder, image, lines, truth, _ = row
    for k in ('images', 'labels', 'truth'):
        (out / folder / k).mkdir(parents=True, exist_ok=True)
    target = out / folder / 'images' / image.name
    os.link(os.path.realpath(image), target)
    (out / folder / 'labels' / f'{image.stem}.txt').write_text(''.join(x + '\n' for x in lines))
    shutil.copyfile(truth, out / folder / 'truth' / f'{image.stem}.json')
    return str(target)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out', type=Path)
    p.add_argument('--old', type=Path, action='append', default=[])
    p.add_argument('--led', type=Path, required=True)
    p.add_argument('--led-labels', type=Path)
    p.add_argument('--led-val', type=Path)
    p.add_argument('--led-val-hard', type=Path)
    p.add_argument('--bar-size', type=float, nargs=2, default=(0.131, 0.055), metavar=('WIDTH', 'HEIGHT'))
    p.add_argument('--skip', type=Path, help='list of images to leave out')
    p.add_argument('--near-share', type=float, default=0.0, help=f'drop training images with a panel under {NEAR_M} m only if more than this share of the labels are')
    p.add_argument('--drop-black-floors', action='store_true')
    p.add_argument('--check-from', type=Path, help='copy val*.txt from this set')
    p.add_argument('--jobs', type=int, default=8)
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists():
        sys.exit(f'{out} exists')
    if (a.led_val or a.led_val_hard) and not a.led_labels:
        sys.exit('--led-val and --led-val-hard need --led-labels')

    led = led_jobs(a.led, 'train', a.led_labels)
    for listing, use in ((a.led_val, 'val-led'), (a.led_val_hard, 'val-led-hard')):
        led += led_jobs(listing, use, a.led_labels) if listing else []
    old = [j for source in a.old for j in old_jobs(source)]
    skip = set(a.skip.read_text().split()) if a.skip else set()
    lists = collections.defaultdict(list)
    with ProcessPoolExecutor(a.jobs) as pool:
        for kind, jobs in (('led', led), ('old', old)):
            jobs = [j for j in jobs if str(j[3]) not in skip]
            if a.drop_black_floors:
                train = [j[3] for j in jobs if j[0] == 'train']
                bad = {scene(i) for i, b in zip(train, pool.map(half_black, train, chunksize=64)) if b}
                before = len(jobs)
                jobs = [j for j in jobs if j[0] != 'train' or scene(j[3]) not in bad]
                print(kind, 'images dropped for a black floor:', before - len(jobs))
            size = a.bar_size if kind == 'led' and not a.led_labels else None
            rows = list(pool.map(partial(read, size=size), jobs, chunksize=64))
            train = [r for r in rows if r[0] == 'train']
            labels = sum(len(r[3]) for r in train)
            near = sum(r[5] < NEAR_M for r in train)
            if near > a.near_share * max(1, labels):
                rows = [r for r in rows if r[0] != 'train' or r[5] >= NEAR_M]
                print(kind, f'training images dropped for a panel under {NEAR_M} m:', near)
            per_class = collections.Counter(int(x.split()[0]) for r in rows if r[0] == 'train' for x in r[3])
            print(kind, 'training images', sum(r[0] == 'train' for r in rows), 'labels per class', dict(sorted(per_class.items())))
            for r in rows:
                lists[r[0]].append(put(out, r))
    if a.check_from:
        for f in sorted(a.check_from.glob('val*.txt')):
            shutil.copyfile(f, out / f.name)
    else:
        lists['val'] = [x for k in ('val-old', 'val-old-hard', 'val-led', 'val-led-hard') for x in lists[k]]
    for name, files in lists.items():
        (out / f'{name}.txt').write_text('\n'.join(files) + '\n')
    checks = {tuple(Path(x).parts[-4:]) for x in (out / 'val.txt').read_text().split()}
    assert not checks & {tuple(Path(x).parts[-4:]) for x in lists['train']}, 'check images in the training list'
    (out / 'data.yaml').write_text(f'path: {out}\ntrain: train.txt\nval: val.txt\nkpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames: {NAMES}\n')
    print('built', out.name, {k: len(v) for k, v in lists.items()})


if __name__ == '__main__':
    main()
