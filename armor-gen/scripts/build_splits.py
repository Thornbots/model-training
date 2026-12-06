#!/usr/bin/env python3
"""Build leak-free splits like v3: 13,500 training-profile images -> 12,000 train +
1,500 test (whole scenes), 1,500 held-out val, and the 1,500-image gate set.
Writes <data>/splits/{train,val,test,gate}.txt and v4.yaml."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

TRAIN_SPLITS = (('std', 3000, 332), ('bright', 3000, 332), ('hard', 3000, 332), ('bright_hard', 3000, 336), ('neg', 1500, 168))
NAMES = ['blue_1', 'blue_2', 'blue_3', 'blue_sentry', 'red_1', 'red_2', 'red_3', 'red_sentry']


def scene_groups(d: Path, expected: int, vps: int) -> list[list[Path]]:
    assert (d / '.noise_applied').exists(), f'{d}: sensor noise not applied'
    imgs = sorted((d / 'images').glob('*.jpg'))
    assert len(imgs) == expected, f'{d}: expected {expected}, got {len(imgs)}'
    groups = defaultdict(list)
    for ip in imgs:
        groups[int(ip.stem) // vps].append(ip)
    return [groups[k] for k in sorted(groups)]


def take_exact(groups, n, rng):
    shuffled = list(groups)
    rng.shuffle(shuffled)
    chosen, rest, cur = [], [], 0
    for g in shuffled:
        if cur + len(g) <= n:
            chosen.append(g)
            cur += len(g)
        else:
            rest.append(g)
    assert cur == n, f'cannot take exactly {n} images in whole scenes (got {cur})'
    return chosen, rest


def summary(paths):
    cls, empty = Counter(), 0
    for ip in paths:
        lines = [l for l in (ip.parent.parent / 'labels' / f'{ip.stem}.txt').read_text().splitlines() if l.strip()]
        empty += not lines
        cls.update(int(l.split()[0]) for l in lines)
    return {'images': len(paths), 'empty': empty, 'plates': sum(cls.values()), 'per_class': dict(sorted(cls.items()))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--vps', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261203)
    a = p.parse_args()
    rng = random.Random(a.seed)
    train, test = [], []
    for name, total, n_test in TRAIN_SPLITS:
        te, tr = take_exact(scene_groups(a.data / name, total, a.vps), n_test, rng)
        train += [ip for g in tr for ip in g]
        test += [ip for g in te for ip in g]
    val = [ip for g in scene_groups(a.data / 'val', 1500, a.vps) for ip in g]
    gate = [ip for g in scene_groups(a.data / 'gate', 1500, a.vps) for ip in g]
    sets = {'train': train, 'val': val, 'test': test, 'gate': gate}
    assert [len(v) for v in sets.values()] == [12000, 1500, 1500, 1500], {k: len(v) for k, v in sets.items()}
    keys = list(sets)
    for i, k in enumerate(keys):
        for k2 in keys[i + 1:]:
            assert not set(sets[k]) & set(sets[k2]), f'{k} and {k2} overlap'
    out = a.data / 'splits'
    out.mkdir(exist_ok=True)
    for k, v in sets.items():
        (out / f'{k}.txt').write_text('\n'.join(str(ip) for ip in sorted(v)) + '\n')
    names = ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES))
    (out / 'v4.yaml').write_text(
        f'path: {out}\ntrain: {out / "train.txt"}\nval: {out / "val.txt"}\ntest: {out / "test.txt"}\n'
        f'kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n{names}')
    stats = {k: summary(v) for k, v in sets.items()}
    (out / 'summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
