#!/usr/bin/env python3
"""Build leak-free 12,000 train / 1,500 val / 1,500 test splits from v8_848_* (848x480) renders."""
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(os.environ.get('ARMOR_SIM_ROOT', '/home/blaise/scratch/armor-sim-archlinux'))
DATA = BASE / 'v8_data'


def load_scene_groups(split: str, expected_n: int, vps: int = 4) -> list[list[Path]]:
    d = BASE / split
    assert (d / '.noise_applied').exists(), f'{split}: missing .noise_applied'
    imgs = sorted((d / 'images').glob('*.jpg'))
    assert len(imgs) == expected_n, f'{split}: expected {expected_n}, got {len(imgs)}'
    groups: dict[int, list[Path]] = defaultdict(list)
    for ip in imgs:
        groups[int(ip.stem) // vps].append(ip)
    return [groups[k] for k in sorted(groups)]


def take_exact(groups: list[list[Path]], target_n: int, rng: random.Random) -> tuple[list[list[Path]], list[list[Path]]]:
    shuffled = list(groups)
    rng.shuffle(shuffled)
    chosen, rest = [], []
    cur = 0
    for g in shuffled:
        if cur + len(g) <= target_n:
            chosen.append(g)
            cur += len(g)
        else:
            rest.append(g)
    while cur < target_n:
        need = target_n - cur
        cand = next((i for i, g in enumerate(rest) if len(g) <= need), None)
        if cand is None:
            raise RuntimeError(f'Cannot reach exact {target_n} from remaining groups (at {cur})')
        chosen.append(rest.pop(cand))
        cur += len(chosen[-1])
    return chosen, rest


def summarize(name: str, paths: list[Path]) -> None:
    cls_counts = Counter()
    empty = 0
    for ip in paths:
        lp = ip.parent.parent / 'labels' / f'{ip.stem}.txt'
        lines = [l for l in lp.read_text().splitlines() if l.strip()]
        if not lines:
            empty += 1
        for l in lines:
            cls_counts[int(l.split()[0])] += 1
    total_boxes = sum(cls_counts.values())
    print(f'[{name:5s}] imgs={len(paths):5d} | empty={empty:4d} ({100 * empty / len(paths):4.1f}%) | '
          f'boxes={total_boxes:5d} | cls={dict(sorted(cls_counts.items()))}')


def main() -> None:
    rng = random.Random(20261202)
    # 13,500 non-heldout -> 12,000 train + 1,500 test (scene-grouped, zero leakage)
    split_specs = [
        ('v8_848_std', 3000, 332),
        ('v8_848_bright', 3000, 332),
        ('v8_848_hard', 3000, 332),
        ('v8_848_bright_hard', 3000, 336),
        ('v8_848_neg', 1500, 168),
    ]
    train_paths: list[Path] = []
    test_paths: list[Path] = []
    for split, total_n, test_n in split_specs:
        groups = load_scene_groups(split, total_n, vps=4)
        te_g, tr_g = take_exact(groups, test_n, rng)
        train_paths.extend(ip for g in tr_g for ip in g)
        test_paths.extend(ip for g in te_g for ip in g)

    # 1,500 heldout -> 1,500 val
    val_groups = load_scene_groups('v8_848_val', 1500, vps=4)
    val_paths = [ip for g in val_groups for ip in g]

    assert len(train_paths) == 12000, f'Expected 12000 train, got {len(train_paths)}'
    assert len(val_paths) == 1500, f'Expected 1500 val, got {len(val_paths)}'
    assert len(test_paths) == 1500, f'Expected 1500 test, got {len(test_paths)}'
    assert not (set(train_paths) & set(val_paths))
    assert not (set(train_paths) & set(test_paths))
    assert not (set(val_paths) & set(test_paths))

    DATA.mkdir(parents=True, exist_ok=True)
    tr_txt = DATA / 'train_848_15k.txt'
    va_txt = DATA / 'val_848_15k.txt'
    te_txt = DATA / 'test_848_15k.txt'
    yaml_p = DATA / '848_15k.yaml'

    tr_txt.write_text('\n'.join(str(p) for p in sorted(train_paths)) + '\n')
    va_txt.write_text('\n'.join(str(p) for p in sorted(val_paths)) + '\n')
    te_txt.write_text('\n'.join(str(p) for p in sorted(test_paths)) + '\n')
    yaml_p.write_text(
        f'path: {DATA}\n'
        f'train: {tr_txt}\n'
        f'val: {va_txt}\n'
        f'test: {te_txt}\n'
        'kpt_shape: [4, 3]\n'
        'flip_idx: [1, 0, 3, 2]\n'
        'names:\n'
        '  0: blue_1\n'
        '  1: blue_2\n'
        '  2: blue_3\n'
        '  3: blue_sentry\n'
        '  4: red_1\n'
        '  5: red_2\n'
        '  6: red_3\n'
        '  7: red_sentry\n'
    )

    summarize('train', train_paths)
    summarize('val', val_paths)
    summarize('test', test_paths)
    print(f'Wrote {yaml_p}')


if __name__ == '__main__':
    main()
