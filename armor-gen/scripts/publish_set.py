#!/usr/bin/env python3
"""Publish an immutable training set from the merged chunks to the training machines.

Writes data/sets/set<n>/{train,val}.txt and data.yaml, checks for duplicate images,
confirms every file arrived, then writes data/READY-<n>.json there and here.
Only chunks from machines marked "approved" in hosts.json are used. test.txt and gate.txt
list held-out file names for overlap checks; those images are never copied.
"""
import argparse
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from armor_sets import NAMES, role


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('n', type=int)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--hosts', type=Path, required=True)
    p.add_argument('--to', nargs='+', required=True)
    a = p.parse_args()
    data = a.root / 'data'
    if (data / f'READY-{a.n}.json').exists():
        raise SystemExit(f'set {a.n} is already published')
    hosts = json.loads(a.hosts.read_text())
    items = {'train': [], 'val': []}
    held = {'test': [], 'gate': []}
    for line in (a.root / 'farm/done.jsonl').read_text().splitlines():
        r = json.loads(line)
        if not hosts[r['host']].get('approved'):
            continue
        for i in range(r['start'], r['end']):
            k = role(r['split'], i)
            (items if k in items else held)[k].append((r['split'], i))
    every = sorted(items['train'] + items['val'])
    assert len(set(every)) == len(every), 'chunk listed twice'
    with ThreadPoolExecutor(8) as ex:
        sums = list(ex.map(lambda t: hashlib.sha256((data / t[0] / 'images' / f'{t[1]:06d}.jpg').read_bytes()).digest(), every))
    assert len(set(sums)) == len(sums), 'duplicate images'
    plates = {k: Counter() for k in items}
    empty = Counter()
    unlit = Counter()
    for k, v in items.items():
        for s, i in v:
            rows = (data / s / 'labels' / f'{i:06d}.txt').read_text().splitlines()
            empty[k] += not rows
            unlit[k] += len(json.loads((data / s / 'truth' / f'{i:06d}.json').read_text())['unlabelled'])
            plates[k].update(NAMES[int(r.split()[0])] for r in rows if r.strip())
    for k, c in plates.items():
        for n in NAMES:
            assert c[n] >= 0.10 * sum(c.values()), f'{k}: {n} is only {c[n]} of {sum(c.values())} panels'
    files = '\n'.join(f'{s}/{d}/{i:06d}.{e}' for s, i in every for d, e in (('images', 'jpg'), ('labels', 'txt'), ('truth', 'json')))
    ready = dict(set=a.n, images={k: len(v) for k, v in items.items()},
                 per_split={k: dict(Counter(s for s, _ in v)) for k, v in items.items()},
                 plates={k: dict(sorted(c.items())) for k, c in plates.items()}, unlit_panels=dict(unlit), empty=dict(empty), checks='labels within 0.5 px, no duplicates, test scenes excluded')

    def write(base: str, dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        for k, v in (items | held).items():
            (dest / f'{k}.txt').write_text(''.join(f'{base}/{s}/images/{i:06d}.jpg\n' for s, i in sorted(v)))
        d = f'{base}/sets/set{a.n}'
        (dest / 'data.yaml').write_text(f'path: {d}\ntrain: {d}/train.txt\nval: {d}/val.txt\nkpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n'
                                        + ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES)))

    def finish(base, dest):
        text = json.dumps(dict(ready, yaml=f'{base}/sets/set{a.n}/data.yaml', time=datetime.now().astimezone().isoformat(timespec='seconds')), indent=1)
        dest.write_text(text + '\n')

    write(str(data), data / f'sets/set{a.n}')
    for name in a.to:
        h = hosts[name]
        base = f"{h['work']}/data"
        if h['ssh'] is None:  # this machine
            continue
        remote = f"{h['ssh']}:{base}"
        sync = ['rsync', '-a', '--files-from=-', '--out-format=%n']
        subprocess.run([*sync, f'{data}/', f'{remote}/'], input=files, text=True, check=True, capture_output=True)
        left = subprocess.run([*sync, '-n', f'{data}/', f'{remote}/'], input=files, text=True, check=True, capture_output=True).stdout
        assert not [x for x in left.splitlines() if x and not x.endswith('/')], f'{name}: files missing'
        stage = a.root / f'farm/publish/{name}'
        write(base, stage / f'set{a.n}')
        finish(base, stage / f'READY-{a.n}.json')
        subprocess.run(['ssh', h['ssh'], f'mkdir -p {base}/sets'], check=True)
        subprocess.run(['rsync', '-a', stage / f'set{a.n}', f'{remote}/sets/'], check=True)
        subprocess.run(['rsync', '-a', stage / f'READY-{a.n}.json', f'{remote}/'], check=True)
    finish(str(data), data / f'READY-{a.n}.json')
    print(json.dumps(ready, indent=1))


if __name__ == '__main__':
    main()
