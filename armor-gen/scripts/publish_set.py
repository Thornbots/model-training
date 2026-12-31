#!/usr/bin/env python3
"""Publish an immutable training set from the merged chunks to the training machines.

Writes data/sets/set<n>/{train,val,val-hard,val-objects,val-objects-bright}.txt and data.yaml (the last three only once complete, then fixed), checks for duplicate images,
confirms every file arrived, then writes data/READY-<n>.json there and here.
Images come from every --part, a farm root inside --root whose data is data/<part>/ (the first
look has no prefix). A later part replaces an earlier part's image of the same view.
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
from colour_check import verdicts

EXTRA_VAL = {'val_hard': 800, 'val_objects': 200, 'val_objects_bright': 60}  # rendered images of each complete extra validation split
MIN_SHARE = 0.09  # of the labelled panels, for each class in train and in val


def balance(items, classes, pinned):
    """Hold back images until every class has MIN_SHARE of the panels.

    Takes images with no scarce class in a fixed pseudo-random order. Never takes one
    from an earlier set, so sets only grow; held-back images can return in a later set.
    """
    total = Counter(n for t in items for n in classes[t])
    order = sorted((t for t in items if classes[t] and t not in pinned), key=lambda t: hashlib.sha256(repr(t).encode()).digest())
    held = set()
    while low := {n for n in NAMES if total[n] < MIN_SHARE * sum(total.values())}:
        t = next((t for t in order if t not in held and not low & set(classes[t])), None)
        if t is None:
            break  # the caller's check reports it
        held.add(t)
        total.subtract(classes[t])
    return held


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('n', type=int)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--hosts', type=Path, required=True)
    p.add_argument('--parts', nargs='+', default=['', 'b'], help="'' is the first look")
    p.add_argument('--to', nargs='+', required=True)
    a = p.parse_args()
    data = a.root / 'data'
    if a.hosts.resolve().parent != a.root.resolve():
        raise SystemExit('--hosts must be the hosts.json of --root, or the set lands in the wrong folder')
    if (data / f'READY-{a.n}.json').exists():
        raise SystemExit(f'set {a.n} is already published')
    hosts = json.loads(a.hosts.read_text())
    items = {'train': [], 'val': []} | {k: [] for k in EXTRA_VAL}
    held = {'test': [], 'gate': [], 'gate_hard': []}
    source = {}
    for part in a.parts:
        for line in (a.root / part / 'farm/done.jsonl').read_text().splitlines():
            r = json.loads(line)
            if hosts[r['host']].get('approved'):
                source.update({(r['split'], i): part for i in range(r['start'], r['end']) if i not in r.get('dropped', ())})
    for (s, i), part in source.items():
        (items if role(s, i) in items else held)[role(s, i)].append((f'{part}/{s}' if part else s, i))
    for k in EXTRA_VAL:
        got = sum(r['end'] - r['start'] for part in a.parts for r in map(json.loads, (a.root / part / 'farm/done.jsonl').read_text().splitlines()) if r['split'] == k)
        if got < EXTRA_VAL[k]:
            items[k] = []  # never publish a part: its first version stays fixed
    listed = [t for v in (*items.values(), *held.values()) for t in v]
    drop = verdicts(a.root, listed)
    dropped = Counter(f'{role(*t)}: {why}' for t in listed for why in drop[t])
    dropped.update(f'{role(*t)}: images' for t in listed if drop[t])
    for group in (items, held):
        for k in group:
            group[k] = [t for t in group[k] if not drop[t]]
    classes = {t: [NAMES[int(r.split()[0])] for r in (data / t[0] / 'labels' / f'{t[1]:06d}.txt').read_text().splitlines() if r.strip()]
               for v in items.values() for t in v}
    held_back, left_out = {}, {}
    for k, v in items.items():
        pinned = set()
        name = k.replace('_', '-')
        for old in data.glob(f'sets/set*/{name}.txt'):
            if (data / f"READY-{old.parent.name.removeprefix('set')}.json").exists():
                pinned |= {(str(Path(x).relative_to(data).parent.parent), int(Path(x).stem)) for x in old.read_text().split()}
        left_out[k] = len(pinned - set(v))  # replaced by a new look or failing a newer rule
        fixed = {q for q in pinned if (q[0].split('/')[0] if '/' in q[0] else '') in a.parts}
        if k in EXTRA_VAL or (k == 'val' and fixed and '' not in a.parts):
            # Once published in this look, a validation list never changes again.
            items[k] = sorted(fixed) or v
            held_back[k] = 0
            continue
        out = balance(v, classes, pinned)
        items[k] = [t for t in v if t not in out]
        held_back[k] = len(out)
    every = sorted(t for v in items.values() for t in v)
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
        for n in NAMES if k not in EXTRA_VAL else ():
            assert c[n] >= MIN_SHARE * sum(c.values()), f'{k}: {n} is only {c[n]} of {sum(c.values())} panels'
    files = '\n'.join(f'{s}/{d}/{i:06d}.{e}' for s, i in every for d, e in (('images', 'jpg'), ('labels', 'txt'), ('truth', 'json')))
    ready = dict(set=a.n, images={k: len(v) for k, v in items.items()},
                 per_split={k: dict(Counter(s for s, _ in v)) for k, v in items.items()},
                 plates={k: dict(sorted(c.items())) for k, c in plates.items()}, unlit_panels=dict(unlit), empty=dict(empty), dropped_for_colour=dict(dropped), held_back_for_class_balance=held_back, earlier_images_left_out=left_out, parts=a.parts, checks='labels within 0.5 px, LED hue on the JPEG, no duplicates, test scenes excluded')

    def write(base: str, dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        for k, v in (items | held).items():
            if not v and (k in EXTRA_VAL or k == 'gate_hard'):
                continue
            (dest / f"{k.replace('_', '-')}.txt").write_text(''.join(f'{base}/{s}/images/{i:06d}.jpg\n' for s, i in sorted(v)))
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
