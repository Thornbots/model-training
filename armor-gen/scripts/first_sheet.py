"""Contact sheets of the first images one machine rendered: <out>/first_<host>_{crops,full}.jpg."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('host')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=24)
    a = p.parse_args()
    a.root = a.root.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    r = next(r for r in map(json.loads, (a.root / 'farm/done.jsonl').read_text().splitlines()) if r['host'] == a.host)
    with tempfile.TemporaryDirectory() as t:
        for sub, ext in (('images', 'jpg'), ('labels', 'txt')):
            (Path(t) / sub).mkdir()
            for i in range(r['start'] + 4, r['start'] + 4 + a.count):
                src = next(q for q in (a.root / d / r['split'] / sub / f'{i:06d}.{ext}' for d in ('data', 'held')) if q.exists())
                os.symlink(src, Path(t) / sub / src.name)
        subprocess.run([sys.executable, HERE / 'panel_crops.py', t, a.out / f'first_{a.host}_crops.jpg', '--count', '24', '--tile', '200'], check=True)
        subprocess.run([sys.executable, HERE / 'overlay.py', t, a.out / f'first_{a.host}_full.jpg', '--count', str(a.count), '--cols', '6'], check=True)
    print(a.host, r)


if __name__ == '__main__':
    main()
