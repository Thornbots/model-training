#!/usr/bin/env python3
"""Render from the tail of one split on a machine the hub cannot reach, upload each chunk
to the hub's inbox and merge it there. Stops at --until (HH:MM) or when <work>/STOP exists."""
import argparse
import json
import os
import shlex
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path


def now():
    return datetime.now().astimezone()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', required=True, help="this machine's name in hosts.json")
    p.add_argument('--config', type=Path, required=True, help='JSON with work, blender, python, sim, hdri, device, workers, threads, nice')
    p.add_argument('--hub', required=True)
    p.add_argument('--hub-root', required=True)
    p.add_argument('--push', default='')
    p.add_argument('--split', default='x_std')
    p.add_argument('--size', type=int, default=100)
    p.add_argument('--until', required=True)
    a = p.parse_args()
    h = json.loads(a.config.read_text())
    work = Path(h['work'])
    count = next(s['count'] for s in json.loads((work / 'build/manifest.json').read_text())['splits'] if s['name'] == a.split)
    end_at = now().replace(hour=int(a.until[:2]), minute=int(a.until[3:]), second=0)
    if end_at < now():
        end_at += timedelta(days=1)
    ledger = work / 'farm_remote.txt'
    done = set(map(int, ledger.read_text().split())) if ledger.exists() else set()
    todo = [s for s in range(count - a.size, -1, -a.size) if s not in done]
    lock, up, started, t0, n = threading.Lock(), threading.Lock(), now().isoformat(timespec='seconds'), time.time(), [0]

    def stop():
        return now() > end_at or (work / 'STOP').exists()

    def worker():
        fails = 0
        while not stop() and fails < 3:
            with lock:
                start = todo.pop(0)
            tag, t = f'{a.split}_{start:06d}', time.time()
            try:
                subprocess.run([h['python'], work / 'gen/scripts/render_chunk.py', '--work', work, '--split', a.split, '--start', str(start),
                                '--end', str(start + a.size), *(x for k in ('blender', 'python', 'sim', 'hdri', 'device', 'threads', 'nice')
                                                               for x in (f'--{k}', str(h[k])))], check=True, capture_output=True, text=True)
                dt = time.time() - t
                box = f'{a.hub_root}/farm/inbox/{tag}.{a.host}'
                with up:
                    subprocess.run(['ssh', '-n', a.hub, f'mkdir -p {box}'], check=True, capture_output=True, text=True)
                    subprocess.run(['rsync', '-a', f'{work}/chunks/{tag}/', f'{a.hub}:{box}/'], check=True, capture_output=True, text=True)
                    cmd = ['python3', f'{a.hub_root}/armor-gen-src/scripts/render_farm.py', '--root', a.hub_root, '--hosts', f'{a.hub_root}/hosts.json',
                           '--ingest', f'{tag}.{a.host}', '--seconds', f'{dt:.1f}', *(['--push', a.push] if a.push else [])]
                    subprocess.run(['ssh', '-n', a.hub, shlex.join(cmd)], check=True, capture_output=True, text=True)
                with lock:
                    n[0] += a.size
                    with open(ledger, 'a') as f:
                        f.write(f'{start}\n')
                print(now().isoformat(timespec='seconds'), tag, f'render {dt:.0f}s, total {time.time() - t:.0f}s', n[0], flush=True)
                subprocess.run(['rm', '-rf', work / 'chunks' / tag], check=True)
            except subprocess.CalledProcessError as e:
                fails += 1
                print('FAILED', tag, (e.stderr or '')[-400:], flush=True)
                with lock:
                    todo.insert(0, start)

    threads = [threading.Thread(target=worker) for _ in range(h['workers'])]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        left = max(0, (end_at - now()).total_seconds())
        s = dict(machine=a.host, role='render', stage='render', done=n[0], total=round(n[0] * (1 + left / max(1, time.time() - t0))) or 1,
                 unit='images', run='armor-v5', started=started, updated=now().isoformat(timespec='seconds'), note=f'{a.split} from the tail, uploads to {a.hub}')
        status = Path(h.get('status_dir', work))
        tmp = status / '.status.tmp'
        tmp.write_text(json.dumps(s))
        os.replace(tmp, status / 'status.json')
        time.sleep(30)


if __name__ == '__main__':
    main()
