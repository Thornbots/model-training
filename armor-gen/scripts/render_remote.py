#!/usr/bin/env python3
"""Render from the tail of the given splits on a machine the hub cannot reach, upload each chunk
to the hub's inbox and merge it there. The local copy goes only after every file's checksum matches
on the hub. Stops at --until (HH:MM), below --min-free-gb, or when <work>/STOP exists."""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

SET_ASIDE = 3  # render_farm.py --ingest: bad content, do not retry


def now():
    return datetime.now().astimezone()


def tidy_shaders(folder: Path, idle_s: float = 1200) -> int:
    """Remove compiled-shader folders (gpuarchiver-*) directly in `folder` that nothing touched for idle_s.

    Blender on macOS adds about 100 a minute here and never removes them. Nothing else is touched."""
    n = 0
    for d in folder.glob('gpuarchiver-*') if folder.is_dir() else ():
        try:
            if d.is_symlink() or not d.is_dir():
                continue
            stats = [p.stat() for p in (d, *d.rglob('*'))]
            if time.time() - max(max(x.st_mtime, x.st_atime) for x in stats) > idle_s:
                shutil.rmtree(d)
                n += 1
        except FileNotFoundError:  # another worker removed it first
            pass
    return n


def shader_folder() -> Path | None:
    if sys.platform != 'darwin':
        return None
    cache = subprocess.run(['getconf', 'DARWIN_USER_CACHE_DIR'], check=True, capture_output=True, text=True).stdout.strip()
    return Path(cache) / 'org.blenderfoundation.blender/com.apple.gpuarchiver'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', required=True, help="this machine's name in hosts.json")
    p.add_argument('--config', type=Path, required=True, help='JSON with work, blender, python, sim, hdri, device, workers, threads, nice')
    p.add_argument('--hub', required=True)
    p.add_argument('--hub-root', required=True)
    p.add_argument('--push', default='')
    p.add_argument('--split', nargs='+', default=['x_std=0.6', 'x_match_hard=0.4'], metavar='NAME=SHARE')
    p.add_argument('--size', type=int, default=100)
    p.add_argument('--until', required=True)
    p.add_argument('--min-free-gb', type=float, default=11.0)
    a = p.parse_args()
    h = json.loads(a.config.read_text())
    work = Path(h['work'])
    counts = {s['name']: s['count'] for s in json.loads((work / 'build/manifest.json').read_text())['splits']}
    shares = {n: float(x) for n, x in (v.split('=') for v in a.split)}
    end_at = now().replace(hour=int(a.until[:2]), minute=int(a.until[3:]), second=0)
    if end_at < now():
        end_at += timedelta(days=1)
    ledger = work / 'farm_remote.txt'
    # Ledger lines are "split start"; older ones hold only the start of an x_std chunk.
    done = {tuple((['x_std'] + x.split())[-2:]) for x in ledger.read_text().splitlines()} if ledger.exists() else set()
    left = {n: [s for s in range(counts[n] - a.size, -1, -a.size) if (n, str(s)) not in done] for n in shares}
    used = dict.fromkeys(shares, 0)
    shaders, tidying = shader_folder(), threading.Lock()
    lock, up, started, t0, n = threading.Lock(), threading.Lock(), now().isoformat(timespec='seconds'), time.time(), [0]

    def stop():
        free = shutil.disk_usage(work).free / 1e9
        if free < a.min_free_gb:
            print(now().isoformat(timespec='seconds'), f'STOP: {free:.1f} GB free', flush=True)
            return True
        return now() > end_at or (work / 'STOP').exists()

    def worker():
        fails = 0
        while not stop() and fails < 3:
            with lock:
                split = min(shares, key=lambda n: (used[n] + 1) / shares[n])
                start = left[split].pop(0)
                used[split] += 1
            tag, t = f'{split}_{start:06d}', time.time()
            try:
                subprocess.run([h['python'], work / 'gen/scripts/render_chunk.py', '--work', work, '--split', split, '--start', str(start),
                                '--end', str(start + a.size), '--min-free-gb', str(a.min_free_gb), *(x for k in ('blender', 'python', 'sim', 'hdri', 'device', 'threads', 'nice', 'timeout') if k in h
                                                               for x in (f'--{k}', str(h[k])))], check=True, capture_output=True, text=True)
                dt = time.time() - t
                box = f'{a.hub_root}/farm/inbox/{tag}.{a.host}'
                with up:
                    subprocess.run(['ssh', '-n', a.hub, f'mkdir -p {box}'], check=True, capture_output=True, text=True)
                    subprocess.run(['rsync', '-a', f'{work}/chunks/{tag}/', f'{a.hub}:{box}/'], check=True, capture_output=True, text=True)
                    differ = subprocess.run(['rsync', '-anc', '--out-format=%n', f'{work}/chunks/{tag}/', f'{a.hub}:{box}/'], check=True, capture_output=True, text=True).stdout
                    if any(x and not x.endswith('/') for x in differ.splitlines()):
                        raise subprocess.CalledProcessError(1, 'checksum', stderr=f'{tag}: checksums differ on the hub')
                    cmd = ['python3', f'{a.hub_root}/armor-gen-src/scripts/render_farm.py', '--root', a.hub_root, '--hosts', f'{a.hub_root}/hosts.json',
                           '--ingest', f'{tag}.{a.host}', '--seconds', f'{dt:.1f}', *(['--push', a.push] if a.push else [])]
                    r = subprocess.run(['ssh', '-n', a.hub, shlex.join(cmd)], capture_output=True, text=True)
                    if r.returncode == SET_ASIDE:
                        print('SET ASIDE', tag, r.stdout[-600:], flush=True)
                    else:
                        r.check_returncode()
                fails = 0
                with lock:
                    n[0] += a.size * (r.returncode == 0)
                    with open(ledger, 'a') as f:
                        f.write(f'{split} {start}\n')
                print(now().isoformat(timespec='seconds'), tag, f'render {dt:.0f}s, total {time.time() - t:.0f}s', n[0], flush=True)
                subprocess.run(['rm', '-rf', work / 'chunks' / tag], check=True)
                if shaders and tidying.acquire(blocking=False):
                    try:
                        print('removed', tidy_shaders(shaders), 'idle shader folders,', f'{shutil.disk_usage(work).free / 1e9:.0f} GB free', flush=True)
                    finally:
                        tidying.release()
            except subprocess.CalledProcessError as e:
                fails += 1
                print('FAILED', tag, (e.stderr or '')[-400:], flush=True)
                with lock:
                    left[split].insert(0, start)

    threads = [threading.Thread(target=worker) for _ in range(h['workers'])]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        seconds = max(0, (end_at - now()).total_seconds())
        s = dict(machine=a.host, role='render', stage='render', done=n[0], total=round(n[0] * (1 + seconds / max(1, time.time() - t0))) or 1,
                 unit='images', run='armor-v5', started=started, updated=now().isoformat(timespec='seconds'), note=f'{" and ".join(shares)} from the tail, uploads to {a.hub}')
        status = Path(h.get('status_dir', work))
        tmp = status / '.status.tmp'
        tmp.write_text(json.dumps(s))
        os.replace(tmp, status / 'status.json')
        time.sleep(30)


if __name__ == '__main__':
    main()
