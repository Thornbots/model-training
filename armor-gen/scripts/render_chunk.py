#!/usr/bin/env python3
"""Render one chunk on this machine: Blender, sensor noise, then an atomic rename.

Output: <work>/chunks/<split>_<start>/{images,labels,truth}. Standard library only.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path


def gpu_env(device: str) -> dict:
    """AMD's RDNA2 copy engine can corrupt or hang when its queue is paused mid-copy, so copy with shaders instead.

    https://github.com/ROCm/rocm-systems/issues/16406. Set HSA_ENABLE_SDMA yourself to override this.
    """
    return {**({'HSA_ENABLE_SDMA': '0'} if device == 'HIP' else {}), **os.environ}


def run_group(argv, timeout: float, **kw) -> None:
    """subprocess.run(check=True), but every way out also kills what the command started (--blender may be a wrapper)."""
    with subprocess.Popen(argv, start_new_session=True, **kw) as p:
        try:
            code = p.wait(timeout)
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):  # already gone; macOS reports zombies as EPERM
                pass
    if code:
        raise subprocess.CalledProcessError(code, argv)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True, help='holds gen/, build/ and chunks/')
    p.add_argument('--split', required=True)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--end', type=int, required=True)
    p.add_argument('--blender', required=True)
    p.add_argument('--python', required=True, help='Python with OpenCV, for the sensor noise')
    p.add_argument('--sim', required=True)
    p.add_argument('--hdri', required=True)
    p.add_argument('--device', required=True)
    p.add_argument('--threads', type=int, default=3)
    p.add_argument('--nice', type=int, default=0)
    p.add_argument('--min-free-gb', type=float, default=11.0)
    p.add_argument('--timeout', type=float, default=5400, help='seconds before a stuck Blender is killed')
    a = p.parse_args()
    for s in (signal.SIGTERM, signal.SIGHUP):  # Blender has its own process group, so stop it from here
        signal.signal(s, lambda n, _: sys.exit(128 + n))
    if a.nice:
        os.nice(a.nice)
    manifest = json.loads((a.work / 'build/manifest.json').read_text())
    split = next(s for s in manifest['splits'] if s['name'] == a.split)
    name = f'{a.split}_{a.start:06d}'
    final, tmp = a.work / 'chunks' / name, a.work / 'chunks' / f'{name}.{os.getpid()}.tmp'
    if final.is_dir():
        return
    if shutil.disk_usage(a.work).free < a.min_free_gb * 1e9:
        raise SystemExit(f'under {a.min_free_gb:g} GB free')
    tmp.mkdir(parents=True)
    logs = a.work / 'logs'
    logs.mkdir(exist_ok=True)
    with open(logs / f'render_{name}.log', 'w') as log:
        run_group(
            [a.blender, '-b', '-t', str(a.threads), '--python-exit-code', '1', '-P', a.work / 'gen/blender/render_armor.py', '--',
             '--manifest', a.work / 'build/manifest.json', '--split', a.split, '--start-index', str(a.start),
             '--end-index', str(a.end), '--out', tmp, '--device', a.device, '--sim', a.sim, '--hdri', a.hdri],
            stdout=log, stderr=log, timeout=a.timeout, env=gpu_env(a.device))
        subprocess.run([a.python, a.work / 'gen/scripts/sensor_noise.py', tmp, '--seed', str(split['seed']), '--workers', '2',
                        *manifest['render'].get('noise_args', []), *manifest['profiles'][split['profile']].get('noise_args', [])], stdout=log, stderr=log, check=True)
    text = (logs / f'render_{name}.log').read_text()
    if a.device != 'CPU' and f'backend={a.device}' not in text:
        raise SystemExit(f'{name}: Cycles fell back to the CPU')
    for sub, ext in (('images', 'jpg'), ('labels', 'txt'), ('truth', 'json')):
        n = len(list((tmp / sub).glob(f'*.{ext}')))
        if n != a.end - a.start:
            raise SystemExit(f'{name}: {n} {sub}, expected {a.end - a.start}')
    if final.is_dir():  # another worker finished it first
        shutil.rmtree(tmp)
    else:
        tmp.rename(final)


if __name__ == '__main__':
    main()
