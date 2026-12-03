"""Chunked Blender v8 renderer (METAL / OPTIX) with zero-blank labelling, tight bounds, faint LEDs, and noise/checks."""
import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def run_chunk(cmd, chunk_idx, start_idx, end_idx, log_dir: Path):
    t0 = time.monotonic()
    log_path = log_dir / f'chunk_{start_idx:06d}_{end_idx:06d}.log'
    with open(log_path, 'w') as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        tail = log_path.read_text()[-2000:] if log_path.exists() else ''
        raise RuntimeError(f'Chunk {start_idx}..{end_idx} failed (rc={proc.returncode}):\n{tail}')
    return chunk_idx, start_idx, end_idx, dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--count', required=True, type=int)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--hdri', required=True, type=Path)
    p.add_argument('--assets', required=True, type=Path)
    p.add_argument('--sim', required=True, type=Path)
    p.add_argument('--heldout', action='store_true')
    p.add_argument('--hard', action='store_true')
    p.add_argument('--off-panels', action='store_true')
    p.add_argument('--faces', default='mixed', choices=['sticker', 'mixed', 'matrix'])
    p.add_argument('--chunk-size', type=int, default=200)
    p.add_argument('--workers', type=int, default=2, choices=[1, 2, 3, 4, 5, 6, 8])
    p.add_argument('--threads-per-worker', type=int, default=0, help='Blender Cycles CPU threads per worker (0=auto split across cores)')
    p.add_argument('--device', default='METAL', choices=['METAL', 'OPTIX', 'CUDA', 'CPU'])
    p.add_argument('--apply-noise', action='store_true')
    p.add_argument('--blender', required=True, type=str)
    p.add_argument('--python', required=True, type=str)
    a = p.parse_args()

    here = Path(__file__).resolve().parent
    render_py = here / 'render_v8.py'
    noise_py = here / 'sensor_noise_v8.py'
    check_py = here / 'check_labels_v8.py'
    stats_py = here / 'dataset_stats_v8.py'
    cpus = os.cpu_count() or 8
    per_worker_threads = a.threads_per_worker or max(2, (cpus - 2) // a.workers)
    print(f'[render_split_v8] Blender -t {per_worker_threads}/worker, workers={a.workers}, device={a.device}')

    a.output.mkdir(parents=True, exist_ok=True)
    log_dir = a.output / 'render_logs'
    log_dir.mkdir(exist_ok=True)

    chunks = []
    for i, start in enumerate(range(0, a.count, a.chunk_size)):
        end = min(a.count, start + a.chunk_size)
        done = all(
            (a.output / 'images' / f'{idx:06d}.jpg').exists()
            and (a.output / 'labels' / f'{idx:06d}.txt').exists()
            and (a.output / 'truth' / f'{idx:06d}.json').exists()
            for idx in range(start, end)
        )
        if done:
            print(f'[render_split_v8] Skipping complete chunk {start}..{end}')
            continue
        cmd = [
            a.blender, '-b', '-t', str(per_worker_threads), '--python-exit-code', '1', '-P', str(render_py), '--',
            '--assets', str(a.assets),
            '--sim', str(a.sim),
            '--hdri', str(a.hdri),
            '--output', str(a.output),
            '--count', str(a.count),
            '--seed', str(a.seed),
            '--faces', a.faces,
            '--start-index', str(start),
            '--end-index', str(end),
            '--device', a.device,
        ]
        if a.heldout:
            cmd.append('--heldout')
        if a.hard:
            cmd.append('--hard')
        if a.off_panels:
            cmd.append('--off-panels')
        chunks.append((i, start, end, cmd))

    t0 = time.monotonic()
    if chunks:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = [pool.submit(run_chunk, cmd, i, s, e, log_dir) for i, s, e, cmd in chunks]
            for fut in as_completed(futs):
                i, s, e, dt = fut.result()
                print(f'[render_split_v8] Done chunk {s}..{e} in {dt:.1f}s ({dt / max(1, e - s):.2f}s/img)')
    print(f'[render_split_v8] Rendered chunks in {time.monotonic() - t0:.1f}s total.')

    subprocess.run([a.python, str(check_py), str(a.output)], check=True)

    noise_marker = a.output / '.noise_applied'
    if a.apply_noise:
        if noise_marker.exists():
            print('[render_split_v8] Sensor noise already applied, skipping.')
        else:
            tn0 = time.monotonic()
            subprocess.run([a.python, str(noise_py), str(a.output), '--seed', str(a.seed)], check=True)
            noise_marker.write_text(f'seed={a.seed}\n')
            subprocess.run([a.python, str(check_py), str(a.output)], check=True)
            print(f'[render_split_v8] Applied noise + re-verified labels in {time.monotonic() - tn0:.1f}s')

    subprocess.run([a.python, str(stats_py), str(a.output)], check=True)


if __name__ == '__main__':
    main()
