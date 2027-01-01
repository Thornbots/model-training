#!/usr/bin/env python3
"""Spread armor-gen chunks over machines by SSH and merge the checked results here.

hosts.json maps a machine name to {ssh (null = this machine), work, blender, python,
sim, hdri, device, workers, threads, nice, enabled} and optionally status_dir and timeout. It is re-read while running, so
machines can join, stop or change worker count. Splits are interleaved: the first
chunks cover every training split in proportion plus some val, then some gate; the
open-ended x_* splits follow, and gate and test scenes are never pushed.
Every chunk passes `armor-gen check` before it is merged and pushed to the --push
machines. Train and val images go to <root>/data, test and gate images to <root>/held. Resumable: merged chunks are listed in <root>/farm/done.jsonl.
An image whose only fault is a close view from above is dropped; its chunk stays. A chunk that
fails twice is set aside in <root>/farm/failed.jsonl and not retried.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

from armor_sets import BASE_TRAIN as TRAIN, role, trainable

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def chunk_order(splits, size, first_train, first_val, first_gate):
    """Chunks as (split, start, end), each split spread evenly over its part of the queue."""
    per = {s['name']: [(s['name'], i, min(i + size, s['count'])) for i in range(0, s['count'], size)] for s in splits}

    def interleave(groups):
        keyed = [((i + 0.5) / len(g), k, c) for k, g in enumerate(groups) for i, c in enumerate(g)]
        return [c for _, _, c in sorted(keyed)]

    train = interleave([per[n] for n in TRAIN])
    n = first_train // size
    v, g = first_val // size, first_gate // size
    head = interleave([train[:n], per['val'][:v]]) + per['gate'][:g]
    # Everything needed for validation and the gate lands within the next ~10,000 images.
    left = interleave([per[k] for k in per if k.startswith('x_')])
    more = train[n:]
    k = min(len(left), len(more))
    mixed = interleave([more, left[:k]])
    evals = interleave([per['val'][v:], per['gate'][g:]])
    tests = per.get('val_hard', []) + per.get('gate_hard', []) + per.get('val_objects', []) + per.get('val_objects_bright', [])
    cut = min(len(mixed), 10000 // size - len(evals))
    return head + interleave([mixed[:cut], evals]) + mixed[cut:] + left[k:] + tests


FIRST = ('val_objects', 'x_objects', 'val_objects_bright', 'x_objects_bright', 'x_fours')  # small splits rendered before anything else
CATCH_UP = 0.8  # x_match_hard's share of new chunks while it is below its overall share


def weave_hard(pending, share, done=()):
    """Put the match-hard test sets early and bring x_match_hard to `share` of all training chunks."""
    first = [c for n in FIRST for c in pending if c[0] == n]
    pending = [c for c in pending if c[0] not in FIRST]
    train = [c for c in done if role(c[0], c[1]) in ('train', 'test')]
    n_hard, n_train = sum(c[0] == 'x_match_hard' for c in train), len(train)
    hard = [c for c in pending if c[0] == 'x_match_hard']
    tests = [c for c in pending if c[0] in ('val_hard', 'gate_hard')]
    tests = [c for pair in zip_longest(*([c for c in tests if c[0] == n] for n in ('val_hard', 'gate_hard'))) for c in pair if c]
    rest = [c for c in pending if c not in set(hard) | set(tests)]
    out, credit = [], 0.0
    for c in rest:
        out.append(c)
        if role(c[0], c[1]) in ('train', 'test'):
            n_train += 1
            rate = CATCH_UP if n_hard < share * n_train else share
            credit += rate / (1 - rate)
        if tests:
            out.append(tests.pop(0))
        while credit >= 1 and hard:
            out.append(hard.pop(0))
            credit, n_hard, n_train = credit - 1, n_hard + 1, n_train + 1
    return first + out + tests + hard


MAX_FAILURES, PAUSE_S = 4, 300  # failures in a row before a machine rests, and for how long
MAX_TRIES = 2  # failures of one chunk, on any machines, before it is set aside
MAX_DROP = 0.1  # share of a chunk that may be dropped as close views
SET_ASIDE = 3  # exit code of --ingest for a chunk with bad content


class BadContent(RuntimeError):
    """The rendered chunk is wrong; the machine is not to blame."""


def lost_connection(e):
    """ssh exits with 255, rsync with 10, 12, 30, 35 or 255, when the link fails."""
    return isinstance(e, subprocess.CalledProcessError) and (e.returncode == 255 or e.cmd[0] == 'rsync' and e.returncode in (10, 12, 30, 35))


def check_chunk(command, stage):
    """Run the label check, dropping close views from above. Returns the dropped indices."""
    dropped, n = [], len(list((stage / 'truth').glob('*.json')))
    while True:
        r = subprocess.run([*command, stage], capture_output=True, text=True)
        if not r.returncode:
            return dropped
        image = re.search(r'truth/(\d+)\.json', r.stderr)
        if not image or 'close view from above' not in r.stderr:
            raise BadContent(f'label check: {r.stderr[-600:]}')
        dropped.append(int(image[1]))
        if len(dropped) > MAX_DROP * n:
            raise BadContent(f'more than {MAX_DROP:.0%} close views from above: {dropped}')
        for sub, ext in (('images', 'jpg'), ('labels', 'txt'), ('truth', 'json')):
            (stage / sub / f'{image[1]}.{ext}').unlink()


class Farm:
    def __init__(self, a):
        self.a, self.root = a, a.root
        # The checker loads the config but uses none of its tool or asset paths.
        for var in ('ARMOR_SIM', 'ARMOR_HDRI', 'BLENDER', 'ARMOR_PYTHON', 'ARMOR_OUT'):
            os.environ.setdefault(var, '/nonexistent' if var != 'ARMOR_OUT' else str(a.root / 'farm/checker-out'))
        self.lock = threading.Lock()
        self.push_locks = defaultdict(threading.Lock)
        (self.root / 'farm').mkdir(parents=True, exist_ok=True)
        self.done_file = self.root / 'farm/done.jsonl'
        self.done = {}
        if self.done_file.exists():
            for line in self.done_file.read_text().splitlines():
                r = json.loads(line)
                self.done[r['split'], r['start']] = r
        manifest = json.loads((self.root / 'build/manifest.json').read_text())
        self.all = chunk_order(manifest['splits'], a.chunk, a.first_train, a.first_val, a.first_gate)
        self.failed_file = self.root / 'farm/failed.jsonl'
        self.tries = defaultdict(int)  # chunk -> failures, on any machine
        if self.failed_file.exists():
            for line in self.failed_file.read_text().splitlines():
                r = json.loads(line)
                self.tries[r['split'], r['start']] += 1
        self.pending = weave_hard([c for c in self.all if c[:2] not in self.done and not self.aside(c)], a.hard_share, self.done)
        self.running = {}  # chunk -> [(host, start time)]
        self.fail = defaultdict(int)  # failures in a row
        self.resume = {}  # machine -> when it may work again
        self.threads = defaultdict(list)
        self.started, self.t0 = now(), time.time()

    def hosts(self):
        return json.loads(self.a.hosts.read_text())

    def log(self, *m):
        print(now(), *m, flush=True)

    def sh(self, h, cmd, **kw):
        argv = ['bash', '-c', cmd] if h['ssh'] is None else ['ssh', '-o', 'ServerAliveInterval=20', '-o', 'BatchMode=yes', h['ssh'], cmd]
        return subprocess.run(argv, check=True, capture_output=True, text=True, **kw)

    def failed(self, name):
        self.fail[name] += 1
        if self.fail[name] >= MAX_FAILURES:
            self.resume[name], self.fail[name] = time.time() + PAUSE_S, 0
            self.log('PAUSED', name, f'{MAX_FAILURES} failures in a row, trying again in {PAUSE_S} s')

    def aside(self, c):
        return self.tries.get(c[:2], 0) >= MAX_TRIES

    def record_failure(self, name, c, e):
        """Count a failure against the chunk (unless the link broke) and against the machine (unless the content is bad)."""
        text = str(getattr(e, 'stderr', '') or e)[-600:]
        self.log('FAILED', name, c, text)
        if not lost_connection(e):
            with self.lock:
                self.tries[c[:2]] += 1
                with open(self.failed_file, 'a') as f:
                    f.write(json.dumps(dict(split=c[0], start=c[1], end=c[2], host=name, content=isinstance(e, BadContent), error=text, at=now())) + '\n')
            if self.aside(c):
                self.log('SET ASIDE', c)
        if not isinstance(e, BadContent):
            self.failed(name)

    def resting(self, name):
        return time.time() < self.resume.get(name, 0)

    def take(self, name):
        with self.lock:
            if self.pending:
                c = self.pending.pop(0)
            else:  # duplicate the longest-running chunk of another machine
                old = sorted((v[0][1], c) for c, v in self.running.items() if len(v) == 1 and v[0][0] != name and not self.aside(c))
                if not old or time.time() - old[0][0] < 90:
                    return None
                c = old[0][1]
            self.running.setdefault(c, []).append((name, time.time()))
            return c

    def merge(self, name, h, c, dt):
        split, start, end = c
        tag = f'{split}_{start:06d}'
        stage = self.root / 'farm/incoming' / f'{tag}.{name}'
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True)
        src = f"{h['work']}/chunks/{tag}/"
        subprocess.run(['rsync', '-a', src if h['ssh'] is None else f"{h['ssh']}:{src}", f'{stage}/'], check=True, capture_output=True)
        self.absorb(name, c, dt, stage)

    def absorb(self, name, c, dt, stage):
        """Check a fetched chunk, move it into data/ or held/, record it and push it."""
        split, start, end = c
        tag = f'{split}_{start:06d}'
        dropped = check_chunk([self.a.checker, '--config', self.a.config, 'check'], stage)
        if dropped:
            self.log('DROPPED close views from above', tag, dropped)
        with self.lock:
            if c[:2] in self.done:
                shutil.rmtree(stage)
                return
            for sub in ('images', 'labels', 'truth'):
                for f in (stage / sub).iterdir():
                    d = self.root / ('data' if trainable(split, int(f.stem)) else 'held') / split / sub
                    d.mkdir(parents=True, exist_ok=True)
                    f.rename(d / f.name)
            shutil.rmtree(stage)
            rec = dict(split=split, start=start, end=end, host=name, seconds=round(dt, 1), at=now(), **({'dropped': dropped} if dropped else {}))
            self.done[c[:2]] = rec
            with open(self.done_file, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        with_labels = [i for i in range(start, end) if i not in dropped and trainable(split, i)]
        for target in self.a.push if with_labels else ():
            t = self.hosts()[target]
            with self.push_locks[target]:
                try:
                    lst = '\n'.join(f'{split}/{s}/{i:06d}.{e}' for i in with_labels
                                    for s, e in (('images', 'jpg'), ('labels', 'txt'), ('truth', 'json')))
                    subprocess.run(['rsync', '-a', '--files-from=-', f'{self.root}/data/', f"{t['ssh']}:{t['work']}/data/"],
                                   input=lst, text=True, check=True, capture_output=True)
                except subprocess.CalledProcessError as e:
                    self.log('push failed', target, tag, e.stderr[-200:])

    def worker(self, name, k):
        while True:
            h = self.hosts().get(name, {})
            if not h.get('enabled') or k >= h['workers'] or self.resting(name) or self.complete():
                return
            c = self.take(name)
            if c is None:
                time.sleep(5)
                continue
            t0 = time.time()
            try:
                args = [h['python'], f"{h['work']}/gen/scripts/render_chunk.py", '--work', h['work'], '--split', c[0], '--start', str(c[1]),
                        '--end', str(c[2])]
                for key in ('blender', 'python', 'sim', 'hdri', 'device', 'threads', 'nice'):
                    args += [f'--{key}', str(h[key])]
                if 'timeout' in h:
                    args += ['--timeout', str(h['timeout'])]
                if shutil.disk_usage(self.root).free < 11e9:
                    self.log('STOP: under 11 GB free here')
                    self.resume[name] = float('inf')
                self.sh(h, ' '.join(map(shlex.quote, args)), timeout=6000)
                self.merge(name, h, c, time.time() - t0)
                self.sh(h, shlex.join(['rm', '-rf', f"{h['work']}/chunks/{c[0]}_{c[1]:06d}"]))
                self.fail[name] = 0
                self.log(name, c[0], c[1], f'{time.time() - t0:.0f}s', f'{self.images()}/{self.a.target}')
            except Exception as e:
                self.record_failure(name, c, e)
                with self.lock:
                    if c[:2] not in self.done and c not in self.pending and not self.aside(c):
                        self.pending.insert(8, c)  # after other work, so a second try is not immediate
            finally:
                with self.lock:
                    left = [r for r in self.running.get(c, []) if r[0] != name]
                    self.running[c] = left
                    if not left:
                        self.running.pop(c)

    def images(self, host=None):
        return sum(r['end'] - r['start'] - len(r.get('dropped', ())) for r in list(self.done.values()) if host in (None, r['host']))

    def complete(self):
        return all(c[:2] in self.done or self.aside(c) for c in self.all)

    def status(self):
        total = self.a.target
        hosts = {n: h for n, h in self.hosts().items() if h.get('enabled')}
        recent = defaultdict(float)
        window = max(60.0, min(900.0, time.time() - self.t0))
        for r in list(self.done.values()):
            if r['host'] in hosts and time.time() - datetime.fromisoformat(r['at']).timestamp() < window:
                recent[r['host']] += (r['end'] - r['start']) / window
        rate = sum(recent.values())
        for n, h in hosts.items():
            mine = self.images(n)
            share = max(0, total - self.images()) * recent[n] / rate if rate else 0
            s = dict(machine=n, role='render', stage='render', done=mine, total=round(mine + share), unit='images', run='armor-v5',
                     started=self.started, updated=now(), note=f'all machines {self.images()}/{total}, {recent[n]:.2f} img/s here'
                     + ('; resting after failures' if self.resting(n) else ''))
            text = shlex.quote(json.dumps(s))
            try:
                self.sh(h, f"cd {h.get('status_dir', h['work'])} && echo {text} > .status.tmp && mv .status.tmp status.json", timeout=20)
            except Exception as e:
                self.log('status failed', n, str(e)[-150:])
        self.log(f'progress {self.images()}/{total}, {rate:.2f} img/s')

    def run(self):
        while not self.complete():
            for name, h in self.hosts().items():
                self.threads[name] = [t for t in self.threads[name] if t.is_alive()]
                live = {t.name for t in self.threads[name]}
                for k in range(h['workers'] if h.get('enabled') and not self.resting(name) else 0):
                    if f'{name}-{k}' not in live:
                        t = threading.Thread(target=self.worker, args=(name, k), name=f'{name}-{k}', daemon=True)
                        self.threads[name].append(t)
                        t.start()
            try:
                self.status()
            except Exception as e:  # reporting must never stop rendering
                self.log('status error', repr(e))
            time.sleep(30)
        self.status()
        self.log('COMPLETE')


def ingest(a):
    """Merge one chunk uploaded by a machine this one cannot reach: <root>/farm/inbox/<split>_<start>.<host>."""
    farm = Farm(a)
    tag, host = a.ingest.rsplit('.', 1)
    split, start = tag.rsplit('_', 1)
    c = next(c for c in farm.all if c[:2] == (split, int(start)))
    try:
        farm.absorb(host, c, a.seconds, farm.root / 'farm/inbox' / a.ingest)
    except BadContent as e:
        # The same scene renders the same way again, so the sender goes on with other work.
        farm.record_failure(host, c, e)
        return SET_ASIDE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--hosts', type=Path, required=True)
    p.add_argument('--checker', default=str(HERE.parent / 'target/release/armor-gen'))
    p.add_argument('--config', default=str(HERE.parent / 'config/armor-v5-led.toml'))
    p.add_argument('--push', nargs='*', default=[], help='machines that get a copy of data/')
    p.add_argument('--chunk', type=int, default=100)
    p.add_argument('--target', type=int, default=34500, help='image milestone shown as the total')
    p.add_argument('--first-train', type=int, default=3000)
    p.add_argument('--first-val', type=int, default=900)
    p.add_argument('--first-gate', type=int, default=200)
    p.add_argument('--hard-share', type=float, default=0.4, help='share of x_match_hard among new training images')
    p.add_argument('--ingest', help='merge one uploaded chunk and exit')
    p.add_argument('--seconds', type=float, default=1.0, help='with --ingest: its render time')
    a = p.parse_args()
    if a.ingest:
        return ingest(a)
    else:
        Farm(a).run()


if __name__ == '__main__':
    sys.exit(main())
