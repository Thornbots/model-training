#!/usr/bin/env python3
"""Train yolo26s-pose on the LED armor panels (v5) in stages: <run>-stage1, <run>-stage2, ...

Each stage starts from given weights with its own schedule, saves every epoch, keeps
status.json current and appends a val report (recall by distance and angle, per-class accuracy,
colour swaps, keypoint error) to runs/<name>/report.jsonl. Recipes A and B are described in RECIPES.
"""
import argparse
import datetime as dt
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(var, '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import albumentations as A
import cv2
import torch
from ultralytics import YOLO
from ultralytics.data.augment import RandomPerspective
from ultralytics.data.dataset import YOLODataset

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / 'synthetic-v8')]
from aug_v9 import ArmorDomainTransformV9, ArmorPoseTrainerV9, _patch_black_padding  # noqa: E402
from val_report import ValReport  # noqa: E402

CANVAS_WH = (960, 544)

# Light comes from the dots themselves, so nothing here inverts, washes out or paints over a panel.
# Hue is OpenCV-scaled: 0.012 is about +-4 degrees, which keeps red red and blue blue.
COMMON = dict(degrees=5.0, translate=0.16, fliplr=0.0, flipud=0.0, erasing=0.0, hsv_h=0.012, hsv_s=0.4, hsv_v=0.4,
              box=7.5, kobj=1.0, optimizer='AdamW', nbs=32, warmup_epochs=1.0, warmup_bias_lr=0.01)
RECIPES = {
    # A: does old-armor knowledge plus strong camera augmentation carry over? Stock keypoint loss.
    'A': dict(args=dict(lr0=5e-4, mosaic=0.6, scale=0.45, shear=2.0, perspective=0.0003, cls=0.5, pose=12.0),
              domain=dict(p_vstretch=0.10, vstretch_range=(0.75, 0.92), p_hstretch=0.05, p_hud=0.0, p_panel_degrade=0.0,
                          p_blur=0.08, p_down=0.06, p_haze=0.06, p_dark=0.10, p_bright_overexp=0.15, p_vignette=0.10,
                          p_speckle=0.04),
              albu=lambda: [A.MotionBlur(blur_limit=(3, 5), p=0.12), A.GaussianBlur(blur_limit=(3, 3), p=0.08),
                            A.ISONoise(color_shift=(0.01, 0.03), intensity=(0.08, 0.25), p=0.15),
                            A.GaussNoise(std_range=(0.01, 0.03), p=0.15),
                            A.RandomBrightnessContrast(brightness_limit=(-0.35, 0.30), contrast_limit=(-0.25, 0.25), p=0.4)],
              oks_sigma=None),
    # B: trust the renderer. No old-armor weights, light augmentation, more weight on the class,
    # and a tighter keypoint loss (OKS sigma 0.10, stock 0.25 barely penalises an error of a few pixels).
    'B': dict(args=dict(lr0=1e-3, mosaic=0.5, scale=0.30, shear=0.0, perspective=0.0, cls=1.0, pose=12.0),
              domain=dict(p_vstretch=0.0, p_hstretch=0.0, p_hud=0.0, p_panel_degrade=0.0, p_blur=0.03, p_down=0.03,
                          p_haze=0.03, p_dark=0.05, p_bright_overexp=0.06, p_vignette=0.05, p_speckle=0.0),
              albu=lambda: [A.GaussNoise(std_range=(0.01, 0.03), p=0.10),
                            A.RandomBrightnessContrast(brightness_limit=(-0.25, 0.25), contrast_limit=(-0.2, 0.2), p=0.3)],
              oks_sigma=0.10),
}


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


class Status:
    """status.json for the dashboard, replaced atomically, at most once per `every` seconds."""

    def __init__(self, path: Path, run: str, stage: str, every: float = 20.0):
        self.path, self.every, self.last = path, every, 0.0
        self.d = dict(machine=socket.gethostname(), role='train', stage=stage, done=0, total=0, unit='epoch', run=run,
                      started=now(), updated=now(), note='')

    def write(self, force=False, **kw):
        self.d.update(kw)
        self.d["done"] = min(self.d["done"], self.d["total"] or self.d["done"])
        if force or time.time() - self.last >= self.every:
            self.last, self.d['updated'] = time.time(), now()
            tmp = self.path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(self.d))
            tmp.replace(self.path)


class Temps:
    """CPU package and GPU temperature, sampled every 10 s. Slows the run if the package stays above 100 C for 3 min."""

    def __init__(self, out: Path):
        self.file, self.rows, self.last, self.hot_since = out / 'temps.csv', [], 0.0, None
        self.cpu = next((t for h in Path('/sys/class/hwmon').glob('hwmon*') for t in sorted(h.glob('temp*_input'))
                         if (h / 'name').read_text().strip() in ('coretemp', 'k10temp')
                         and t.with_name(t.name.replace('_input', '_label')).exists()
                         and t.with_name(t.name.replace('_input', '_label')).read_text().strip() in ('Package id 0', 'Tctl')), None)

    def sample(self):
        t = time.time()
        if t - self.last >= 10:
            self.last = t
            cpu = int(self.cpu.read_text()) / 1000 if self.cpu else float('nan')
            self.rows.append((cpu, float(torch.cuda.temperature())))
            self.hot_since = (self.hot_since or t) if cpu > 100 else None
        if self.hot_since and t - self.hot_since > 180:
            time.sleep(0.25)  # about halves the CPU and GPU load until the package cools

    def epoch(self, n: int) -> str:
        c, g = zip(*self.rows) if self.rows else ((float('nan'),), (float('nan'),))
        self.rows = []
        if not self.file.exists():
            self.file.write_text('epoch,cpu_mean,cpu_max,gpu_mean,gpu_max\n')
        with self.file.open('a') as f:
            f.write(f'{n},{sum(c) / len(c):.1f},{max(c):.1f},{sum(g) / len(g):.1f},{max(g):.1f}\n')
        return f'cpu {max(c):.0f}C gpu {max(g):.0f}C'


def make_trainer(recipe: dict):
    class DatasetV5(YOLODataset):
        def build_transforms(self, hyp):
            transforms = super().build_transforms(hyp)
            _patch_black_padding(transforms)
            if self.augment:
                # 960x544 canvas: frames are 960x540, so a square one spends 43% of the GPU on black bars
                affine = [t for t in transforms.transforms[0].transforms if isinstance(t, RandomPerspective)]
                assert len(affine) == 1 and hasattr(affine[0], 'size')
                affine[0].size = CANVAS_WH
                at = max(0, len(transforms.transforms) - 4)
                transforms.transforms.insert(at, ArmorDomainTransformV9(**recipe['domain']))
            return transforms

    class TrainerV5(ArmorPoseTrainerV9):
        dataset_cls = DatasetV5

        def set_model_attributes(self):
            super().set_model_attributes()
            if recipe['oks_sigma']:  # read by v8PoseLoss; val metrics keep the stock sigma
                self.model.kpt_oks_sigmas = [recipe['oks_sigma']] * self.data['kpt_shape'][0]

    return TrainerV5


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, choices=sorted(RECIPES))
    p.add_argument('--stage', required=True, help='number, or a name such as speed for a test')
    p.add_argument('--weights', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent,
                   help='work folder with data/, runs/ and logs/ (default: the folder above this script)')
    p.add_argument('--epochs', type=int, required=True)
    p.add_argument('--batch', type=int, required=True)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--lrf', type=float, default=0.1, help='final lr fraction; 0.01 for the last stage')
    p.add_argument('--smooth-lr', action='store_true', help='cosine per batch, not per epoch: short stages end fully decayed')
    p.add_argument('--close-mosaic', type=int, default=0)
    p.add_argument('--report-every', type=int, default=1, help='epochs between val reports')
    p.add_argument('--resume', action='store_true', help='continue this stage from its last.pt')
    p.add_argument('--no-status', action='store_true')
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override any Ultralytics argument')
    a = p.parse_args()

    recipe = RECIPES[a.run]
    if a.stage.isdigit():  # real stages: published, approved data only
        d = a.root / 'data'
        if not (any(d.glob('READY-*.json')) and (d / 'APPROVED.json').exists() and Path(a.data).resolve().is_relative_to(d.resolve())):
            sys.exit(f'refusing stage {a.stage}: needs READY-<n>.json, APPROVED.json and a data YAML in {d}')
    name = f'{a.run}-stage{a.stage}'
    out = a.root / 'runs' / name
    last = out / 'weights/last.pt'
    if out.joinpath('results.csv').exists() and not a.resume:
        sys.exit(f'{out} already has results; use --resume or a new stage')
    status = Status(Path(os.devnull) if a.no_status else a.root / 'status.json', name, f'train {name}')
    if a.no_status:
        status.write = lambda *_, **__: None

    args = dict(COMMON, **recipe['args'])
    args.update(epochs=a.epochs, batch=a.batch, workers=a.workers, lrf=a.lrf, close_mosaic=a.close_mosaic, imgsz=960,
                device=0, cos_lr=True, patience=0, save_period=1, cache=False, amp=True, deterministic=False,
                plots=True, val=True, seed=0)
    for kv in a.set:
        k, v = kv.split('=', 1)
        args[k] = json.loads(v)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'recipe.json').write_text(json.dumps(dict(
        cli=vars(a), args=args, domain=recipe['domain'], oks_sigma=recipe['oks_sigma'], started=now()),
        indent=1, default=str) + '\n')

    report, temps = {}, Temps(out)

    def on_start(t):
        report['r'] = ValReport(t.data['val'], out, device=t.device)
        for k in ('hard', 'objects', 'objects-bright'):  # objects: plain coloured things without a number, for false detections per image
            extra = Path(a.data).with_name(f'val-{k}.txt')
            if extra.exists():
                (out / k).mkdir(exist_ok=True)
                report[k] = ValReport(extra, out / k, device=t.device)
        real = a.root / 'realtest/real-dev/images'  # labelled real frames: scored, never trained on
        if a.stage.isdigit() and real.is_dir():
            (out / 'real').mkdir(exist_ok=True)
            (out / 'real/list.txt').write_text('\n'.join(str(p) for p in sorted(real.iterdir())) + '\n')
            report['real'] = ValReport(out / 'real/list.txt', out / 'real', device=t.device)

    def on_batch(t):
        t._n = getattr(t, '_n', 0) + 1
        temps.sample()
        nb = len(t.train_loader)
        frac = (t._n % nb or nb) / nb
        if a.smooth_lr and t.epoch + frac > float(args['warmup_epochs']) and t.epoch * nb + t._n > 110:  # after the warm-up
            f = a.lrf + (1 - a.lrf) * (1 + math.cos(math.pi * min(1, (t.epoch + frac) / t.epochs))) / 2
            for g in t.optimizer.param_groups:
                g['lr'] = g['initial_lr'] * f
            if t._n % 500 == 0:
                print('LR', t.epoch + 1, t._n, [f"{g['lr']:.3g}" for g in t.optimizer.param_groups][:4], flush=True)
        status.write(done=round(t.epoch + frac, 2), total=t.epochs, note='loss ' + ' '.join(
            f'{k.replace("_loss", "")} {float(v):.3g}' for k, v in (t.tloss or {}).items()))

    def on_val_batch(v):
        status.write()

    def on_epoch(t):
        t._n = 0
        n = t.epoch + 1
        if n <= t.epochs:
            print('TEMPS', n, temps.epoch(n), flush=True)
        if report and n <= t.epochs and report.get('n') != n and (n % a.report_every == 0 or n == t.epochs):  # final_eval calls this again
            report['n'] = n
            r = report['r'].run(t.ema.ema, n, tick=status.write)
            print('REPORT', json.dumps(r), flush=True)
            for k in [k for k in report if k in ('hard', 'objects', 'objects-bright', 'real')]:
                if k in report:
                    print(k.upper(), json.dumps(report[k].run(t.ema.ema, n, tick=status.write)), flush=True)
            torch.cuda.empty_cache()
        status.write(force=True, done=n, total=t.epochs)

    model = YOLO(str(last if a.resume else a.weights))
    for ev, fn in (('on_train_start', on_start), ('on_train_batch_end', on_batch), ('on_val_batch_end', on_val_batch),
                   ('on_fit_epoch_end', on_epoch)):
        model.add_callback(ev, fn)
    status.write(force=True, total=a.epochs, note='starting')
    try:
        trainer = make_trainer(recipe)
        if a.resume:
            model.train(resume=True, trainer=trainer, augmentations=recipe['albu']())
        else:
            model.train(trainer=trainer, data=a.data, project=str(a.root / 'runs'), name=name, exist_ok=True,
                        augmentations=recipe['albu'](), **args)
    except BaseException as e:
        status.write(force=True, role='idle', note=f'STOPPED: {e!r}'[:300])
        raise
    status.write(force=True, role='idle', note=f'{name} finished')
    print('DONE', name, flush=True)


if __name__ == '__main__':
    main()
