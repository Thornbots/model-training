#!/usr/bin/env python3
"""Train yolo26s-pose on the LED armor panels (v5) in stages: <run>-stage1, <run>-stage2, ...

Each stage starts from given weights with its own schedule, saves every epoch, keeps
status.json current and appends a val report (recall by distance and angle, per-class accuracy,
colour swaps, keypoint error) to runs/<name>/report.jsonl. Recipes A and B are described in RECIPES.
"""
import argparse
import collections
import copy
import datetime as dt
import inspect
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
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data import dataset as yolo_dataset
from ultralytics.data import utils as yolo_utils
from ultralytics.data.augment import RandomPerspective
from ultralytics.data.dataset import YOLODataset
from ultralytics.nn.tasks import PoseModel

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


class Smear:
    """Straight motion blur on a share of the pictures, with or without panels, before brightness and sensor noise.

    Blurs light, not pixel values. Never longer than the narrowest labelled panel, so every number keeps a trace.
    In half of the blurred pictures, lights count as 1 to 4 times brighter than white: a real lamp is, and leaves
    a brighter streak.
    """
    LIGHT = (np.arange(256, dtype=np.float32) / 255) ** 2.2
    PIXEL = np.round(255 * (np.arange(4096) / 4095) ** (1 / 2.2)).astype(np.uint8)

    def __init__(self, share, low, mode, high):
        self.share, self.range, self.rng, self.pid = share, (low, mode, high), None, None

    @classmethod
    def apply(cls, img, length, angle, glow=1.0):
        c = int(length / 2) + 2
        kernel, d = np.zeros((2 * c + 1,) * 2, np.float32), np.array([np.cos(angle), np.sin(angle)]) * length / 2
        cv2.line(kernel, *(tuple(int(round((c + k * v) * 16)) for v in d) for k in (-1, 1)), 1.0, 1, cv2.LINE_AA, 4)
        light = cls.LIGHT[img]
        if glow > 1:
            light = light * (1 + (glow - 1) * np.clip((light - 0.8) / 0.2, 0, 1))
        light = np.clip(cv2.filter2D(light, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE), 0, 1)
        return cls.PIXEL[(light * 4095 + 0.5).astype(np.int32)]

    def __call__(self, labels):
        if self.pid != os.getpid():  # one stream per loader worker, apart from everyone else's random numbers
            self.pid, info = os.getpid(), torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng([20270101, info.id if info else 0])
        (use, angle, bright, glow), length = self.rng.random(4), self.rng.triangular(*self.range)
        inst = labels['instances']
        if use >= self.share:
            return labels
        panel = labels['cls'].reshape(-1) % 1 == 0 if 'cls' in labels else np.ones(len(inst), bool)  # not the regions
        if panel.any():
            b, w = inst.bboxes[panel], labels['img'].shape[1] if inst.normalized else 1
            length = min(length, float((b[:, 2] if inst._bboxes.format == 'xywh' else b[:, 2] - b[:, 0]).min()) * w)
        if length >= 2:
            labels['img'] = np.ascontiguousarray(self.apply(labels['img'], length, angle * np.pi, 4 ** glow if bright < 0.5 else 1.0))
        return labels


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


class ClassWeights:
    """Per-panel class loss. `unread` lists the bar spacing in input pixels below which (old, LED) numbers cannot be
    read: those panels are trained as "some panel of this colour", so a guess is neither rewarded nor punished.
    Panels up to `small_px` wide get their class loss times `small`. Label visibility tells old (2) from LED (1)."""

    def __init__(self, unread, small, small_px):
        self.unread, self.small, self.small_px = unread, small, small_px

    def __call__(self, bce, scores, targets, fg, gt_idx, gt_kpts):
        if not gt_kpts.shape[1]:  # a batch without panels
            return bce
        k = gt_kpts[torch.arange(len(gt_idx), device=bce.device)[:, None], gt_idx]  # (batch, anchors, 4, 3)
        seen = (k[..., 2] > 0).all(-1) & fg
        px = ((k[..., 0, :2] - k[..., 1, :2]).norm(dim=-1) + (k[..., 3, :2] - k[..., 2, :2]).norm(dim=-1)) / 2
        limit = torch.where(k[..., 2].amax(-1) > 1.5, self.unread[0], self.unread[1])
        blind = seen & (px < limit)
        w = torch.where(seen & ~blind & (px < self.small_px), self.small, 1.0)
        out = bce * w[..., None]
        if blind.any():
            s, t = scores[blind], targets[blind]  # best score of the right colour carries the target, its siblings are free
            red = t.argmax(-1) >= 4
            own = torch.where(red[:, None], s[:, 4:], s[:, :4])
            other = torch.where(red[:, None], bce[blind][:, :4], bce[blind][:, 4:])
            one = torch.nn.functional.binary_cross_entropy_with_logits(own.amax(-1), t.amax(-1), reduction='none')
            row = torch.zeros_like(s)
            row[:, 0] = one + other.sum(-1)
            out = out.masked_fill(blind[..., None], 0.0)
            out[blind] = row.to(out.dtype)
        return out


class Watched(torch.nn.Module):
    """A label assigner that remembers its last result for the class loss."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.last = inner, None

    def forward(self, *args, gt_kpts, **kw):
        r = self.inner(*args, gt_kpts=gt_kpts, **kw)
        self.last = r[3].bool(), r[4], gt_kpts
        return r


class Regions:
    """Label lines whose class number isn't whole (11.5) are no panels: they mark lit panels nobody can read. There the
    class loss of background anchors doesn't count, so the model learns neither "panel" nor "no panel"."""
    PAD, MARGIN = 0.15, 4.0  # a region grows by this share of its size and this many input pixels on every side

    def __init__(self):
        self.boxes, self.image, self.free = None, None, None

    def split(self, batch, size):
        """The batch without region lines; keeps the regions in input pixels (x0, y0, x1, y1)."""
        cls = batch['cls'].view(-1)
        odd = cls != cls.floor()
        b = batch['bboxes'][odd] * torch.tensor([size[1], size[0]] * 2, device=cls.device, dtype=batch['bboxes'].dtype)
        half = b[:, 2:] * (0.5 + self.PAD) + self.MARGIN
        self.boxes, self.image = torch.cat((b[:, :2] - half, b[:, :2] + half), 1), batch['batch_idx'].view(-1)[odd].long()
        return dict(batch, **{k: batch[k][~odd] for k in ('cls', 'bboxes', 'batch_idx', 'keypoints')})

    def find(self, pred, points, fg):
        """Background anchors that lie in a region, or whose predicted box is centred in one."""
        self.free = torch.zeros_like(fg)
        box = self.boxes.to(pred.device)
        middle = (pred[..., :2] + pred[..., 2:]) / 2
        for i, (x0, y0, x1, y1) in zip(self.image.tolist(), box):
            for p in (points, middle[i]):
                self.free[i] |= (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
        self.free &= ~fg


def read_regions():
    """Let the label reader take x.5 classes: the stock one drops the whole picture."""
    stock, source = 'assert (lb[:, 0] % 1 == 0).all()', inspect.getsource(yolo_utils.verify_image_label)
    if source.count(stock) != 1:
        raise RuntimeError('this Ultralytics checks label classes differently: read_regions needs another look')
    scope = vars(yolo_utils).copy()
    exec(source.replace(stock, 'assert np.isin(lb[:, 0] % 1, (0, 0.5)).all()'), scope)  # noqa: S102
    yolo_dataset.verify_image_label = scope['verify_image_label']


def check_labels(dataset, listed, regions):
    """Stop unless every listed picture was read, with every line of its label file."""
    want, lines = collections.Counter(), {}
    for f in listed:
        if f not in lines:
            label = Path(f.replace('/images/', '/labels/')).with_suffix('.txt')
            lines[f] = [float(x.split()[0]) for x in set(label.read_text().splitlines()) if x.strip()] if label.is_file() else []
        want.update(lines[f])
    got = collections.Counter(float(c) for x in dataset.labels for c in x['cls'].reshape(-1))
    marks = sum(n for c, n in got.items() if c % 1)
    print(f'LABELS {len(dataset.labels)} of {len(listed)} pictures read, {sum(got.values()) - marks} panels, {marks} regions', flush=True)
    if len(dataset.labels) != len(listed) or got != want:
        raise RuntimeError(f'ALARM: pictures or labels were rejected: read {dict(got)}, label files hold {dict(want)}')
    if marks and not regions:
        raise RuntimeError('ALARM: the labels hold regions: add --regions')


class RegionAssigner(torch.nn.Module):
    """A label assigner that also finds the anchors that don't count."""

    def __init__(self, inner, regions):
        super().__init__()
        self.inner, self.regions = inner, regions

    def forward(self, scores, boxes, points, *args, **kw):
        r = self.inner(scores, boxes, points, *args, **kw)
        self.regions.find(boxes, points, r[3].bool())
        return r


def patch_regions(criterion):
    """Leave regions out of the class loss of both YOLO26 heads."""

    def patch(head):
        regions, loss, bce = Regions(), head.loss, head.bce
        head.assigner = RegionAssigner(head.assigner, regions)
        head.loss = lambda preds, batch: loss(preds, regions.split(batch, [int(n * head.stride[0]) for n in preds['feats'][0].shape[2:]]))
        head.bce = lambda scores, targets: bce(scores, targets).masked_fill(regions.free[..., None], 0.0)

    for head in (criterion.one2many, criterion.one2one):
        patch(head)


def widen(boxes, least):
    """Boxes (x0, y0, x1, y1) whose short side is at least `least` times the long one, about the same centre."""
    side = boxes[..., 2:] - boxes[..., :2]
    grow = ((side.amax(-1, keepdim=True) * least - side).clamp(min=0)) / 2
    return torch.cat((boxes[..., :2] - grow, boxes[..., 2:] + grow), -1)


def patch_thin(criterion, least):
    """Measure corner errors of almost edge-on panels against a less thin box. The stock loss divides the squared error
    by the box area, so a miss of 1 px costs a panel at 87 degrees about five times what it costs one seen from the
    front, and lowers the confidence it is trained to. With `least` 0.5 nothing changes below about 75 degrees."""

    def patch(head):
        corners, pairs = head.calculate_keypoints_loss, head.assigner.pair_overlaps

        def overlaps(indices, gt_bboxes, pd_bboxes, pd_kpts, gt_kpts):
            seen = (gt_kpts[indices[:2]][..., 2] > 0).any(-1)
            stock = pairs(indices, gt_bboxes, pd_bboxes, pd_kpts, gt_kpts)
            return torch.where(seen, pairs(indices, widen(gt_bboxes, least), pd_bboxes, pd_kpts, gt_kpts), stock)

        head.assigner.pair_overlaps = overlaps
        head.calculate_keypoints_loss = lambda fg, idx, kpts, stride, boxes, pred: corners(fg, idx, kpts, stride, widen(boxes, least), pred)

    for head in (criterion.one2many, criterion.one2one):
        patch(head)


def patch_class_loss(criterion, rule):
    """Route the class loss of both YOLO26 heads through `rule`."""

    def patch(head):
        head.assigner, raw = Watched(head.assigner), head.bce
        head.bce = lambda scores, targets: rule(raw(scores, targets), scores, targets, *head.assigner.last)

    for head in (criterion.one2many, criterion.one2one):
        patch(head)


def run_in_fp32(layers):
    """Run these top-level model layers in 32-bit under mixed precision. In mixed-r1 the last convolution of layer 22
    reached 65,535; 16-bit stops at 65,504, so its output became infinite and the loss NaN."""
    from ultralytics.nn.modules import C3k2
    raw = C3k2.forward

    def forward(self, x):  # only top-level layers carry an index, `i`
        if getattr(self, 'i', None) in layers and torch.is_autocast_enabled('cuda'):
            with torch.autocast('cuda', enabled=False):
                return raw(self, x.float())
        return raw(self, x)

    C3k2.forward = forward


def finite(state) -> bool:
    return all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point())


class Alarm:
    """Stops the run on a non-finite loss, a streak of non-finite gradients, or a loss that stays far above its mean."""

    def __init__(self, streak=5, settle=500, jump=2.5, recent=20):
        self.streak, self.settle, self.jump = streak, settle, jump
        self.n = self.bad = self.skipped = 0
        self.mean, self.recent = None, collections.deque(maxlen=recent)

    def gradient(self, norm: float):
        self.bad = 0 if math.isfinite(norm) else self.bad + 1
        self.skipped += self.bad > 0
        if self.bad >= (self.streak if self.n > self.settle else 20):  # the loss scale first searches downwards
            raise RuntimeError(f'ALARM: {self.bad} non-finite gradients in a row at batch {self.n}')

    def loss(self, items: dict):
        self.n += 1
        if not all(math.isfinite(v) for v in items.values()):
            raise RuntimeError(f'ALARM: non-finite loss at batch {self.n}: {items}')
        total = sum(items.values())
        self.recent.append(total)
        now_ = sum(self.recent) / len(self.recent)
        if self.n > self.settle and now_ > self.jump * self.mean:
            raise RuntimeError(f'ALARM: loss {now_:.3g} against a mean of {self.mean:.3g} at batch {self.n}')
        self.mean = total if self.mean is None else self.mean + (total - self.mean) / min(self.n, 2000)


def save_mid(t, folder: Path):
    """A resumable checkpoint inside an epoch: copy it over last.pt to repeat that epoch from here. Keeps the last two."""
    if not (finite(t.ema.ema.state_dict()) and finite(t.model.state_dict())):
        raise RuntimeError('ALARM: non-finite weights')
    folder.mkdir(parents=True, exist_ok=True)
    new, old = (folder / f'mid-{k}.pt' for k in 'ab')
    if new.exists() and (not old.exists() or new.stat().st_mtime > old.stat().st_mtime):
        new = old
    tmp = new.with_suffix('.tmp')
    torch.save(dict(epoch=t.epoch - 1, best_fitness=t.best_fitness, model=None, ema=copy.deepcopy(t.ema.ema),
                    updates=t.ema.updates, optimizer=t.optimizer.state_dict(), scaler=t.scaler.state_dict(),
                    train_args=vars(t.args), date=now()), tmp)
    tmp.replace(new)


def make_trainer(recipe: dict, rule=None, alarm=None, smear=None, regions=False, thin=0.0):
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
                if smear:
                    transforms.transforms.insert(at, Smear(*smear))
            return transforms

    class TrainerV5(ArmorPoseTrainerV9):
        dataset_cls = DatasetV5

        def set_model_attributes(self):
            super().set_model_attributes()
            if recipe['oks_sigma']:  # read by v8PoseLoss; val metrics keep the stock sigma
                self.model.kpt_oks_sigmas = [recipe['oks_sigma']] * self.data['kpt_shape'][0]

        def optimizer_step(self):
            self.scaler.unscale_(self.optimizer)
            alarm.gradient(float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)))
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            self.ema.update(self.model)

        def _handle_nan_recovery(self, epoch):  # stock: silently repeats the epoch up to three times
            if not (self.loss.isfinite() and finite(self.ema.ema.state_dict())):
                raise RuntimeError(f'ALARM: non-finite loss or weights after epoch {epoch + 1}')
            return False

    if rule or regions or thin:  # on the class: checkpoints pickle the model object
        build = PoseModel.init_criterion

        def init_criterion(self):
            criterion = build(self)
            if thin:
                patch_thin(criterion, thin)
            if rule:
                patch_class_loss(criterion, rule)
            if regions:
                patch_regions(criterion)
            return criterion

        PoseModel.init_criterion = init_criterion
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
    p.add_argument('--unread-px', type=float, nargs=2, default=[0, 0], metavar=('OLD', 'LED'),
                   help='bar spacing in input pixels below which the number does not count in the class loss')
    p.add_argument('--small', type=float, nargs=2, default=[1, 0], metavar=('WEIGHT', 'PX'),
                   help='class loss weight of readable panels with a bar spacing under PX')
    p.add_argument('--smear', type=float, nargs=4, metavar=('SHARE', 'LOW', 'MODE', 'HIGH'),
                   help='share of pictures with motion blur; its shortest, most likely and longest length in input pixels')
    p.add_argument('--regions', action='store_true', help='label lines of class 11.5 mark places that do not count')
    p.add_argument('--thin', type=float, default=0.0, help='short side of a box, as a share of the long one, that corner errors are measured against at least')
    p.add_argument('--fp32-layers', type=int, nargs='*', default=[22], help='layers kept in 32-bit under mixed precision')
    p.add_argument('--save-minutes', type=float, default=15, help='minutes between checkpoints inside an epoch')
    p.add_argument('--domain', nargs='*', default=[], metavar='KEY=VALUE', help='override any camera augmentation')
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override any Ultralytics argument')
    a = p.parse_args()

    recipe = RECIPES[a.run]
    recipe['domain'].update((k, json.loads(v)) for k, v in (kv.split('=', 1) for kv in a.domain))
    rule = ClassWeights(a.unread_px, *a.small) if any(a.unread_px) or a.small[0] != 1 else None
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

    report, temps, alarm, saved = {}, Temps(out), Alarm(), [time.time()]
    run_in_fp32(set(a.fp32_layers))

    def on_start(t):
        for loader, part in ((t.train_loader, 'train'), (t.test_loader, 'val')):
            check_labels(loader.dataset, Path(t.data[part]).read_text().split(), a.regions)
        report['r'] = ValReport(t.data['val'], out, device=t.device)
        for extra in sorted(Path(a.data).parent.glob('val-*.txt')):  # one more report per list, such as val-hard or val-old
            k = extra.stem.removeprefix('val-')
            (out / k).mkdir(exist_ok=True)
            report[k] = ValReport(extra, out / k, device=t.device)
        real = a.root / 'realtest/real-dev/images'  # labelled real frames: scored, never trained on
        if a.stage.isdigit() and real.is_dir():
            (out / 'real').mkdir(exist_ok=True)
            (out / 'real/list.txt').write_text('\n'.join(str(p) for p in sorted(real.iterdir())) + '\n')
            report['real'] = ValReport(out / 'real/list.txt', out / 'real', device=t.device)

    def on_batch(t):
        t._n = getattr(t, '_n', 0) + 1
        alarm.loss({k: float(v) for k, v in t.loss_items.items()})
        if time.time() - saved[0] > 60 * a.save_minutes:
            save_mid(t, out / 'weights')
            saved[0] = time.time()
        temps.sample()
        nb = len(t.train_loader)
        frac = (t._n % nb or nb) / nb
        if a.smooth_lr and t.epoch + frac > float(args['warmup_epochs']) and t.epoch * nb + t._n > 110:  # after the warm-up
            f = a.lrf + (1 - a.lrf) * (1 + math.cos(math.pi * min(1, (t.epoch + frac) / t.epochs))) / 2
            for g in t.optimizer.param_groups:
                g['lr'] = g['initial_lr'] * f
            if t._n % 500 == 0:
                print('LR', t.epoch + 1, t._n, [f"{g['lr']:.3g}" for g in t.optimizer.param_groups][:4], 'scale', t.scaler.get_scale(),
                      'skipped', alarm.skipped, flush=True)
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
            for k in [k for k in report if k not in ('r', 'n')]:
                print(k.upper(), json.dumps(report[k].run(t.ema.ema, n, tick=status.write)), flush=True)
            torch.cuda.empty_cache()
        status.write(force=True, done=n, total=t.epochs)

    model = YOLO(str(last if a.resume else a.weights))
    for ev, fn in (('on_train_start', on_start), ('on_train_batch_end', on_batch), ('on_val_batch_end', on_val_batch),
                   ('on_fit_epoch_end', on_epoch)):
        model.add_callback(ev, fn)
    status.write(force=True, total=a.epochs, note='starting')
    try:
        if a.regions:
            read_regions()
        trainer = make_trainer(recipe, rule, alarm, a.smear, a.regions, a.thin)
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
