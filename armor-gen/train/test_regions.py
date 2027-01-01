#!/usr/bin/env python3
"""Regions that don't count, and the softer corner loss of thin panels."""
import tempfile
import types
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.nn.tasks import PoseModel
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.instance import Instances

from train_v5 import COMMON, RECIPES, Smear, check_labels, make_trainer, patch_regions, patch_thin, read_regions, widen

H, W = 96, 160


def batch(rows):
    r = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
    k = torch.zeros(len(r), 4, 3)
    for i, (_, _, x, y, w, h) in enumerate(r.tolist()):
        k[i] = torch.tensor([[x - w / 3, y - h / 3, 2], [x + w / 3, y - h / 3, 2], [x + w / 3, y + h / 3, 2], [x - w / 3, y + h / 3, 2]])
    return dict(img=torch.zeros(2, 3, H, W), batch_idx=r[:, 0], cls=r[:, 1:2], bboxes=r[:, 2:], keypoints=k)


class RegionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = PoseModel('yolo26n-pose.yaml', nc=12, data_kpt_shape=(4, 3), verbose=False).train()
        cls.model.args = types.SimpleNamespace(**{**vars(DEFAULT_CFG), 'epochs': 1})
        torch.manual_seed(1)
        cls.preds = cls.model(torch.rand(2, 3, H, W))

    def run_loss(self, rows, patched=True, thin=0.0):
        criterion = self.model.init_criterion()
        if thin:
            patch_thin(criterion, thin)
        if patched:
            patch_regions(criterion)
        both = {k: {n: (v.detach().clone().requires_grad_() if torch.is_tensor(v) else v) for n, v in p.items()} for k, p in self.preds.items()}
        loss = criterion(both, batch(rows))[0].sum()
        loss.backward()
        self.corner_push = float(sum(p['kpts'].grad.abs().sum() for p in both.values()))
        return float(loss.detach()), {k: p['scores'].grad for k, p in both.items()}

    PANEL = [0, 3, 0.25, 0.5, 0.2, 0.3]

    def test_same_as_stock_without_regions(self):
        a, b = self.run_loss([self.PANEL], False), self.run_loss([self.PANEL])
        self.assertEqual(a[0], b[0])
        for k in a[1]:
            torch.testing.assert_close(a[1][k], b[1][k])

    def test_region_is_left_alone_and_the_rest_is_not(self):
        plain, grads = self.run_loss([self.PANEL])[1], self.run_loss([self.PANEL, [0, 11.5, 0.75, 0.5, 0.1, 0.2]])[1]
        for k in grads:
            g = grads[k].abs().sum(1)[0, :12 * 20].reshape(12, 20)  # stride 8
            self.assertEqual(float(g[5:7, 14:16].sum()), 0.0)
            self.assertGreater(float(g[0, 0]), 0)
            torch.testing.assert_close(grads[k][1], plain[k][1])  # the other picture is untouched

    def test_only_regions_in_the_batch(self):
        loss, _ = self.run_loss([[1, 11.5, 0.5, 0.5, 0.1, 0.2]])
        self.assertTrue(np.isfinite(loss))

    def test_a_region_does_not_shorten_the_blur(self):
        img = np.zeros((96, 160, 3), np.uint8)
        img[:, 80] = 255
        box = np.array([[80, 48, 40, 20], [20, 48, 3, 20]], np.float32)
        longest = 0
        for _ in range(50):
            lab = dict(img=img.copy(), cls=np.array([[1.0], [11.5]], np.float32),
                       instances=Instances(box.copy(), np.zeros((2, 0, 2), np.float32), bbox_format='xywh', normalized=False))
            smear = self.__dict__.setdefault('smear', Smear(1, 15, 18, 20))
            longest = max(longest, np.ptp(np.nonzero(smear(lab)['img'].max(axis=(0, 2)) > 8)[0]))
        self.assertGreater(longest, 12)

    def test_thin_box_gets_a_wider_measure_and_a_normal_one_does_not(self):
        out = widen(torch.tensor([[10.0, 10.0, 16.0, 40.0], [0.0, 0.0, 60.0, 31.0]]), 0.5)
        torch.testing.assert_close(out, torch.tensor([[5.5, 10.0, 20.5, 40.0], [0.0, 0.0, 60.0, 31.0]]))

    def test_thin_changes_only_thin_panels(self):
        normal = [0, 3, 0.25, 0.5, 0.2, 0.3]  # 32 x 29 px
        self.assertEqual(self.run_loss([normal], thin=0.5)[0], self.run_loss([normal])[0])
        thin = [0, 3, 0.25, 0.5, 0.04, 0.6]  # 6 x 58 px
        a, b = self.run_loss([thin], thin=0.5)[0], self.run_loss([thin])[0]
        self.assertTrue(np.isfinite(a))
        self.assertNotEqual(a, b)

    def test_marks_survive_the_real_loader_and_every_picture_change(self):
        """Every panel has a mark of the same size on it: after mosaic, warp and crop each pair must still coincide."""
        with tempfile.TemporaryDirectory() as d:
            files = twin_set(Path(d), 12)
            read_regions()
            data = loader_set(Path(d), files)
            check_labels(data, files, True)
            seen = 0
            for _ in range(20):
                b = data.collate_fn([data[i] for i in range(len(data))])
                seen += twins_apart(b)
            self.assertGreater(seen, 500)

    def test_a_rejected_picture_stops_the_training(self):
        with tempfile.TemporaryDirectory() as d:
            files = twin_set(Path(d), 4)
            read_regions()
            label = Path(d) / 'labels/2.txt'
            label.write_text(label.read_text() + '11.25 0.5 0.5 0.1 0.1' + ' 0' * 12 + '\n')
            with self.assertRaisesRegex(RuntimeError, 'rejected'):
                check_labels(loader_set(Path(d), files), files, True)
            label.write_text('')
            with self.assertRaisesRegex(RuntimeError, 'add --regions'):
                check_labels(loader_set(Path(d), files), files, False)


def twin_set(root, n):
    """Pictures with three panels each and a region on every panel."""
    rng, files = np.random.default_rng(3), []
    for part in ('images', 'labels'):
        (root / part).mkdir()
    for i in range(n):
        files.append(str(root / f'images/{i}.jpg'))
        cv2.imwrite(files[-1], rng.integers(0, 255, (540, 960, 3), np.uint8))
        rows = []
        for c in range(3):
            x, y, w, h = *rng.uniform(0.2, 0.8, 2), *rng.uniform(0.05, 0.2, 2)
            box = f'{x:.6f} {y:.6f} {w:.6f} {h:.6f}'
            corners = ' '.join(f'{x + a * w / 2:.6f} {y + b * h / 2:.6f} 2' for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
            rows += [f'{c} {box} {corners}', f'11.5 {box}' + ' 0' * 12]
        (root / f'labels/{i}.txt').write_text('\n'.join(rows) + '\n')
    return files


def loader_set(root, files):
    """The data set the trainer builds, with recipe A's picture changes."""
    (root / 'labels.cache').unlink(missing_ok=True)
    recipe = RECIPES['A']
    hyp = get_cfg(overrides={**COMMON, **recipe['args'], 'task': 'pose'})
    hyp.augmentations = recipe['albu']()
    data = dict(names=dict(enumerate('abcdefghijkl')), nc=12, kpt_shape=[4, 3], flip_idx=[1, 0, 3, 2], channels=3)
    return make_trainer(recipe, smear=(0.1667, 4, 10, 20)).dataset_cls(
        img_path=files, imgsz=960, augment=True, hyp=hyp, data=data, task='pose', batch_size=4, stride=32)


def twins_apart(b):
    """Counts the panels in a batch; fails if one has lost its mark or a mark has become a class. A mark may outlive its
    panel: a panel cut to a sliver loses its label."""
    cls, box, img = b['cls'].view(-1), b['bboxes'], b['batch_idx']
    marks = cls == 11.5
    assert ((cls < 3) & (cls % 1 == 0) | marks).all(), cls
    for i in (~marks).nonzero().view(-1).tolist():
        gap = (box[marks & (img == img[i])] - box[i]).abs().amax(1)
        assert len(gap) and gap.min() < 1e-5, gap
    return int((~marks).sum())


if __name__ == '__main__':
    unittest.main()
