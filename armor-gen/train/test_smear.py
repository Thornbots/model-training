#!/usr/bin/env python3
import unittest

import numpy as np
from ultralytics.utils.instance import Instances

from train_v5 import Smear


def picture(widths):
    img = np.zeros((96, 160, 3), np.uint8)
    img[:, 80] = 255
    boxes = np.array([[80, 48, w, 20] for w in widths], np.float32).reshape(-1, 4)
    return {'img': img, 'instances': Instances(boxes, np.zeros((len(boxes), 0, 2), np.float32), bbox_format='xywh',
                                               normalized=False)}


def spread(img):
    return np.ptp(np.nonzero(img.max(axis=(0, 2)) > 8)[0])


class SmearTest(unittest.TestCase):
    def test_share_zero_changes_nothing(self):
        lab = picture([40])
        before = lab['img'].copy()
        np.testing.assert_array_equal(Smear(0, 4, 10, 20)(lab)['img'], before)

    def test_sideways_blur_has_the_asked_length_and_keeps_the_light(self):
        img = picture([])['img']
        out = Smear.apply(img, 12, 0.0)
        self.assertLessEqual(abs(spread(out) - 12), 2)
        self.assertAlmostEqual(float(Smear.LIGHT[out].sum() / Smear.LIGHT[img].sum()), 1, delta=0.03)

    def test_bright_lamp_leaves_a_brighter_streak(self):
        img = picture([])['img']
        self.assertGreater(Smear.apply(img, 12, 0.0, 4)[48, 84, 0], Smear.apply(img, 12, 0.0)[48, 84, 0])

    def test_never_longer_than_the_narrowest_panel(self):
        smear = Smear(1, 15, 18, 20)
        self.assertLessEqual(max(spread(smear(picture([40, 5]))['img']) for _ in range(50)), 7)
        self.assertGreater(max(spread(smear(picture([]))['img']) for _ in range(50)), 12)


if __name__ == '__main__':
    unittest.main()
