"""python -m unittest test_v6 (from this folder): the rules that decide v6's scores and labels"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from build_v6_set import bar_corners, use_of
from eval_gate import infer
from score_v6 import COUNTS, count, dedupe, difference, find_rows, load, match, metrics, score_set, verdict

NONE = np.zeros((0, 4))


def det(x, conf=0.9, cls=1, width=20, shift=0.0):
    corners = [x, 0, 1, x + width, 0, 1, x + width, 20, 1, x, 20, 1]
    return [x + shift, 0, x + shift + width, 20, conf, cls] + corners


class Spot:
    """Stands in for the ONNX session: reports one panel at the white square in the picture it is given."""

    def run(self, _, feed):
        self.seen = feed['images'][0]
        y, x = np.nonzero(self.seen[0] > 0.5)
        x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
        out = np.zeros((1, 300, 18), np.float32)
        out[0, 0] = [x0, y0, x1, y1, 0.9, 1, x0, y0, 1, x1, y0, 1, x1, y1, 1, x0, y1, 1]
        return [out]


class InputSize(unittest.TestCase):
    def test_boxes_and_corners_map_back(self):
        # A 16:9 picture gets 2 black rows above and below at 960x544, and 210 at 960x960.
        for (h, w), (in_h, in_w), rows, columns in (((720, 1280), (544, 960), 2, 0), ((540, 960), (544, 960), 2, 0),
                                                    ((720, 1280), (960, 960), 210, 0), ((480, 640), (544, 960), 0, 117)):
            image = np.zeros((h, w, 3), np.uint8)
            image[:] = 60
            image[100:160, 200:320] = 255
            spot = Spot()
            got = infer(spot, image, in_h, in_w)[0]
            lit = spot.seen[0] > 0
            self.assertEqual((int(lit.any(1).argmax()), int(lit.any(0).argmax())), (rows, columns))
            np.testing.assert_allclose(got[:4], [200, 100, 320, 160], atol=1.5)
            np.testing.assert_allclose(got[6:18].reshape(4, 3)[:, :2], [[200, 100], [320, 100], [320, 160], [200, 160]], atol=1.5)

    def test_val_report_pads_the_same(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
        try:
            from val_report import ValReport
        except ImportError as e:
            self.skipTest(str(e))
        for shape, rows in (((544, 960), 2), ((960, 960), 210)):
            canvas, scale, px, py = ValReport.letterbox(np.full((720, 1280, 3), 255, np.uint8), *shape)
            self.assertEqual((canvas.shape[:2], scale, px, py), (shape, 0.75, 0, rows))
            self.assertEqual(int(canvas.any((1, 2)).sum()), 540)


class Scoring(unittest.TestCase):
    def test_duplicates_over_0_6_are_one_detection(self):
        # IoU with the first box: 0.82 (other class, dropped) and 0.54 (kept).
        rows = np.array([det(0, 0.8, 1, 100), det(0, 0.9, 5, 100, 10), det(0, 0.7, 1, 100, 40)], float)
        self.assertEqual(dedupe(rows)[:, 4].tolist(), [0.9, 0.7])
        self.assertEqual(dedupe(np.zeros((0, 18))).shape, (0, 18))

    def test_match(self):
        boxes = np.array([[0, 0, 20, 20], [100, 0, 114, 20]], float)
        rows = np.array([det(0, 0.9, 1), det(0, 0.8, 1, 20, 7), det(100, 0.7, 6, 14), det(200, 0.6), det(300, 0.5), det(0, 0.2)], float)
        ignore = np.array([[195, 0, 230, 30]], float)
        m = match(rows, boxes, ignore, 0.25, 0.3)
        # The second box overlaps label 0, which is taken: false. The one at 200 is on a left-out panel: neither way.
        self.assertEqual([k for k, _ in m], [0, None, 1, None])
        n = dict(zip(COUNTS, count(m, boxes, [1, 1])))
        self.assertEqual((n['labels'], n['found'], n['right'], n['false'], n['mixed']), (2, 2, 1, 2, 1))
        self.assertEqual((n['found_16'], n['right_16'], n['found_12'], n['right_12'], n['found_0']), (1, 1, 1, 0, 0))

    def test_three_precisions_on_real_photos(self):
        rows = np.array([det(0), det(100), det(200), det(300)], float)
        kinds = [([101, 0, 121, 20], 'lettered tile'), ([200, 0, 220, 20], 'base armour')]
        m = metrics(count(match(rows, np.array([[0, 0, 20, 20]], float), NONE, 0.25, 0.3), np.array([[0, 0, 20, 20]], float), [1], kinds))
        self.assertEqual([float(m[k]) for k in ('precision', 'precision_2', 'precision_3')], [1 / 4, 1 / 3, 1 / 2])

    def test_difference_marks_only_what_exceeds_its_range(self):
        self.assertEqual(difference('recall', 0.02, np.linspace(0.01, 0.03, 1001)), 'recall +2.0±0.9*')
        self.assertEqual(difference('recall', 0.01, np.linspace(-0.02, 0.04, 1001)), 'recall +1.0±2.8')

    def test_set_from_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Path(tmp) / 'gate'
            for k in ('images', 'labels', 'truth'):
                (s / k).mkdir(parents=True)
            cv2.imwrite(str(s / 'images/000000.jpg'), np.zeros((100, 200, 3), np.uint8))
            (s / 'labels/000000.txt').write_text('1 0.05 0.1 0.1 0.2 0.0 0.0 2 0.1 0.0 2 0.1 0.2 2 0.0 0.2 2\n')
            (s / 'truth/000000.json').write_text(json.dumps(dict(panels=[dict(position=[0, 3, 4])], skipped=[])))
            rows = np.array([det(0, 0.9, 1), det(60, 0.5, 1)], float)
            np.savez(Path(tmp) / 'd.npz', files=np.array(['/elsewhere/gate/images/000000.jpg']), n=np.array([2]), rows=rows)
            d = load(Path(tmp) / 'd.npz')
            self.assertEqual(list(find_rows(d, s)), ['000000.jpg'])
            r = score_set(d, s, 0.25, 0.5)
            self.assertEqual((r['recall'], r['precision'], r['klass'], r['by_metres'][2]['labels'], r['corner_px'][0]), (1, 0.5, 1, 1, 0))
            self.assertEqual(score_set(d, s, 0.6, 0.5)['precision'], 1)
            (s / 'images/000001.jpg').write_bytes((s / 'images/000000.jpg').read_bytes())
            with self.assertRaises(AssertionError):  # an image without cached detections is never skipped silently
                score_set(d, s, 0.25, 0.5)

    def test_verdict(self):
        scores = dict(new=dict(gate=dict(recall=0.943, mixed=0)), v5=dict(gate=dict(recall=0.953)), v3=dict(gate=dict(recall=0.943)))

        def passed(**line):
            return verdict(dict(dict(set='gate', metric='recall'), **line), scores)[0]
        self.assertTrue(passed(at_least=0.94))
        self.assertFalse(passed(at_least=0.95))
        self.assertTrue(passed(of='v5', within=0.01))
        self.assertFalse(passed(of='v5', within=0.009))
        self.assertFalse(passed(of='v3', better=True))
        self.assertTrue(passed(metric='mixed', at_most=0))
        self.assertIsNone(passed(set='test', at_least=0.9))
        self.assertIsNone(passed(of='v4', within=0.01))

    def test_shipped_limits_are_complete(self):
        want = json.loads((Path(__file__).parents[1] / 'config/armor-v6-limits.json').read_text())
        for line in want['lines']:
            self.assertIn(line['set'], want['sets'])
            self.assertEqual(sum(k in line for k in ('at_least', 'at_most', 'within', 'better')), 1, line)
            self.assertEqual('of' in line, 'within' in line or 'better' in line, line)


class Labels(unittest.TestCase):
    def test_led_corners_move_to_the_bar_ends(self):
        # A panel 2 m ahead, facing the camera; 90 degrees across 1000 px is 500 px per metre at 1 m.
        x, y = 0.10931 / 2, 0.08359 / 2
        own = [[-x, -y, 2], [x, -y, 2], [x, y, 2], [-x, y, 2]]
        truth = dict(width=1000, height=500, hfov_degrees=90, panels=[dict(keypoints_camera=own)])
        line = bar_corners(truth, ['6 0.5 0.5 0.1 0.1 ' + '0.5 0.5 2 ' * 3 + '0 0 0'], (0.131, 0.055))[0].split()
        v = np.array(line[5:], float).reshape(4, 3)
        self.assertEqual(line[:5], ['6', '0.5', '0.5', '0.1', '0.1'])
        np.testing.assert_allclose((v[:3, 0] - 0.5) * 1000, np.array([-1, 1, 1]) * 0.0655 * 250, atol=1e-6)
        np.testing.assert_allclose((v[:3, 1] - 0.5) * 500, np.array([-1, -1, 1]) * 0.0275 * 250, atol=1e-6)
        self.assertEqual(v[:, 2].tolist(), [1, 1, 1, 0])  # the covered corner stays covered

    def test_old_split_names_decide_their_use(self):
        names = ('old_std', 'old2_match_hard', 'old_val', 'old_val_hard', 'old_gate', 'old_gate_hard', 'old_test_bright_hard')
        self.assertEqual([use_of(n) for n in names], ['train', 'train', 'val-old', 'val-old-hard', 'gate-old', 'gate-old-hard', 'test-old'])


if __name__ == '__main__':
    unittest.main()
