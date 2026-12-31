"""python -m unittest test_rank_models (from this folder)"""
import unittest

import numpy as np

from rank_models import choose, dedupe, lost, match, metrics, ranking


def hit(conf, true=0, pred=0, width=30.0, err=1.0):
    return conf, dict(true=true, pred=pred, width=width, err=[err] * 4)


def row(conf, precision=0.99, recall=0.95, cross=0.0, kpt=1.0, far=0.9, mix=0):
    return dict(conf=conf, precision=precision, recall=recall, cross_colour=cross, kpt_mean=kpt, far_recall=far,
                three_mixups=mix, j=recall - 3 * (1 - precision))


class Rank(unittest.TestCase):
    def test_metrics(self):
        preds = [hit(0.9), hit(0.8, 2, 0), hit(0.7, 0, 4, 10.0, 3.0), hit(0.6, 5, 6), (0.5, None), hit(0.3)]
        m = metrics([30.0] * 6 + [10.0] * 2, preds, 0.45)
        self.assertEqual((m['matched'], m['predictions'], m['recall'], m['precision']), (4, 5, 0.5, 0.8))
        self.assertEqual((m['far_recall'], m['cross_colour'], m['class_acc'], m['kpt_mean']), (0.5, 0.25, 0.25, 1.5))
        self.assertEqual((m['three_as_other'], m['other_as_three'], m['three_mixups']), (1, 1, 2))
        self.assertAlmostEqual(m['j'], 0.5 - 0.6)

    def test_duplicates(self):
        def box(x, conf, cls):
            return [x, 0, x + 100, 100, conf, cls] + [0, 0, 2] * 4
        # IoU with the first box: 0.67 (other class, dropped), 0.54 (kept).
        rows = np.array([box(0, 0.9, 1), box(20, 0.8, 5), box(30, 0.7, 1), box(300, 0.6, 2)], float)
        self.assertEqual(dedupe(rows)[:, 4].tolist(), [0.9, 0.7, 0.6])
        self.assertEqual(dedupe(rows[::-1])[:, 4].tolist(), [0.9, 0.7, 0.6])
        self.assertEqual(len(dedupe(rows[:0])), 0)
        # Chain: the third box overlaps only the dropped second one, so it stays.
        self.assertEqual(dedupe(np.array([box(0, 0.9, 1), box(20, 0.8, 1), box(40, 0.7, 1)], float))[:, 4].tolist(), [0.9, 0.7])
        labels = np.array([[0, 0, 100, 100], [20, 0, 120, 100]], float)
        args = labels, [1, 5], np.full((2, 4, 3), 2.0), [30.0, 30.0], 1.0, 10
        a, b = match(rows, *args), match(dedupe(rows), *args)
        self.assertEqual([m and m['label'] for _, m in a], [10, 11, None, None])
        self.assertEqual((lost(a, b, 0.75), lost(a, b, 0.5), lost(a, b, 0.85)), (1, 0, 0))

    def test_highest_passing_threshold(self):
        self.assertEqual(choose([row(0.25), row(0.35), row(0.45, recall=0.90)])['conf'], 0.35)
        self.assertEqual(choose([row(0.25, precision=0.976, recall=0.909)])['verdict'], 'pass')
        self.assertEqual(choose([row(0.25, precision=0.97)])['verdict'], 'reject')

    def test_verdicts(self):
        self.assertEqual(choose([row(0.25, cross=0.011)])['verdict'], 'reject')
        self.assertEqual(choose([row(0.25, kpt=4.1)])['verdict'], 'reject')
        self.assertEqual(choose([row(0.25, kpt=3.0)])['verdict'], 'below target')
        self.assertEqual(choose([row(0.25, far=0.5)])['verdict'], 'pass')

    def test_order(self):
        rows = dict(worse=row(0.25, recall=0.92), mix=row(0.25, mix=3), best=row(0.25), kpt=row(0.25, kpt=1.5),
                    target=row(0.25, recall=1.0, kpt=3.0), bad=row(0.25, recall=0.5))
        self.assertEqual(ranking({k: choose([r]) for k, r in rows.items()}), ['best', 'mix', 'kpt', 'worse', 'target'])


if __name__ == '__main__':
    unittest.main()
