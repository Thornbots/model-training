"""python -m unittest test_rank_models (from this folder)"""
import unittest

from rank_models import choose, metrics, ranking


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
