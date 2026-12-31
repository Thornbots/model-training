"""python -m unittest test_render_farm (from this folder)"""
import unittest
from collections import defaultdict

from armor_sets import role
from render_farm import MAX_FAILURES, Farm, chunk_order, weave_hard

SPLITS = [dict(name=n, count=c) for n, c in (('std', 3000), ('bright', 3000), ('hard', 3000), ('bright_hard', 3000), ('neg', 1500), ('val', 1500), ('gate', 1500),
                                             ('x_std', 15600), ('x_far', 15600), ('x_match_hard', 40000), ('val_hard', 800), ('gate_hard', 800))]


class Queue(unittest.TestCase):
    def test_every_chunk_once_and_hard_share(self):
        chunks = chunk_order(SPLITS, 100, 3000, 900, 200)
        self.assertEqual(len(chunks), sum(-(-s['count'] // 100) for s in SPLITS))
        left = chunks[120:]
        queue = weave_hard(left, 0.4, [('x_match_hard', i) for i in range(4)] + [('x_std', i) for i in range(6)])
        self.assertEqual(sorted(queue), sorted(left))
        self.assertTrue({('val_hard', 700, 800), ('gate_hard', 700, 800)} <= set(queue[:45]))
        train = [c for c in queue[:200] if role(c[0], c[1]) in ('train', 'test')]
        self.assertAlmostEqual(sum(c[0] == 'x_match_hard' for c in train) / len(train), 0.4, delta=0.02)


    def test_hard_catches_up_then_settles(self):
        left = chunk_order(SPLITS, 100, 3000, 900, 200)[150:]
        done = [('x_std', i) for i in range(140)] + [('x_match_hard', 0)]
        queue = [c for c in weave_hard(left, 0.4, done) if role(c[0], c[1]) in ('train', 'test')]
        self.assertAlmostEqual(sum(c[0] == 'x_match_hard' for c in queue[:60]) / 60, 0.8, delta=0.03)
        self.assertAlmostEqual((1 + sum(c[0] == 'x_match_hard' for c in queue[:400])) / 541, 0.4, delta=0.02)

    def test_machine_rests_then_returns(self):
        farm = Farm.__new__(Farm)
        farm.fail, farm.resume, farm.log = defaultdict(int), {}, lambda *_: None
        for _ in range(MAX_FAILURES - 1):
            farm.failed('a')
        self.assertFalse(farm.resting('a'))
        farm.failed('a')
        self.assertTrue(farm.resting('a'))
        farm.resume['a'] = 0
        self.assertFalse(farm.resting('a'))


if __name__ == '__main__':
    unittest.main()
