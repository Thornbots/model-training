import math
import random
import unittest

import clutter


class Clutter(unittest.TestCase):
    def test_checks_have_kinds_of_their_own(self):
        self.assertFalse(set(clutter.KINDS['train']) & set(clutter.KINDS['check']))

    def test_things_are_whole_and_stand_on_the_floor(self):
        for kind in (*clutter.KINDS['train'], *clutter.KINDS['check'], 'hanging'):
            for seed in range(60):
                t = clutter.thing(random.Random(f'{kind}-{seed}'), kind)
                w, d, h = t.size()
                with self.subTest(kind=kind, seed=seed):
                    self.assertTrue(t.boxes or t.rods)
                    self.assertTrue(0.1 < max(w, d) < 3.0 and 0.1 < h < 3.8, (w, d, h))
                    self.assertTrue(all(min(size) > 0 for _, size, _ in t.boxes))
                    self.assertTrue(all(math.dist(p, q) > 0 and r > 0 for p, q, r, _ in t.rods))
                    self.assertTrue({p[-1] for p in t.boxes + t.rods} <= set(t.tones))
                    low = min([c[2] - s[2] / 2 for c, s, _ in t.boxes] + [min(p[2], q[2]) - (r if p[2] == q[2] else 0) for p, q, r, _ in t.rods])
                    self.assertGreater(low, 0.5 if kind == 'hanging' else -0.021)
                    for y, x0, x1, z0, z1 in t.faces:
                        self.assertTrue(x0 < x1 and z0 < z1 and y < 0)

    def test_the_same_seed_gives_the_same_thing(self):
        a, b = (clutter.thing(random.Random(5), 'press') for _ in range(2))
        self.assertEqual((a.boxes, a.rods, a.tones), (b.boxes, b.rods, b.tones))

    def test_cables_lie_on_the_floor(self):
        for seed in range(100):
            r, points = clutter.cable(random.Random(seed))
            self.assertGreaterEqual(min(p[2] for p in points), r)
            self.assertLess(max(math.hypot(*p[:2]) for p in points), 1.9)


if __name__ == '__main__':
    unittest.main()
