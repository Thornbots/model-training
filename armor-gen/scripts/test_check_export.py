import unittest

import numpy as np

from check_export import pair


def row(x, cls, conf=0.9):
    return np.array([x, 0, x + 20, 20, conf, cls] + [0] * 12, float)


class Pair(unittest.TestCase):
    def test_same_rows_pair_in_any_order(self):
        a = np.array([row(0, 1), row(100, 2)])
        pairs, lost, extra = pair(a, a[::-1])
        self.assertEqual((len(pairs), lost, extra), (2, 0, 0))

    def test_other_class_or_place_does_not_pair(self):
        pairs, lost, extra = pair(np.array([row(0, 1), row(100, 2)]), np.array([row(0, 3), row(140, 2)]))
        self.assertEqual((len(pairs), lost, extra), (0, 2, 2))

    def test_empty(self):
        self.assertEqual(pair(np.zeros((0, 18)), np.array([row(0, 1)]))[1:], (0, 1))
        self.assertEqual(pair(np.array([row(0, 1)]), np.zeros((0, 18)))[1:], (1, 0))


if __name__ == '__main__':
    unittest.main()
