"""python -m unittest: paths keep their promised derivatives and limits."""
import math
import random
import unittest

import motion


class Motion(unittest.TestCase):
    def test_derivatives_and_limits(self):
        for seed in range(60):
            rng = random.Random(seed)
            drive, spin = motion.drive_rates(rng, 2.0)[1], motion.spin_rates(rng, 2.0)[1]
            path, h = motion.Path(1.0, 2.0, 0.5, drive, spin), 1e-5
            start = path.at(0.0)
            self.assertAlmostEqual(start['x'], 1.0)
            self.assertAlmostEqual(start['yaw'], 0.5)
            for t in [rng.uniform(0, 2) for _ in range(40)]:
                lo, q, hi = path.at(t - h), path.at(t), path.at(t + h)
                self.assertAlmostEqual((hi['x'] - lo['x']) / (2 * h), q['v'][0], places=4)
                self.assertAlmostEqual((hi['v'][1] - lo['v'][1]) / (2 * h), q['a'][1], places=2)
                self.assertAlmostEqual((hi['yaw'] - lo['yaw']) / (2 * h), q['w'], places=3)
                self.assertAlmostEqual((hi['w'] - lo['w']) / (2 * h), q['wa'], places=2)
                self.assertLessEqual(math.hypot(*q['a']), motion.A_MAX + 1e-9)
                self.assertLessEqual(math.hypot(*q['v']), 4.0 + 1e-9)
                self.assertLessEqual(abs(q['w']), 4 * math.pi + 1e-9)
                self.assertLessEqual(abs(q['wa']), motion.SPIN_A_MAX + 1e-9)

    def test_wheels_roll_without_slipping(self):
        straight = motion.Path(0.0, 0.0, 0.7, motion.Blend([0.0], [(2 * math.cos(0.7), 2 * math.sin(0.7))]), motion.Blend([0.0], [(0.0,)]))
        self.assertAlmostEqual(self.turned(straight, (0.2, 0.2), (1, 0), (1, 0)), 2 * 0.5 / 0.1, places=3)
        self.assertAlmostEqual(self.turned(straight, (0.2, 0.2), (0, 1), (0, 1)), 0.0, places=3)
        lean = (math.sqrt(0.5), math.sqrt(0.5))
        self.assertAlmostEqual(self.turned(straight, (0.2, 0.2), (1, 0), lean), 2 * 0.5 / 0.1, places=3)
        spinning = motion.Path(0.0, 0.0, 0.0, motion.Blend([0.0], [(0.0, 0.0)]), motion.Blend([0.0], [(3.0,)]))
        self.assertAlmostEqual(self.turned(spinning, (0.0, 0.3), (1, 0), (1, 0)), -3 * 0.3 * 0.5 / 0.1, places=3)

    def turned(self, path, place, ahead, grip):
        roll = motion.Roll(path, place, ahead, grip, 0.1, 1.0)
        return roll.at(0.75) - roll.at(0.25)


if __name__ == '__main__':
    unittest.main()
