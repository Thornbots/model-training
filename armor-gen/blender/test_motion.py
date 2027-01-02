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

    def test_brisk_drives_change_speed_in_the_clip(self):
        for seed in range(200):
            rng = random.Random(seed)
            length = rng.choice((0.25, 1.05, 4.0))
            drive = motion.brisk_rates(rng, length)
            seen = [drive.at(length * i / 200) for i in range(201)]
            self.assertLessEqual(max(math.hypot(*q[2]) for q in seen), 3.0 + 1e-9)
            self.assertLessEqual(max(math.hypot(*q[1]) for q in seen), 3.0 + 1e-9)
            self.assertGreater(max(math.hypot(*q[2]) for q in seen), 1.0)

    def test_head_swings_past_its_aim(self):
        for seed in range(200):
            rng = random.Random(seed)
            catch, length = seed % 2 == 0, rng.choice((1.05, 4.0))
            first, turn = motion.head_rates(rng, length, catch, seed % 4 == 1)
            seen = [turn.at(length * i / 400) for i in range(401)]
            self.assertLessEqual(max(abs(first + q[0][0]) for q in seen), 1.1 + 1e-6)
            self.assertLessEqual(max(abs(q[1][0]) for q in seen), 6.0 + 1e-9)
            self.assertGreater(max(abs(q[1][0]) for q in seen), 1.0)
            self.assertLessEqual(max(abs(q[2][0]) for q in seen), 40.0 + 1e-6)
            self.assertLess(min(abs(first + q[0][0]) for q in seen), 0.05)

    def test_spin_changes_in_the_clip(self):
        flips = 0
        for seed in range(200):
            rng = random.Random(seed)
            length = rng.choice((0.25, 1.05, 4.0))
            spin = motion.turning_rates(rng, length)
            seen = [spin.at(length * i / 200) for i in range(201)]
            self.assertLessEqual(max(abs(q[1][0]) for q in seen), 10.0 + 1e-9)
            self.assertLessEqual(max(abs(q[2][0]) for q in seen), motion.SPIN_A_MAX + 1e-9)
            self.assertGreater(max(abs(q[2][0]) for q in seen), 0.1)
            flips += min(q[1][0] for q in seen) < 0 < max(q[1][0] for q in seen)
        self.assertGreater(flips, 110)

    def test_head_leaves_and_comes_back(self):
        for seed in range(200):
            rng = random.Random(seed)
            length, side = rng.choice((1.05, 4.0)), rng.choice((-1, 1))
            turn = motion.away_rates(rng, length, side)
            seen = [turn.at(length * i / 400) for i in range(401)]
            angles = [side * q[0][0] for q in seen]
            self.assertLessEqual(max(abs(q[2][0]) for q in seen), 40.0 + 1e-6)
            self.assertLessEqual(max(abs(q[1][0]) for q in seen), 6.0 + 1e-9)
            self.assertAlmostEqual(angles[0], 0.0)
            self.assertGreater(max(angles), 0.89)
            away = next(i for i, angle in enumerate(angles) if angle > 0.85)
            self.assertLess(min(angles[away:]), 0.05)
            self.assertGreater(min(angles), -1e-6)

    def test_head_stays_away(self):
        for seed in range(200):
            rng = random.Random(seed)
            length, side = rng.choice((4.0, 8.0)), rng.choice((-1, 1))
            turn = motion.stay_rates(rng, length, side)
            seen = [turn.at(length * i / 800) for i in range(801)]
            angles = [side * q[0][0] for q in seen]
            self.assertLessEqual(max(abs(q[2][0]) for q in seen), 40.0 + 1e-6)
            self.assertLessEqual(max(abs(q[1][0]) for q in seen), 6.0 + 1e-9)
            self.assertAlmostEqual(angles[0], 0.0)
            self.assertAlmostEqual(angles[-1], 0.0)
            self.assertGreater(min(angles), -1e-6)
            self.assertGreater(sum(angle > 1.0 for angle in angles) / 801, 0.25)

    def test_head_leaves_for_good(self):
        for seed in range(200):
            rng = random.Random(seed)
            turn = motion.gone_rates(rng, 1.05, seed % 2 * 2 - 1)
            first, seen = turn.at(0.0)[0][0], [turn.at(3.0 * i / 600) for i in range(601)]
            self.assertAlmostEqual(first + 0.0, 0.0)
            self.assertLessEqual(max(abs(q[2][0]) for q in seen), 40.0 + 1e-6)
            self.assertLessEqual(max(abs(q[1][0]) for q in seen), 6.0 + 1e-9)
            angles = [abs(q[0][0]) for q in seen]
            self.assertEqual(angles, sorted(angles))
            self.assertGreater(angles[-1], 1.09)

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
