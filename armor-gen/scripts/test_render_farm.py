"""python -m unittest test_render_farm (from this folder)"""
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import defaultdict
from pathlib import Path

from armor_sets import role
from render_farm import MAX_FAILURES, BadContent, Farm, check_chunk, chunk_order, weave_hard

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


    def test_objects_come_first(self):
        chunks = chunk_order(SPLITS + [dict(name='x_objects', count=2000), dict(name='val_objects', count=200)], 100, 3000, 900, 200)
        queue = weave_hard(chunks, 0.4)
        self.assertEqual(sorted(queue), sorted(chunks))
        self.assertEqual([c[0] for c in queue[:22]], ['val_objects'] * 2 + ['x_objects'] * 20)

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

    def test_who_is_blamed_for_a_failure(self):
        with tempfile.TemporaryDirectory() as d:
            farm = Farm.__new__(Farm)
            farm.fail, farm.resume, farm.tries, farm.lock = defaultdict(int), {}, defaultdict(int), threading.Lock()
            farm.log, farm.failed_file = lambda *_: None, Path(d) / 'failed.jsonl'
            bad, lost, crash = ('x', 0, 100), ('x', 100, 200), ('x', 200, 300)
            for _ in range(3):
                farm.record_failure('a', bad, BadContent('corner'))
            self.assertTrue(farm.aside(bad))
            self.assertEqual(farm.fail['a'], 0)
            for _ in range(3):
                farm.record_failure('b', lost, subprocess.CalledProcessError(255, ['ssh']))
            self.assertFalse(farm.aside(lost))
            self.assertEqual(farm.fail['b'], 3)
            farm.record_failure('a', crash, subprocess.CalledProcessError(1, ['ssh']))
            farm.record_failure('c', crash, subprocess.TimeoutExpired(['ssh'], 1))
            self.assertTrue(farm.aside(crash))
            self.assertEqual((farm.fail['a'], farm.fail['c']), (1, 1))

    def test_only_close_views_are_dropped(self):
        # Stand-in checker: a truth file holds its own error text; empty means fine.
        checker = [sys.executable, '-c', "import sys,pathlib\nfor p in sorted(pathlib.Path(sys.argv[1],'truth').iterdir()):\n"
                   " if p.read_text(): sys.exit(f'Error: {p}: {p.read_text()}')"]
        for errors, want in (({3: 'close view from above'}, [3]), ({3: 'close view from above', 5: 'class mismatch'}, None),
                             ({i: 'close view from above' for i in range(3)}, None)):
            with tempfile.TemporaryDirectory() as d:
                for sub, ext in (('images', 'jpg'), ('labels', 'txt'), ('truth', 'json')):
                    (Path(d) / sub).mkdir()
                    for i in range(20):
                        (Path(d) / sub / f'{i:06d}.{ext}').write_text(errors.get(i, '') if sub == 'truth' else '')
                if want is None:
                    self.assertRaises(BadContent, check_chunk, checker, Path(d))
                else:
                    self.assertEqual(check_chunk(checker, Path(d)), want)
                    self.assertEqual(len(list(Path(d).glob('*/*'))), 57)


if __name__ == '__main__':
    unittest.main()
