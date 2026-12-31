"""python -m unittest test_render_remote (from this folder)"""
import os
import tempfile
import time
import unittest
from pathlib import Path

from render_remote import tidy_shaders


class Tidy(unittest.TestCase):
    def test_only_idle_shader_folders_go(self):
        with tempfile.TemporaryDirectory() as t:
            cache = Path(t) / 'com.apple.gpuarchiver'
            old = time.time() - 3000
            for name in ('gpuarchiver-old', 'gpuarchiver-new', 'gpuarchiver-reused', 'other-old', '../com.apple.metal/gpuarchiver-old'):
                (cache / name / 'sub').mkdir(parents=True)
                f = cache / name / 'sub/x.metallib'
                f.write_text('x')
                for p in (f, f.parent, f.parent.parent):
                    if 'new' not in name:
                        os.utime(p, (old, old))
            os.utime(cache / 'gpuarchiver-reused/sub/x.metallib', (time.time(), old))  # read just now
            (cache / 'gpuarchiver-link').symlink_to(cache / 'other-old')
            self.assertEqual(tidy_shaders(cache), 1)
            self.assertEqual(sorted(p.name for p in cache.iterdir()), ['gpuarchiver-link', 'gpuarchiver-new', 'gpuarchiver-reused', 'other-old'])
            self.assertTrue((cache / '../com.apple.metal/gpuarchiver-old/sub/x.metallib').exists())
        self.assertEqual(tidy_shaders(Path(t) / 'missing'), 0)


if __name__ == '__main__':
    unittest.main()
