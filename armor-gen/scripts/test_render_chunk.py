"""python -m unittest test_render_chunk (from this folder)"""
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from render_chunk import gpu_env, run_group


def alive(pid):
    state = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith('Z')


def gone(pid):
    for _ in range(50):
        if not alive(pid):
            return True
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)
    return False


class Chunk(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.pid = Path(t.name) / 'pid'

    def wrapper(self, end):
        """A wrapper script whose child outlives it, like a stuck Blender."""
        return ['sh', '-c', f'sleep 60 & echo $! > "{self.pid}"; {end}']

    def test_timeout_kills_the_wrappers_child(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            run_group(self.wrapper('wait'), timeout=1)
        self.assertTrue(gone(int(self.pid.read_text())))

    def test_exit_code(self):
        run_group(['true'], timeout=10)
        with self.assertRaises(subprocess.CalledProcessError) as e:
            run_group(self.wrapper('exit 3'), timeout=10)
        self.assertEqual(e.exception.returncode, 3)
        self.assertTrue(gone(int(self.pid.read_text())))

    def test_stopping_the_script_stops_blender(self):
        """SIGTERM to the whole script: the stand-in Blender and its child both go."""
        work = self.pid.parent
        (work / 'build').mkdir()
        (work / 'build/manifest.json').write_text('{"splits": [{"name": "s"}]}')
        blender = work / 'blender'
        blender.write_text(f'#!/bin/sh\nsleep 60 & echo $! > "{self.pid}.new"; mv "{self.pid}.new" "{self.pid}"; wait\n')
        blender.chmod(0o755)
        script = Path(__file__).with_name('render_chunk.py')
        p = subprocess.Popen([sys.executable, script, '--work', work, '--split', 's', '--start', '0', '--end', '1', '--blender', blender,
                              '--python', sys.executable, '--sim', 'x', '--hdri', 'x', '--device', 'CPU', '--min-free-gb', '0'])
        for _ in range(100):
            if self.pid.exists():
                break
            time.sleep(0.1)
        p.terminate()
        self.assertEqual(p.wait(10), 128 + signal.SIGTERM)
        self.assertTrue(gone(int(self.pid.read_text())))

    def test_copy_engine_is_off_for_amd_only(self):
        with mock.patch.dict(os.environ):
            os.environ.pop('HSA_ENABLE_SDMA', None)
            self.assertEqual(gpu_env('HIP')['HSA_ENABLE_SDMA'], '0')
            for device in ('OPTIX', 'CUDA', 'METAL', 'CPU'):
                self.assertNotIn('HSA_ENABLE_SDMA', gpu_env(device))
            os.environ['HSA_ENABLE_SDMA'] = '1'
            self.assertEqual(gpu_env('HIP')['HSA_ENABLE_SDMA'], '1')


if __name__ == '__main__':
    unittest.main()
