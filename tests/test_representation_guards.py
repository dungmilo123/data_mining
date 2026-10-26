import os
from pathlib import Path
import subprocess
import sys
import unittest


class RepresentationGuardTests(unittest.TestCase):
    def test_fresh_process_can_read_platform_but_cannot_launch_predictive_worker(self):
        root = Path(__file__).resolve().parents[1]
        script = '''
import platform
import subprocess
from reading_priority.representation_inclusion.guards import cache_only
with cache_only():
    assert platform.platform()
    try:
        subprocess.Popen(['python', 'scripts/representation_bulk_worker.py'])
    except RuntimeError:
        pass
    else:
        raise AssertionError('worker launch bypassed guard')
'''
        env = {**os.environ, 'PYTHONPATH': str(root / 'src')}
        result = subprocess.run([sys.executable, '-c', script], cwd=root, env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
