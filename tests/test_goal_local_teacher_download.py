"""A same-length changed checkpoint/config must not retain pinned identity."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'scripts/goal_local_teacher_download.py'
SPEC = importlib.util.spec_from_file_location('goal_local_teacher_download', SOURCE)
DOWNLOAD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DOWNLOAD)


class ModelIntegrityTests(unittest.TestCase):
    def test_same_length_weight_change_rejects_pinned_lfs_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.safetensors'
            original = b'model-v1'
            path.write_bytes(original)
            remote = {'size': len(original), 'lfs': {
                'size': len(original),
                'sha256': hashlib.sha256(original).hexdigest(),
            }}
            DOWNLOAD.verify_file(path, remote)
            path.write_bytes(b'model-v2')
            with self.assertRaisesRegex(ValueError, 'LFS checksum mismatch'):
                DOWNLOAD.verify_file(path, remote)

    def test_same_length_config_change_rejects_pinned_git_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_bytes(b'hello\n')
            # Git's public blob identity for the literal six bytes 'hello\n'.
            remote = {'size': 6,
                      'blobId': 'ce013625030ba8dba906f756967f9e9ca394464a'}
            DOWNLOAD.verify_file(path, remote)
            path.write_bytes(b'hellx\n')
            with self.assertRaisesRegex(ValueError, 'Git blob checksum mismatch'):
                DOWNLOAD.verify_file(path, remote)


if __name__ == '__main__':
    unittest.main()
