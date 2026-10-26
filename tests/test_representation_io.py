import os
from pathlib import Path
import tempfile
import unittest

from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.io import (
    cached_json, evidence_roots, inventory, publish, verify_inventory, write_json)
from reading_priority.splits import fingerprint


class RepresentationIOTests(unittest.TestCase):
    def test_atomic_write_rejects_overwrite_source_and_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'artifacts/change10/run-v1'
            path = run / 'complete.json'
            write_json(path, {'complete': True}, run, root=root)
            original = path.read_bytes()
            with self.assertRaises(RepresentationError):
                publish(path, b'overwrite', run, root=root)
            self.assertEqual(path.read_bytes(), original)
            source = root / 'source'
            source.write_bytes(b'original')
            os.link(source, run / 'hardlink')
            with self.assertRaises(RepresentationError):
                publish(run / 'hardlink', b'overwrite', run, root=root)
            (run / 'alias').symlink_to(source)
            with self.assertRaises(RepresentationError):
                publish(run / 'alias', b'overwrite', run, root=root)
            (run / 'linked-parent').symlink_to(root, target_is_directory=True)
            with self.assertRaises(RepresentationError):
                publish(run / 'linked-parent/escape', b'overwrite', run, root=root)
            for path in (root / 'src/new.py', root / 'artifacts/change09/new.json',
                         root / 'artifacts/change10/run-v1/../escape'):
                with self.assertRaises(RepresentationError):
                    publish(path, b'overwrite', run, root=root)
            self.assertEqual(source.read_bytes(), b'original')

    def test_resume_verifies_dependency_and_payload_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'artifacts/change10/run-v1'
            material, payload = {'adapter': 'one'}, {'values': [0.1]}
            path = run / 'unit.json'
            write_json(path, {'material': material, 'payload': payload,
                              'material_sha256': fingerprint(material),
                              'payload_sha256': fingerprint(payload)}, run, root=root)
            self.assertEqual(cached_json(path, material), payload)
            with self.assertRaisesRegex(RepresentationError, 'incompatible'):
                cached_json(path, {'adapter': 'two'})
            os.link(path, run / 'alias.json')
            with self.assertRaisesRegex(RepresentationError, 'aliases'):
                cached_json(path, material)

    def test_preservation_includes_both_authorities_and_lock_and_detects_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in evidence_roots(root):
                if path.suffix:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'protected')
                else:
                    path.mkdir(parents=True, exist_ok=True)
            before = inventory(root)
            self.assertIn('experiments/inclusion-authorized.json', before['files'])
            self.assertIn('uv.lock', before['files'])
            self.assertEqual(verify_inventory(before, root), before)
            (root / 'experiments/inclusion-authorized.json').write_bytes(b'changed')
            with self.assertRaisesRegex(RepresentationError, 'protected evidence changed'):
                verify_inventory(before, root)


if __name__ == '__main__':
    unittest.main()
