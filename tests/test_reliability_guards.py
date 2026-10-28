from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.validation_reliability.config import ReliabilityError, defaults
from reading_priority.validation_reliability.guards import reject_training_weights
from reading_priority.validation_reliability.io import (cache_read, check_destination, emit,
                                                       inventory, publish, snapshot_namespaces,
                                                       verify_inventory, verify_snapshot)
from reading_priority.validation_reliability.protocol import protocol_document, verified_protocol


class ReliabilityGuardTests(unittest.TestCase):
    def test_failed_attempt_snapshot_detects_changed_or_missing_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prior = root / 'artifacts/change11/main-v1'
            prior.mkdir(parents=True)
            path = prior / 'failure.json'
            path.write_text('preserved\n')
            snapshot = snapshot_namespaces([prior], root)
            self.assertTrue(verify_snapshot(snapshot, root)['passed'])
            path.write_text('changed\n')
            with self.assertRaises(ReliabilityError):
                verify_snapshot(snapshot, root)
            path.unlink()
            with self.assertRaises(ReliabilityError):
                verify_snapshot(snapshot, root)

    def test_namespace_overwrite_and_alias_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'artifacts/change11/run-v1'
            path = run / 'unit.json'
            emit(path, {'value': 1}, run, root=root)
            emit(path, {'value': 1}, run, root=root)
            for destination in (path, root / 'datasets/train.csv', root / 'src/file.py',
                                run / 'submission.csv', run / '../outside.json'):
                with self.assertRaises(ReliabilityError):
                    check_destination(destination, run, root=root)
            with self.assertRaises(ReliabilityError):
                emit(path, {'value': 2}, run, root=root)
            alias = run / 'alias.json'
            os.link(path, alias)
            with self.assertRaises(ReliabilityError):
                cache_read(alias, {})
            link = run / 'link'
            link.symlink_to(root, target_is_directory=True)
            with self.assertRaises(ReliabilityError):
                publish(link / 'outside.json', b'{}', run, root=root)

    def test_missing_protocol_and_training_weight_request_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ReliabilityError):
                verified_protocol(defaults(), 'config', Path(temp), Path(temp) / 'partitions')
        with self.assertRaisesRegex(ReliabilityError, 'never training'):
            reject_training_weights([1.0])

    def test_any_configuration_byte_change_changes_seal(self):
        a = protocol_document(defaults(), 'raw-bytes-a', 'refs', 'preserved', {})
        b = protocol_document(defaults(), 'raw-bytes-b', 'refs', 'preserved', {})
        self.assertNotEqual(a['identity'], b['identity'])

    def test_incompatible_cache_and_protected_equal_content_replay_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'artifacts/change11/main-v1'
            path = run / 'unit.json'
            emit(path, {'material': {}, 'material_sha256': 'bad', 'payload': []}, run, root=root)
            with self.assertRaises(ReliabilityError):
                cache_read(path, {})
            protected = root / 'datasets' / 'original.json'
            protected.parent.mkdir()
            protected.write_text('{}\n')
            with self.assertRaises(ReliabilityError):
                emit(protected, {}, run, root=root)

    def test_preservation_inventory_covers_every_historical_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ['datasets', 'experiments', *(f'artifacts/change{i:02d}' for i in range(1, 11))]:
                parent = root / name
                parent.mkdir(parents=True)
                (parent / 'evidence.json').write_text('{}\n')
            for name in ['pyproject.toml', 'uv.lock']:
                (root / name).write_text('locked\n')
            before = inventory(root)
            for name in ['datasets/evidence.json', 'artifacts/change01/evidence.json',
                         'artifacts/change08/evidence.json', 'artifacts/change10/evidence.json']:
                self.assertIn(name, before['files'])
            self.assertTrue(verify_inventory(before, root)['passed'])
            (root / 'artifacts/change07/evidence.json').write_text('tampered\n')
            with self.assertRaisesRegex(ReliabilityError, 'historical evidence'):
                verify_inventory(before, root)


if __name__ == '__main__':
    unittest.main()
