from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.protocol import seal
from reading_priority.representation_inclusion.submission import independent_validation


class IndependentRepresentationCSVTests(unittest.TestCase):
    def fixture(self):
        ids = tuple(str(1000 + n) for n in range(596))
        gain = {i: n / 596 for n, i in enumerate(ids)}
        probability = dict.fromkeys(ids, .5)
        priorities = {i: max(0, n - 177) for n, i in enumerate(ids)}
        payload = ('id,priority\n' + ''.join(f'{i},{priorities[i]}\n' for i in sorted(ids))).encode()
        binding = {'candidate': 'synthetic-D', 'authorization_identity': 'fixture'}
        provenance = seal({'binding': binding, 'csv_sha256': hashlib.sha256(payload).hexdigest()})
        return ids, gain, probability, payload, binding, provenance

    def test_independent_disk_reconstruction_with_producer_disabled(self):
        ids, gain, probability, payload, binding, provenance = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'submission.csv'
            path.write_bytes(payload)
            with patch('reading_priority.inclusion_head.policy.apply', side_effect=AssertionError('producer called')):
                result = independent_validation(path, ids, gain, probability, provenance, binding)
            self.assertEqual(result['selected'], 418)
            self.assertEqual(result['zero'], 178)

    def test_corrupt_header_ids_priorities_mask_order_provenance_and_checksum_fail(self):
        ids, gain, probability, payload, binding, provenance = self.fixture()
        variants = [payload.replace(b'id,priority', b'priority,id', 1),
                    payload.replace(b'1001,0', b'1000,0', 1),
                    payload.replace(b'1001,0', b'unknown,0', 1),
                    payload.replace(b'1001,0', b'1001,nan', 1),
                    payload.replace(b'1001,0', b'1001,inf', 1),
                    payload.replace(b'1001,0', b'1001,-1', 1),
                    payload.replace(b'1178,1', b'1178,2', 1),
                    payload.replace(b'1001,0', b'1001,1', 1).replace(b'1178,1', b'1178,0', 1),
                    payload.replace(b'1178,1\n1179,2', b'1178,2\n1179,1', 1),
                    payload.replace(b'\n', b'\r\n')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'submission.csv'
            for changed in variants:
                path.write_bytes(changed)
                # Recompute the checksum so shape/mask/order corruption cannot
                # hide behind a merely stale byte digest.
                current = seal({'binding': binding, 'csv_sha256': hashlib.sha256(changed).hexdigest()})
                with self.assertRaises(RepresentationError):
                    independent_validation(path, ids, gain, probability, current, binding)
            path.write_bytes(payload)
            changed = deepcopy(binding); changed['candidate'] = 'wrong encoder'
            with self.assertRaises(RepresentationError):
                independent_validation(path, ids, gain, probability,
                                       seal({'binding': changed, 'csv_sha256': hashlib.sha256(payload).hexdigest()}), binding)
            with self.assertRaises(RepresentationError):
                independent_validation(path, ids, gain, probability, provenance, binding, expected_sha256='0' * 64)
