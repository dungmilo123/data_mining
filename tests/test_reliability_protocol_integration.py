"""Real accepted-metadata checks; no new predictive fitting or rating analysis."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

from reading_priority.data import ROOT
from reading_priority.validation_reliability.config import defaults, read_json
from reading_priority.validation_reliability.config import ReliabilityError
from reading_priority.validation_reliability.io import json_bytes
from reading_priority.validation_reliability.partitions import load_partitions, weighted_assign
from reading_priority.validation_reliability.references import verify_references


class ReliabilityPartitionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.destination = ROOT / 'artifacts/change11/partitions-v1'
        if not (cls.destination / 'index.json').exists():
            raise unittest.SkipTest('Change 11 frozen metadata evidence not restored')
        cls.bundle = verify_references()
        cls.protocol = read_json(cls.destination / 'protocol.json')
        cls.records = load_partitions(cls.destination, cls.bundle, cls.protocol)
        cls.shift = read_json(cls.destination / 'shift.json')

    def test_exact_outer_inner_geometry_and_no_label_lookups(self):
        sentinel = Mock()
        sentinel.labels_for.side_effect = AssertionError('rating labels used in partition construction')
        bundle = replace(self.bundle, label_guard=sentinel)
        records = load_partitions(self.destination, bundle, self.protocol)
        self.assertEqual(sum(p['role'] == 'inner' for p in records), 15)
        for p in records:
            self.assertEqual(len(p['validation_ids']), 298)
            self.assertEqual(len(p['train_ids']), 1600 if p['role'] == 'inner' else 1898)
            self.assertEqual(p['proof']['merge_level'], 0)
            self.assertFalse(set(p['pool_ids']) & bundle.scope.reserved_ids)
        sentinel.labels_for.assert_not_called()

    def test_every_membership_byte_replays_from_reversed_metadata(self):
        for record in self.records:
            papers = self.bundle.scope.records(record['pool_ids'])
            targets = {(key.split(':')[0], int(key.split(':')[1])): value
                       for key, value in record['proof']['targets'].items()}
            train, validation, _ = weighted_assign(papers[::-1], targets, self.shift['weights'], record['seed'])
            self.assertEqual(json_bytes({'train': train, 'validation': validation}),
                             json_bytes({'train': record['train_ids'], 'validation': record['validation_ids']}))

    def test_metadata_and_source_drift_fail_before_any_predictive_access(self):
        papers = list(self.bundle.scope.papers)
        papers[0] = replace(papers[0], authors=papers[0].authors + ' changed')
        changed_scope = replace(self.bundle.scope, papers=tuple(papers))
        with self.assertRaisesRegex(ReliabilityError, 'metadata/source'):
            load_partitions(self.destination, replace(self.bundle, scope=changed_scope), self.protocol)
        protocol = {**self.protocol, 'source': {**self.protocol['source'], 'identity': 'changed'}}
        with self.assertRaisesRegex(ReliabilityError, 'source fingerprint'):
            load_partitions(self.destination, self.bundle, protocol)


if __name__ == '__main__':
    unittest.main()
