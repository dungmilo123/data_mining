import copy
import unittest

from reading_priority.enriched_pilot.config import load_config
from reading_priority.enriched_pilot.snapshot import (
    _check_text, build_development_pool, validate_snapshot, venue_counts)


class EnrichedSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/enriched_pilot.json')
        cls.snapshot = validate_snapshot(cls.config)
        cls.pool = build_development_pool(cls.config, snapshot=cls.snapshot)

    def test_development_pool_is_exact_and_reserved_free(self):
        self.assertEqual(len(self.pool.ids), 2196)
        self.assertEqual(len(self.pool.usable_ids), 1028)
        self.assertEqual(len(self.pool.fallback_ids), 1168)
        self.assertEqual(self.pool.ids, tuple(sorted(self.pool.ids)))
        self.assertEqual(self.pool.feature_input_identity,
                         self.config['expected_identities']['feature_input_identity'])
        self.assertEqual(self.pool.snapshot_provenance_identity,
                         self.config['expected_identities']['snapshot_provenance_identity'])
        self.assertFalse(set(self.pool.ids) & set(
            record['id'] for record in self.snapshot['manifest']['papers']
            if record['dataset'] == 'test'))

    def test_text_serialization_and_venue_missingness(self):
        usable = next(paper for paper in self.pool.papers if paper.usable_abstract)
        fallback = next(paper for paper in self.pool.papers if not paper.usable_abstract)
        self.assertEqual(usable.text, usable.title + '\n\n' + usable.abstract_text)
        self.assertEqual(fallback.text, fallback.title)
        counts = venue_counts(self.pool, self.config['diagnostic_venues'])
        self.assertEqual(counts['lpnmr']['usable'], 0)
        self.assertEqual(counts['lpnmr']['n'], 97)
        self.assertEqual(counts['lics']['usable'], 373)

    def test_changed_text_is_rejected(self):
        paper = next(paper for paper in self.pool.papers if paper.usable_abstract)
        record = {
            'id': paper.id, 'fallback_serializer': self.config['enriched_text']['serializer'],
            'usable_abstract': True, 'fallback_text': paper.text,
            'abstract_text': paper.abstract_text + ' changed',
        }
        with self.assertRaisesRegex(Exception, 'fallback text differs'):
            _check_text(record, paper.title, self.config)

    def test_snapshot_identity_mismatch_is_rejected(self):
        changed = copy.deepcopy(self.config)
        changed['expected_identities']['feature_input_identity'] = '0' * 64
        with self.assertRaisesRegex(Exception, 'feature-input identity'):
            validate_snapshot(changed)
