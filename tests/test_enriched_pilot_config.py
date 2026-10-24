import copy
import unittest

from reading_priority.enriched_pilot.config import (PilotError, check_reference,
                                                   load_config, validate_config)


class EnrichedPilotConfigTests(unittest.TestCase):
    def setUp(self):
        self.config, self.checksum = load_config('experiments/enriched_pilot.json')

    def test_frozen_protocol_identity(self):
        self.assertEqual(self.config['protocol_version'], 'enriched-reading-pilot-v1')
        self.assertEqual(len(self.checksum), 64)
        self.assertEqual(self.config['outer_order'][0], 'development-matched-0')
        self.assertEqual(self.config['outer_order'][-1], 'development-general-104')
        self.assertEqual(self.config['title_bge']['family_id'], 'kernel-ridge/bge')
        self.assertEqual(self.config['enriched_bge']['estimator'], 'kernel-ridge')
        self.assertEqual(self.config['enriched_tfidf_ridge']['estimator']['alpha'], 1)
        self.assertEqual(self.config['decision_rules']['primary_comparison'],
                         'enriched_bge_minus_title_bge')

    def test_rejects_protocol_changes(self):
        changed = copy.deepcopy(self.config)
        changed['title_bge']['family_id'] = 'ridge/bge'
        with self.assertRaises(PilotError):
            validate_config(changed)
        changed = copy.deepcopy(self.config)
        changed['enriched_bge']['policy']['fraction'] = '0.65'
        with self.assertRaises(PilotError):
            validate_config(changed)
        changed = copy.deepcopy(self.config)
        changed['decision_rules']['meaningful_matched_gain'] = 0.001
        with self.assertRaises(PilotError):
            validate_config(changed)
        changed = copy.deepcopy(self.config)
        changed['inference']['batch_size'] = 64
        with self.assertRaises(PilotError):
            validate_config(changed)

    def test_rejects_reference_drift(self):
        changed = copy.deepcopy(self.config)
        changed['references']['snapshot_index']['sha256'] = '0' * 64
        validate_config(changed)
        with self.assertRaises(PilotError):
            check_reference(changed['references']['snapshot_index'], 'snapshot_index')
