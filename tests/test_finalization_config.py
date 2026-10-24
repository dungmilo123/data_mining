import json
import os
from pathlib import Path
import tempfile
import unittest

from reading_priority.data import sha256
from reading_priority.finalization.config import (FinalizationError, check_reference,
                                                  load_config, protocol_defaults,
                                                  validate_config)
from reading_priority.finalization.comparison import derive_modal_tuple
from reading_priority.finalization.io import (atomic_write, check_destination,
                                              scientific_payload)


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/finalization.json')

    def test_closed_configuration_and_four_candidates(self):
        self.assertEqual(set(self.config), set(protocol_defaults()))
        self.assertEqual([item['id'] for item in self.config['candidates']],
                         ['classical-char', 'semantic-krr-bge', 'historical-bge',
                          'historical-full'])
        self.assertEqual(self.config['populations']['confirmation'],
                         {'fit_rows': 2196, 'predict_rows': 298,
                          'reserved_rows': 298})
        self.assertEqual(self.config['populations']['submission'],
                         {'fit_rows': 2494, 'predict_rows': 596})

    def test_rejects_new_candidate_and_search_fields(self):
        changed = json.loads(json.dumps(self.config))
        changed['candidates'].append(dict(changed['candidates'][0], id='extra'))
        with self.assertRaises(FinalizationError):
            validate_config(changed)
        for field in ('grids', 'search', 'ablation', 'enrichment', 'abstracts'):
            changed = json.loads(json.dumps(self.config))
            changed[field] = {}
            with self.assertRaises(FinalizationError):
                validate_config(changed)

    def test_rejects_changed_historical_feature_block(self):
        changed = json.loads(json.dumps(self.config))
        changed['candidates'][3]['final_weights'] = {'mpnet': 0.5, 'bge': 0.5}
        with self.assertRaises(FinalizationError):
            validate_config(changed)

    def test_execution_claim_requires_receipt(self):
        changed = json.loads(json.dumps(self.config))
        changed['command_contract'][0]['claims_execution'] = True
        with self.assertRaises(FinalizationError):
            validate_config(changed)

    def test_modal_tuple_tie_breaks_by_fraction_then_lexical(self):
        choices = [
            {'outer_id': 'a', 'complete_tuple': ('A',), 'selection_fraction': 0.65,
             'canonical_id': 'A'},
            {'outer_id': 'b', 'complete_tuple': ('B',), 'selection_fraction': 0.70,
             'canonical_id': 'B'},
            {'outer_id': 'c', 'complete_tuple': ('B',), 'selection_fraction': 0.70,
             'canonical_id': 'B'},
            {'outer_id': 'd', 'complete_tuple': ('C',), 'selection_fraction': 0.75,
             'canonical_id': 'C'},
        ]
        result = derive_modal_tuple(choices)
        self.assertEqual(result['complete_tuple'], ('B',))
        self.assertEqual(result['frequency'], 2)
        tie = derive_modal_tuple([
            {'outer_id': 'a', 'complete_tuple': ('A',), 'selection_fraction': 0.70,
             'canonical_id': 'A'},
            {'outer_id': 'b', 'complete_tuple': ('B',), 'selection_fraction': 0.70,
             'canonical_id': 'B'},
        ])
        self.assertEqual(tie['complete_tuple'], ('A',))

    def test_protected_destinations_and_failed_write_preserve_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'out.json'
            target.write_bytes(b'old')
            with self.assertRaises(FinalizationError):
                check_destination(Path('datasets/train.csv'))
            before = Path('datasets/train.csv').read_bytes()
            with self.assertRaises(FinalizationError):
                atomic_write(Path('datasets/train.csv'), b'changed')
            self.assertEqual(Path('datasets/train.csv').read_bytes(), before)
            link = Path(directory) / 'link.json'
            link.symlink_to(Path('datasets/train.csv').resolve())
            with self.assertRaises(FinalizationError):
                check_destination(link)
            hard = Path(directory) / 'hard.json'
            os.link(Path('datasets/train.csv'), hard)
            with self.assertRaises(FinalizationError):
                check_destination(hard)
            atomic_write(target, b'new')
            self.assertEqual(target.read_bytes(), b'new')


class ReferenceTamperTests(unittest.TestCase):
    def test_tampered_reference_fixture_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'evidence.json'
            path.write_text('{"accepted": true}', encoding='utf-8')
            reference = {'path': str(path), 'sha256': sha256(path)}
            self.assertEqual(check_reference(reference, 'fixture'), path)
            path.write_text('{"accepted": false}', encoding='utf-8')
            with self.assertRaises(FinalizationError):
                check_reference(reference, 'fixture')


class ScientificPayloadTests(unittest.TestCase):
    def test_volatile_counters_do_not_change_identity(self):
        value = {'stable': [1, 2], 'runtime': {'wall_seconds': 1.0}}
        other = {'stable': [1, 2], 'runtime': {'wall_seconds': 999.0}}
        self.assertEqual(scientific_payload(value, ('runtime',)),
                         scientific_payload(other, ('runtime',)))
        self.assertNotEqual(value, other)
