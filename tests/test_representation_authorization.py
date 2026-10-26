from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.deployment import generate, validate_authorization
from reading_priority.representation_inclusion.io import write_json as real_write
from reading_priority.representation_inclusion.protocol import seal


def context():
    return {'procedure': {'candidate': 'D', 'scientific_protocol_identity': 'science', 'model': 'pinned'},
            'qualification': {'identity': 'qualified', 'outcomes': {
                'D': {'outcome': 'Qualified'}, 'nested-selector': {'outcome': 'Qualified'}}},
            'recommendation': {'identity': 'recommendation', 'recommended_representation': 'D',
                               'nested_selector_passed': True},
            'protocol': {'scientific_protocol': {'identity': 'science'}},
            'journal': {'path': 'journal.json', 'sha256': 'journal'}, 'incumbent_csv_sha256': 'incumbent'}


def authority(value):
    return seal({'schema_version': 1, 'kind': 'explicit-human-representation-publication',
                 'scope': 'changed-representation', 'human_authorized': True,
                 'instruction': 'Fixture-only authority for synthetic D', 'procedure': value['procedure']})


class RepresentationAuthorizationTests(unittest.TestCase):
    def test_exact_scope_and_procedure_binding(self):
        value = context()
        validate_authorization(authority(value), value)
        for field in ('candidate', 'model', 'scientific_protocol_identity'):
            changed = deepcopy(value)
            changed['procedure'][field] = 'wrong'
            with self.assertRaises(RepresentationError):
                validate_authorization(authority(changed), value)
        for scope in ('policy-only', 'changed-inclusion-head', 'corrective-preflight'):
            changed = {k: v for k, v in authority(value).items() if k != 'identity'}
            changed['scope'] = scope
            with self.assertRaises(RepresentationError):
                validate_authorization(seal(changed), value)

    def test_absent_authority_refuses_before_any_deployment_callback_and_preserves_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'artifacts/change10/science'
            def write(path, document, run):
                return real_write(path, document, run, root=root)
            with patch('reading_priority.representation_inclusion.deployment.publication_context', return_value=context()), \
                    patch('reading_priority.representation_inclusion.deployment.sha256', return_value='journal'), \
                    patch('reading_priority.representation_inclusion.selection.write_json', write), \
                    patch('reading_priority.representation_inclusion.deployment.run_authorized',
                          side_effect=AssertionError('full labels/test extraction/fit reached')):
                refusal = generate(run)
                self.assertFalse(refusal['full_training_label_access'])
                self.assertEqual(refusal['test_extraction_rows'], 0)
                original = (run / 'submission-refusal.json').read_bytes()
                self.assertEqual(generate(run), refusal)
                self.assertEqual((run / 'submission-refusal.json').read_bytes(), original)
                with patch('reading_priority.representation_inclusion.deployment.read_json',
                           return_value=authority(context())):
                    with self.assertRaisesRegex(RepresentationError, 'fresh namespace'):
                        generate(run, scientific_run=root / 'other-science', authorization_path='later.json')
                self.assertEqual((run / 'submission-refusal.json').read_bytes(), original)
            self.assertFalse((run / 'generation').exists())
            self.assertFalse((run / 'submissions').exists())

    def test_stale_and_wrong_scope_records_publish_refusal_before_full_data(self):
        records = []
        for scope in ('policy-only', 'changed-inclusion-head', 'corrective-preflight'):
            row = {k: v for k, v in authority(context()).items() if k != 'identity'}
            row['scope'] = scope
            records.append(seal(row))
        changed = context()
        changed['procedure']['scientific_protocol_identity'] = 'stale'
        records.append(authority(changed))
        for n, record in enumerate(records):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run = root / 'artifacts/change10/refused'
                def write(path, document, run):
                    return real_write(path, document, run, root=root)
                with patch('reading_priority.representation_inclusion.deployment.publication_context', return_value=context()), \
                        patch('reading_priority.representation_inclusion.deployment.sha256', return_value='journal'), \
                        patch('reading_priority.representation_inclusion.deployment.read_json', return_value=record), \
                        patch('reading_priority.representation_inclusion.selection.write_json', write), \
                        patch('reading_priority.representation_inclusion.deployment.run_authorized',
                              side_effect=AssertionError('full-data path reached')):
                    self.assertEqual(generate(run, authorization_path='fixture.json')['challenger_outputs'], 0)
