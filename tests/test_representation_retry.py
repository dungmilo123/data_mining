from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from reading_priority.representation_inclusion.config import RepresentationError, protocol_defaults
from reading_priority.representation_inclusion.protocol import seal
from reading_priority.representation_inclusion.retry import (
    evidence_inventory, retry_authorization, verify_prior_evidence)


class CorrectiveRetryTests(unittest.TestCase):
    def test_preparation_forwards_authority_into_the_new_seal_before_writing(self):
        from reading_priority.representation_inclusion.protocol import prepare, verify_seal
        titles = tuple(sorted((str(i), f'Distinct original title {i}') for i in range(2196)))
        scope = SimpleNamespace(titles=titles, identity='population')
        authority = seal({'additional_qwen_rows': 48})
        with tempfile.TemporaryDirectory() as directory, \
                patch('reading_priority.representation_inclusion.io.inventory', return_value={}), \
                patch('reading_priority.representation_inclusion.io.verify_inventory'), \
                patch('reading_priority.representation_inclusion.io.source_identity', return_value={}), \
                patch('reading_priority.representation_inclusion.io.write_json') as write, \
                patch('reading_priority.representation_inclusion.references.verify_references',
                      return_value=({'context': object()}, {}, {'passed': True, 'identity': 'refs'})), \
                patch('reading_priority.representation_inclusion.population.DevelopmentScope.from_context',
                      return_value=scope):
            plan = prepare(protocol_defaults(), 'checksum', Path(directory) / 'fresh',
                           corrective_retry=authority)
            verify_seal(plan)
            self.assertEqual(plan['corrective_retry'], authority)
            self.assertEqual(write.call_args_list[-1].args[1], plan)

    def test_exact_single_retry_budget_without_scientific_or_deployment_changes(self):
        config = protocol_defaults()
        plan = seal({'configuration': config})
        qwen = seal({'candidate': 'D', 'encodes': 48, 'passed': True})
        inventory = seal({'files': {}, 'namespaces': []})
        authority = retry_authorization(config, plan, qwen, inventory)
        self.assertEqual(authority['additional_smoke_rows'], {'A': 0, 'B': 0, 'C': 0, 'D': 48})
        self.assertEqual(authority['cumulative_smoke_ceiling']['D'], 96)
        self.assertEqual(authority['max_corrective_attempts'], 1)
        self.assertFalse(authority['changed_representation_deployment_authorized'])
        self.assertFalse(authority['kaggle_authorized'])
        self.assertEqual(config, protocol_defaults())
        for rows in (0, 47, 49, 96):
            with self.assertRaises(RepresentationError):
                retry_authorization(config, plan, seal({'candidate': 'D', 'encodes': rows,
                                                        'passed': True}), inventory)

    def test_prior_snapshot_detects_mutation_addition_and_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            namespace = root / 'artifacts/change10/smoke-v1'
            namespace.mkdir(parents=True)
            path = namespace / 'receipt.json'
            path.write_bytes(b'original evidence')
            before = evidence_inventory(root)
            self.assertEqual(verify_prior_evidence(before, root), before)
            path.write_bytes(b'changed evidence')
            with self.assertRaises(RepresentationError):
                verify_prior_evidence(before, root)
            path.write_bytes(b'original evidence')
            extra = namespace / 'extra.json'
            extra.write_bytes(b'extra')
            with self.assertRaises(RepresentationError):
                verify_prior_evidence(before, root)
            extra.unlink()
            path.unlink()
            with self.assertRaises(RepresentationError):
                verify_prior_evidence(before, root)
