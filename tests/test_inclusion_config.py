import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.inclusion_head.config import (FAMILIES, InclusionError,
                                                    NON_INCUMBENT_IDS, REGISTRY,
                                                    REGISTRY_BY_ID, load_config,
                                                    protocol_defaults, validate_config)
from reading_priority.inclusion_head.estimators import (candidate_feasibility,
                                                        tree_feasibility)


class InclusionConfigTests(unittest.TestCase):
    def test_repository_config_is_exact_and_registry_is_bounded(self):
        config, checksum = load_config(Path('experiments/inclusion.json'))
        self.assertEqual(config, protocol_defaults())
        self.assertEqual(len(checksum), 64)
        self.assertEqual(len(REGISTRY), 24)
        self.assertEqual(len(NON_INCUMBENT_IDS), 23)
        self.assertEqual([row['family'] for row in REGISTRY].count('A'), 1)
        self.assertEqual([row['family'] for row in REGISTRY].count('B'), 12)
        self.assertEqual([row['family'] for row in REGISTRY].count('C'), 4)
        self.assertEqual([row['family'] for row in REGISTRY].count('D'), 6)
        self.assertEqual([row['family'] for row in REGISTRY].count('E'), 1)
        self.assertEqual(config['budget']['total_units'], 960)
        self.assertEqual(config['budget']['planned_base_fits'], 3680)
        self.assertEqual(config['policy']['fraction'], '0.70')
        self.assertEqual(config['policy']['gain_weight'], 0.75)
        self.assertEqual(config['qualification']['promotion']['matched_mean_delta_min'], 0.003)
        self.assertFalse(config['authorization']['changed_inclusion_head'])

    def test_undeclared_model_parameter_calibration_and_stage_are_rejected(self):
        base = protocol_defaults()
        mutations = []
        changed = json.loads(json.dumps(base)); changed['model']['encoder']['model'] = 'other'
        mutations.append(changed)
        changed = json.loads(json.dumps(base)); changed['candidates'][1]['parameters']['C'] = 0.02
        mutations.append(changed)
        changed = json.loads(json.dumps(base)); changed['calibration']['folds'] = 4
        mutations.append(changed)
        changed = json.loads(json.dumps(base)); changed['stages'].append('new-stage')
        mutations.append(changed)
        changed = json.loads(json.dumps(base)); changed['policy']['fraction'] = '0.71'
        mutations.append(changed)
        changed = json.loads(json.dumps(base)); changed['candidates'].append(
            {'id': 'Z', 'family': 'Z'})
        mutations.append(changed)
        for changed in mutations:
            with self.subTest(changed=changed.get('policy', changed.get('calibration'))):
                with self.assertRaises(InclusionError):
                    validate_config(changed)

    def test_explicit_changed_head_authorization_is_accepted_and_invalid_scope_rejected(self):
        from copy import deepcopy
        authorized = deepcopy(protocol_defaults())
        authorized['authorization'] = {
            'changed_inclusion_head': True,
            'scope': 'changed-inclusion-head',
            'source': 'explicit user direction',
            'note': 'authorized deployment',
        }
        validate_config(authorized)
        repository, _ = load_config(Path('experiments/inclusion-authorized.json'))
        self.assertTrue(repository['authorization']['changed_inclusion_head'])
        invalid = deepcopy(authorized)
        invalid['authorization']['scope'] = 'policy-only'
        with self.assertRaisesRegex(InclusionError, 'scope'):
            validate_config(invalid)

    def test_load_config_rejects_duplicate_fields_and_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text('{"version": 1, "version": 2}', encoding='utf-8')
            with self.assertRaisesRegex(InclusionError, 'duplicate JSON field'):
                load_config(path)
            with self.assertRaisesRegex(InclusionError, 'cannot read'):
                load_config(Path(directory) / 'missing.json')

    def test_candidate_feasibility_and_tree_refusal(self):
        config = protocol_defaults()
        status = candidate_feasibility(config)
        self.assertTrue(all(row['feasible'] for row in status.values()))
        tree = REGISTRY_BY_ID['E']
        self.assertTrue(tree_feasibility(1600, tree)['feasible'])
        self.assertFalse(tree_feasibility(10, tree)['feasible'])


if __name__ == '__main__':
    unittest.main()
