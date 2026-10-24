import copy
import unittest

from reading_priority.abstract_enrichment.config import (
    DOCUMENTATION, REFERENCES, EnrichmentError, load_config,
    protocol_defaults, validate_config)


class AbstractConfigTests(unittest.TestCase):
    def test_repository_configuration_is_closed_and_loads(self):
        config, checksum = load_config('experiments/abstracts.json')
        self.assertEqual(len(checksum), 64)
        self.assertEqual(config['protocol_version'],
                         'abstract-enrichment-feasibility-v1')
        self.assertEqual(config['matching']['policy'], 'abstract-match-v1')
        self.assertEqual(config['content']['fallback_serializer'],
                         'title-or-title-abstract-v1')
        self.assertEqual(config['review']['state'], 'awaiting-review')
        self.assertFalse(config['review']['phase4_authorized'])
        self.assertNotIn('models', config)
        self.assertNotIn('encoders', config)
        self.assertNotIn('grids', config)

    def test_unknown_fields_and_execution_options_are_rejected(self):
        base = protocol_defaults()
        cases = []
        unknown = copy.deepcopy(base)
        unknown['extra'] = True
        cases.append(unknown)
        models = copy.deepcopy(base)
        models['models'] = {'ridge': {'alpha': [1, 10]}}
        cases.append(models)
        encoders = copy.deepcopy(base)
        encoders['matching']['encoder'] = 'BAAI/bge-base-en-v1.5'
        cases.append(encoders)
        fitting = copy.deepcopy(base)
        fitting['budgets']['fitting'] = {'enabled': True}
        cases.append(fitting)
        grid = copy.deepcopy(base)
        grid['matching']['grids'] = [0.1, 0.2]
        cases.append(grid)
        for value in cases:
            with self.assertRaises(EnrichmentError):
                validate_config(value)

    def test_invalid_budgets_are_rejected(self):
        base = protocol_defaults()
        cases = []
        workers = copy.deepcopy(base)
        workers['budgets']['workers'] = 2
        cases.append(workers)
        rate = copy.deepcopy(base)
        rate['budgets']['requests_per_second'] = 0
        cases.append(rate)
        attempts = copy.deepcopy(base)
        attempts['budgets']['max_attempts_per_query'] = 0
        cases.append(attempts)
        routes = copy.deepcopy(base)
        routes['budgets']['max_routes_per_paper'] = 4
        cases.append(routes)
        ceiling = copy.deepcopy(base)
        ceiling['budgets']['daily_cost_ceiling_usd']['anonymous'] = 1.0
        cases.append(ceiling)
        runtime = copy.deepcopy(base)
        runtime['budgets']['active_invocation_seconds'] = 0
        cases.append(runtime)
        for value in cases:
            with self.assertRaises(EnrichmentError):
                validate_config(value)

    def test_reference_and_documentation_drift_are_rejected(self):
        base = protocol_defaults()
        base['references']['train_csv']['sha256'] = '0' * 64
        with self.assertRaises(EnrichmentError):
            validate_config(base)
        base = protocol_defaults()
        base['source']['documentation']['work_object']['sha256'] = '0' * 64
        with self.assertRaises(EnrichmentError):
            validate_config(base)
        base = protocol_defaults()
        base['source']['documentation']['pricing']['url'] = 'https://example.org'
        with self.assertRaises(EnrichmentError):
            validate_config(base)

    def test_claims_and_review_gate_are_frozen(self):
        base = protocol_defaults()
        base['review']['phase4_authorized'] = True
        with self.assertRaises(EnrichmentError):
            validate_config(base)
        base = protocol_defaults()
        base['review']['state'] = 'reviewed'
        with self.assertRaises(EnrichmentError):
            validate_config(base)
        base = protocol_defaults()
        base['claim_limits']['final_performance'] = '0.99'
        with self.assertRaises(EnrichmentError):
            validate_config(base)
        base = protocol_defaults()
        base['claim_limits']['no_kaggle_action'] = False
        with self.assertRaises(EnrichmentError):
            validate_config(base)

    def test_documented_hashes_and_reference_names_are_exact(self):
        config = protocol_defaults()
        self.assertEqual(config['source']['documentation'], DOCUMENTATION)
        self.assertEqual(config['references'], REFERENCES)
        self.assertEqual(len(REFERENCES), 18)


if __name__ == '__main__':
    unittest.main()
