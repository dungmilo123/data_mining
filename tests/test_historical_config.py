import copy
import inspect
import unittest

from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

from reading_priority.historical_ensemble.config import (EnsembleError,
                                                         load_config,
                                                         protocol_defaults,
                                                         validate_config)


class HistoricalConfigTests(unittest.TestCase):
    def test_declared_six_configurations_and_coverage(self):
        config = protocol_defaults()
        self.assertEqual(len(config['configurations']), 6)
        self.assertEqual(config['coverage']['primary_cells'], 60)
        self.assertEqual(config['coverage']['unique_fits_total'], 80)
        self.assertEqual([item['id'] for item in config['configurations']],
                         ['classical-historical-policy', 'bge-only', 'mpnet-only',
                          'ensemble-full', 'ensemble-no-authors', 'ensemble-no-lexical'])
        self.assertNotIn('grids', config)
        self.assertNotIn('search', config)

    def test_repository_configuration_loads(self):
        config, checksum = load_config('experiments/ensemble.json')
        self.assertEqual(len(checksum), 64)
        self.assertEqual(config['protocol_version'], 'historical-ensemble-fixed-v1')
        self.assertEqual(config['targets']['rating'], 'Label (integer 1..5)')
        self.assertEqual(config['targets']['inclusion'], '1[Label>1] (integer 0/1)')
        self.assertFalse(config['targets']['normalized_gain_used_as_target'])

    def test_malformed_settings_and_search_dimensions_rejected(self):
        cases = []
        missing = protocol_defaults()
        del missing['policy']
        cases.append(missing)
        grid = protocol_defaults()
        grid['grids'] = {'alpha': [1, 10]}
        cases.append(grid)
        extra = protocol_defaults()
        extra['configurations'][0]['keep_grid'] = [0.5, 0.6]
        cases.append(extra)
        wrong = protocol_defaults()
        wrong['heads']['mpnet_svr']['C'] = 16
        cases.append(wrong)
        target = protocol_defaults()
        target['targets']['rating'] = '(Label-1)/4'
        cases.append(target)
        for value in cases:
            with self.assertRaises(EnsembleError):
                validate_config(value)

    def test_unsupported_encoder_and_reference_drift_rejected(self):
        config = protocol_defaults()
        config['encoders']['bge']['revision'] = '0' * 40
        with self.assertRaises(EnsembleError):
            validate_config(config)
        config = protocol_defaults()
        config['references']['semantic_results']['sha256'] = '0' * 64
        with self.assertRaises(EnsembleError):
            validate_config(config)
        config = protocol_defaults()
        config['outer_order'] = config['outer_order'][:-1]
        with self.assertRaises(EnsembleError):
            validate_config(config)

    def test_recorded_defaults_match_reference_calls(self):
        config = protocol_defaults()
        ridge = Ridge().get_params()
        for key, value in config['heads']['lexical_ridge']['settings'].items():
            if key in ('fit_intercept', 'copy_X', 'max_iter', 'tol', 'positive',
                       'random_state'):
                self.assertEqual(ridge[key], value, key)
        svr = SVR().get_params()
        for key, value in config['heads']['mpnet_svr']['settings'].items():
            self.assertEqual(svr[key], value, key)
        krr = KernelRidge().get_params()
        for key, value in config['heads']['mpnet_inclusion_krr']['settings'].items():
            if key in ('gamma', 'degree', 'coef0'):
                self.assertEqual(krr[key], value, key)
        self.assertEqual(config['heads']['lexical_ridge']['alpha'], 1.0)
        self.assertEqual(config['heads']['mpnet_svr']['C'], 4.0)
        self.assertEqual(config['heads']['mpnet_svr']['epsilon'], 0.3)
        self.assertEqual(config['heads']['mpnet_inclusion_krr']['alpha'], 0.1)
        self.assertEqual(config['heads']['bge_mixed_krr']['alpha'], 1.0)

    def test_weights_and_ablation_semantics_are_frozen(self):
        config = protocol_defaults()
        self.assertEqual(config['combinations']['final_weights'],
                         {'mpnet': 0.25, 'bge': 0.75})
        self.assertEqual(config['policy']['gain_weight'], 0.8)
        self.assertEqual(config['policy']['keep'], 0.65)
        self.assertEqual(config['features']['variants']['no-authors']['lexical_authors'], False)
        self.assertEqual(config['features']['variants']['no-authors']['kernel_authors'], False)
        self.assertEqual(config['features']['variants']['no-lexical']['lexical_title'], False)
        self.assertEqual(config['features']['variants']['no-lexical']['kernel_title'], False)
        self.assertEqual(config['features']['variants']['full']['lexical_authors_scale'], 0.4)
        self.assertEqual(config['features']['variants']['full']['lexical_metadata_scale'], 0.3)
        self.assertEqual(config['features']['variants']['full']['semantic_metadata_scale'], 0.1)


if __name__ == '__main__':
    unittest.main()
