from copy import deepcopy
import unittest

from reading_priority.data import ROOT
from reading_priority.validation_reliability.config import ReliabilityError, defaults, load_config, validate_config


class ReliabilityConfigTests(unittest.TestCase):
    def test_checked_in_configuration_is_closed_and_135_fits(self):
        config, checksum = load_config(ROOT / 'experiments/reliability.json')
        self.assertEqual(config, defaults())
        self.assertEqual(len(checksum), 64)
        self.assertEqual(config['models']['max_predictive_fits'], 135)
        self.assertEqual(config['models']['inner_heads'], ['p', 'c'])

    def test_scientific_expansion_and_geometry_drift_rejected(self):
        mutations = [
            ('features', None, ['authors']), ('domain', 'C', 1),
            ('domain', 'training_weights', True), ('domain', 'clusters', 9),
            ('partitions', 'year_buckets', [[2016, 2026]]),
            ('partitions', 'outer_seeds', [1, 2, 3, 4, 5]),
            ('partitions', 'validation', 596), ('partitions', 'outer_train', 1600),
            ('partitions', 'inner_train', 1898), ('models', 'c_grid', [{'alpha': 100, 'gamma': 2}]),
            ('models', 'inner_heads', ['g', 'p', 'c']), ('models', 'max_predictive_fits', 150),
            ('policy', 'fraction', '0.65'), ('qualification', 'test_aware_mean_min', 0.003),
            ('bootstrap', 'qualifying', True), ('deployment', None, True)]
        for section, field, value in mutations:
            with self.subTest(section=section, field=field):
                changed = deepcopy(defaults())
                if field is None:
                    changed[section] = value
                else:
                    changed[section][field] = value
                with self.assertRaises(ReliabilityError):
                    validate_config(changed)
        changed = defaults()
        changed['extra'] = 1
        with self.assertRaises(ReliabilityError):
            validate_config(changed)


if __name__ == '__main__':
    unittest.main()
