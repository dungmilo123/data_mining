import copy
import unittest

from reading_priority.historical_ensemble.config import (EnsembleError,
                                                         check_reference, load_config)
from reading_priority.historical_ensemble.protocol import _validate_krr_row
from reading_priority.semantic import load_config as load_semantic_config, load_protocol, read_json


class HistoricalProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/ensemble.json')
        cls.semantic_config, cls.semantic_checksum = load_semantic_config(
            check_reference(cls.config['references']['semantic_config'], 'semantic_config'))
        cls.context = load_protocol(cls.semantic_config)
        cls.results = read_json(check_reference(
            cls.config['references']['semantic_results'], 'semantic_results'))
        cls.family = next(item for item in cls.results['families']
                          if item['family_id'] == 'kernel-ridge/bge')
        cls.row = copy.deepcopy(cls.family['outer_results'][0])

    def test_saved_krr_row_replays_exactly(self):
        _validate_krr_row(copy.deepcopy(self.row), self.context, self.semantic_config)
        self.assertEqual(self.row['role'], 'development-matched')
        self.assertEqual(self.row['n_validation'], 298)

    def test_policy_id_and_priority_drift_fail(self):
        broken = copy.deepcopy(self.row)
        broken['choice']['policy_id'] = 'different'
        with self.assertRaises(EnsembleError):
            _validate_krr_row(broken, self.context, self.semantic_config)
        broken = copy.deepcopy(self.row)
        broken['primary_priorities'][0][1] += 1
        with self.assertRaises(EnsembleError):
            _validate_krr_row(broken, self.context, self.semantic_config)

    def test_prediction_id_and_metric_drift_fail(self):
        broken = copy.deepcopy(self.row)
        broken['predictions']['ids'] = list(reversed(broken['predictions']['ids']))
        with self.assertRaises(EnsembleError):
            _validate_krr_row(broken, self.context, self.semantic_config)
        broken = copy.deepcopy(self.row)
        broken['primary_metrics']['score'] += 1e-6
        with self.assertRaises(EnsembleError):
            _validate_krr_row(broken, self.context, self.semantic_config)

    def test_reference_means_are_exact(self):
        scores = [row['primary_metrics']['score'] for row in self.family['outer_results']
                  if row['role'] == 'development-matched']
        self.assertAlmostEqual(sum(scores) / len(scores),
                               self.config['expected_reference_means']
                               ['accepted-krr-bge']['development-matched']['score'],
                               places=12)


if __name__ == '__main__':
    unittest.main()
