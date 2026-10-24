import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reading_priority.historical_ensemble.cache import HistoricalCache
from reading_priority.historical_ensemble.config import check_reference, load_config
from reading_priority.historical_ensemble.pipeline import fit_all
from reading_priority.historical_ensemble.protocol import load_embedding_store
from reading_priority.historical_ensemble.runner import run_outer
from reading_priority.historical_ensemble.verification import synthetic_setup
from reading_priority.classical import FinalLabelAccessError
from reading_priority.semantic import (development_records,
                                       load_config as load_semantic_config, load_protocol)
from reading_priority.splits import fingerprint


class _TrackingGuard:
    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def labels_for(self, ids):
        ids = tuple(ids)
        self.calls.append(ids)
        return self.inner.labels_for(ids)


class HistoricalRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/ensemble.json')
        cls.semantic_config, _ = load_semantic_config(
            check_reference(cls.config['references']['semantic_config'], 'semantic_config'))
        cls.context = load_protocol(cls.semantic_config)
        cls.store, _, _, _, _ = load_embedding_store(
            cls.config, cls.checksum, cls.context, verify_models=False)
        cls.outer = next(part for part in cls.context.manifest['partitions']
                         if part['id'] == 'development-matched-0')
        labels = cls.context.guard.labels_for(cls.outer['train_ids'])
        n = len(cls.outer['validation_ids'])
        cls.classical_row = {
            'outer_id': cls.outer['id'], 'role': cls.outer['role'],
            'training_ids': list(cls.outer['train_ids']),
            'training_fingerprint': fingerprint({'train_ids': cls.outer['train_ids'],
                                                 'labels': labels}),
            'predictions': {'ids': list(cls.outer['validation_ids']),
                            'expected_gain': [0.5] * n,
                            'p_positive': [0.5] * n},
            'chosen_hyperparameter': 1, 'chosen_policy_id': 'all',
        }
        cls.references = {'reference_streams': [
            {'id': 'accepted-classical', 'rows': [cls.classical_row]}]}

    def test_one_outer_six_configurations_and_eight_shared_fits(self):
        result = run_outer(self.context, self.outer, self.store, self.config,
                           self.references)
        self.assertEqual([row['config_id'] for row in result['rows']],
                         ['classical-historical-policy', 'bge-only', 'mpnet-only',
                          'ensemble-full', 'ensemble-no-authors', 'ensemble-no-lexical'])
        self.assertEqual(result['fits']['actual_model_fits'], 8)
        self.assertEqual(result['fits']['by_component']['fitted'],
                         {'lexical_ridge': 3, 'mpnet_svr': 1,
                          'mpnet_inclusion_krr': 1, 'bge_mixed_krr': 3})
        for row in result['rows']:
            self.assertEqual(row['n_validation'], 298)
            self.assertEqual(len(row['selection']['selected_ids']), 194)

    def test_label_access_order_and_perturbation(self):
        tracking = _TrackingGuard(self.context.guard)
        context = dataclasses.replace(self.context, guard=tracking)
        first = run_outer(context, self.outer, self.store, self.config, self.references)
        self.assertEqual(tracking.calls[0], tuple(self.outer['train_ids']))
        self.assertEqual(tracking.calls[1], tuple(self.outer['validation_ids']))
        self.assertEqual(len(tracking.calls), 2)
        self.assertFalse(set(tracking.calls[0]) & set(self.outer['validation_ids']))
        # Perturbing reporting labels cannot change features/utilities/selection.
        class Perturbed:
            def labels_for(self, ids):
                values = dict(self.inner.labels_for(ids))
                return {identity: (1 if value == 5 else 5 if value == 1 else value)
                        if identity in set(self.validation) else value
                        for identity, value in values.items()}
            def __init__(self, inner, validation):
                self.inner = inner
                self.validation = validation
        perturbed_context = dataclasses.replace(
            self.context,
            guard=Perturbed(self.context.guard, set(self.outer['validation_ids'])))
        second = run_outer(perturbed_context, self.outer, self.store, self.config,
                           self.references)
        for left, right in zip(first['rows'], second['rows']):
            self.assertEqual(left['predictions']['ids'], right['predictions']['ids'])
            self.assertEqual(left['predictions']['rating'], right['predictions']['rating'])
            self.assertEqual(left['predictions']['inclusion'],
                             right['predictions']['inclusion'])
            self.assertEqual(left['selection']['selected_ids'],
                             right['selection']['selected_ids'])
            self.assertEqual(left['selection']['priority'], right['selection']['priority'])

    def test_protected_and_test_requests_fail_before_fitting(self):
        reserved = sorted(self.context.reserved)[0]
        with self.assertRaises(Exception):
            development_records(self.context, [reserved])
        reserved_partition = next(part for part in self.context.manifest['partitions']
                                  if part['role'] == 'reserved-final')
        with self.assertRaises(Exception):
            run_outer(self.context, reserved_partition, self.store, self.config,
                      self.references)
        with self.assertRaises(FinalLabelAccessError):
            self.context.guard.labels_for([reserved])


class SyntheticCacheResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/ensemble.json')
        cls.setup = synthetic_setup()
        cls.outer = {'id': 'synthetic', 'role': 'development-matched',
                     'train_ids': list(cls.setup['train_ids']),
                     'validation_ids': list(cls.setup['test_ids'])}
        cls.identity = {
            'embedding_identity': cls.setup['store'].identity,
            'embedding_payload': cls.setup['store'].payload_identity,
            'source_manifest_fingerprint': 'synthetic-source',
            'configuration_checksum': 'synthetic-config',
        }

    def fit(self, cache):
        return fit_all(self.setup['train_views'], self.setup['test_views'],
                       self.setup['labels'], self.setup['store'], self.config,
                       cache=cache, outer=self.outer)

    def test_complete_replay_loads_every_unit_without_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = HistoricalCache(Path(tmp) / 'cache', self.identity, self.config)
            first = self.fit(cache)
            self.assertEqual(first['actual_model_fits'], 8)
            cache = HistoricalCache(Path(tmp) / 'cache', self.identity, self.config)
            with patch('reading_priority.historical_ensemble.pipeline.fit_lexical_ridge',
                       side_effect=AssertionError('fit')), \
                 patch('reading_priority.historical_ensemble.pipeline.fit_mpnet_svr',
                       side_effect=AssertionError('fit')), \
                 patch('reading_priority.historical_ensemble.pipeline.fit_mpnet_inclusion_krr',
                       side_effect=AssertionError('fit')), \
                 patch('reading_priority.historical_ensemble.pipeline.fit_bge_mixed_krr',
                       side_effect=AssertionError('fit')), \
                 patch('reading_priority.historical_ensemble.pipeline.HistoricalFeatures',
                       side_effect=AssertionError('feature fit')):
                second = self.fit(cache)
            self.assertEqual(second['actual_model_fits'], 0)
            self.assertEqual(second['loaded_model_units'], 8)
            self.assertEqual(second['feature_fits'], {})
            self.assertEqual(first['variants']['full']['final'],
                             second['variants']['full']['final'])

    def test_interruption_preserves_complete_units_and_resume_fits_only_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = HistoricalCache(Path(tmp) / 'cache', self.identity, self.config)
            counter = [0]
            original = HistoricalCache.save
            def interrupted(self, *args, **kwargs):
                result = original(self, *args, **kwargs)
                counter[0] += 1
                if counter[0] == 3:
                    raise OSError('planned interruption')
                return result
            with patch.object(HistoricalCache, 'save', interrupted):
                with self.assertRaises(OSError):
                    self.fit(cache)
            units = [path for path in (Path(tmp) / 'cache').glob('*.json')
                     if path.name != 'identity.json']
            self.assertEqual(len(units), 3)
            cache = HistoricalCache(Path(tmp) / 'cache', self.identity, self.config)
            resumed = self.fit(cache)
            self.assertEqual(resumed['loaded_model_units'], 3)
            self.assertEqual(resumed['actual_model_fits'], 5)


if __name__ == '__main__':
    unittest.main()
