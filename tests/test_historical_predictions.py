import unittest

import numpy as np

from reading_priority.historical_ensemble.config import load_config
from reading_priority.historical_ensemble.pipeline import fit_all
from reading_priority.historical_ensemble.predictions import (HistoricalPrediction,
                                                              PredictionError,
                                                              combine, from_payload,
                                                              from_saved_classical)
from reading_priority.historical_ensemble.verification import synthetic_setup


class HistoricalPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/ensemble.json')
        cls.setup = synthetic_setup()
        cls.fit = fit_all(cls.setup['train_views'], cls.setup['test_views'],
                          cls.setup['labels'], cls.setup['store'], cls.config)
        cls.components = cls.fit['variants']['full']

    def test_mpnet_equal_subblends(self):
        mpnet = self.components['mpnet']
        svr = self.fit['shared_heads']['svr']
        lexical = self.fit['heads']['full']['lexical']
        inclusion = self.fit['shared_heads']['inclusion']
        expected_rating = 0.5 * np.asarray(svr.rating) + 0.5 * np.asarray(lexical.rating)
        expected_inclusion = (0.5 * np.asarray(inclusion.inclusion)
                              + 0.5 * np.asarray(lexical.inclusion))
        self.assertTrue(np.array_equal(np.asarray(mpnet.rating), expected_rating))
        self.assertTrue(np.array_equal(np.asarray(mpnet.inclusion), expected_inclusion))
        self.assertEqual(mpnet.info['sub_blends'],
                         {'rating': {'svr': 0.5, 'lexical': 0.5},
                          'inclusion': {'krr': 0.5, 'lexical': 0.5}})

    def test_final_quarter_three_quarter_arithmetic(self):
        final = self.components['final']
        expected_rating = (0.25 * np.asarray(self.components['mpnet'].rating)
                           + 0.75 * np.asarray(self.components['bge'].rating))
        expected_inclusion = (0.25 * np.asarray(self.components['mpnet'].inclusion)
                              + 0.75 * np.asarray(self.components['bge'].inclusion))
        self.assertTrue(np.array_equal(np.asarray(final.rating), expected_rating))
        self.assertTrue(np.array_equal(np.asarray(final.inclusion), expected_inclusion))
        self.assertEqual(final.info['weights'], {'mpnet': 0.25, 'bge': 0.75})
        self.assertEqual(final.info['arithmetic_order'], ['mpnet', 'bge'])

    def test_misaligned_or_missing_components_fail(self):
        mpnet, bge = self.components['mpnet'], self.components['bge']
        with self.assertRaises(PredictionError):
            combine({'mpnet': mpnet}, {'mpnet': 0.25, 'bge': 0.75})
        with self.assertRaises(PredictionError):
            combine({'mpnet': mpnet, 'bge': bge}, {'mpnet': 0.25, 'bge': 0.5})
        shuffled = HistoricalPrediction(tuple(reversed(bge.ids)), tuple(reversed(bge.rating)),
                                        tuple(reversed(bge.inclusion)), bge.info)
        with self.assertRaises(PredictionError):
            combine({'mpnet': mpnet, 'bge': shuffled},
                    {'mpnet': 0.25, 'bge': 0.75})
        missing = HistoricalPrediction(mpnet.ids[:-1], mpnet.rating[:-1],
                                       mpnet.inclusion[:-1], mpnet.info)
        with self.assertRaises(PredictionError):
            combine({'mpnet': missing, 'bge': bge},
                    {'mpnet': 0.25, 'bge': 0.75})
        duplicate = HistoricalPrediction((mpnet.ids[0],) * len(mpnet.ids),
                                         mpnet.rating, mpnet.inclusion, mpnet.info)
        with self.assertRaises(PredictionError):
            duplicate.validate()

    def test_training_boundary_mismatch_fails(self):
        mpnet, bge = self.components['mpnet'], self.components['bge']
        info = dict(bge.info)
        info['training_fingerprint'] = 'different'
        broken = HistoricalPrediction(bge.ids, bge.rating, bge.inclusion, info)
        with self.assertRaises(PredictionError):
            combine({'mpnet': mpnet, 'bge': broken},
                    {'mpnet': 0.25, 'bge': 0.75})

    def test_encoder_provenance_distinct(self):
        mpnet, bge = self.components['mpnet'], self.components['bge']
        self.assertEqual(mpnet.info['encoder'], 'mpnet')
        self.assertEqual(bge.info['encoder'], 'bge')
        self.assertNotEqual(mpnet.info['feature_fingerprint'],
                            bge.info['feature_fingerprint'])
        self.assertEqual(mpnet.info['embedding_identity'], bge.info['embedding_identity'])

    def test_unbounded_values_round_trip(self):
        ids = ('a', 'b')
        prediction = HistoricalPrediction(ids, (10.0, -3.0), (-2.0, 4.0), {
            'component': 'fixture', 'encoder': 'mpnet',
            'training_ids': ['t1', 't2'], 'training_fingerprint': 'x',
            'feature_fingerprint': 'f', 'embedding_identity': 'e',
            'provenance': {}})
        payload = prediction.payload()
        rebuilt = from_payload(payload)
        self.assertEqual(rebuilt, prediction)
        self.assertEqual(rebuilt.rating, (10.0, -3.0))
        self.assertEqual(rebuilt.inclusion, (-2.0, 4.0))
        with self.assertRaises(PredictionError):
            from_payload({**payload, 'rating': [float('nan'), 1.0]})

    def test_saved_classical_conversion(self):
        row = {
            'predictions': {'ids': ['a', 'b'], 'expected_gain': [0.0, 0.5],
                            'p_positive': [0.2, 0.8]},
            'training_ids': ['t1', 't2'], 'training_fingerprint': 'boundary',
            'chosen_hyperparameter': 1, 'chosen_policy_id': 'all',
        }
        prediction = from_saved_classical(row, outer_id='split', role='development-matched')
        self.assertEqual(prediction.rating, (1.0, 3.0))
        self.assertEqual(prediction.inclusion, (0.2, 0.8))
        self.assertEqual(prediction.info['component'], 'classical-historical-policy')
        self.assertEqual(prediction.info['policy_conversion'],
                         'rating=1+4*expected_gain; inclusion=saved P(Label>1)')


if __name__ == '__main__':
    unittest.main()
