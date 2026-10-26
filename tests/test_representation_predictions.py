import unittest
from unittest.mock import patch

import numpy as np

from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.predictions import fit_native
from reading_priority.representation_inclusion.vectors import supervised_features
from reading_priority.semantic import protocol_defaults as semantic_config
from reading_priority.semantic_models import fit_inclusion


class FixedNativeHeadTests(unittest.TestCase):
    def fixture(self):
        matrix = supervised_features(np.random.default_rng(71).normal(size=(24, 768)).astype(np.float32))
        train_ids = tuple(f'train-{i}' for i in range(20))
        predict_ids = tuple(f'predict-{i}' for i in range(4))
        labels = {i: (1 if n % 2 else 4) for n, i in enumerate(train_ids)}
        titles = {i: f'Distinct title {i}' for i in train_ids + predict_ids}
        return matrix[:20], matrix[20:], train_ids, predict_ids, labels, titles

    def test_exact_probability_parity_with_accepted_head_without_gain_or_calibration_fits(self):
        train, predict, train_ids, predict_ids, labels, titles = self.fixture()
        reference = fit_inclusion(train, [labels[i] for i in train_ids], predict,
                                   train_ids, predict_ids, representation='bge', config=semantic_config())
        with patch('sklearn.kernel_ridge.KernelRidge.fit', side_effect=AssertionError('gain fit')):
            actual = fit_native('B', train, predict, train_ids, predict_ids, labels, titles)
        self.assertEqual(actual['p_positive'], list(reference.p_positive))
        self.assertEqual(actual['fits'], 1)

    def test_rejects_a_refit_crossed_groups_and_extra_heldout_truth(self):
        train, predict, train_ids, predict_ids, labels, titles = self.fixture()
        with self.assertRaises(RepresentationError):
            fit_native('A', train, predict, train_ids, predict_ids, labels, titles)
        with self.assertRaises(RepresentationError):
            fit_native('B', train, predict, train_ids, predict_ids,
                       {**labels, predict_ids[0]: 5}, titles)
        titles[predict_ids[0]] = titles[train_ids[0]]
        with self.assertRaises(RepresentationError):
            fit_native('B', train, predict, train_ids, predict_ids, labels, titles)
