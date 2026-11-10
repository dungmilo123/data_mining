"""Regression for biased AUC diagnostics on tied inclusion probabilities."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import goal_ceiling as ceiling


class DiagnosticAucTests(unittest.TestCase):
    def test_constant_predictions_are_chance_in_either_row_order(self):
        for truth in ([True, False], [False, True]):
            with self.subTest(truth=truth):
                self.assertEqual(ceiling.auc([.5, .5], truth), .5)

    def test_partial_ties_match_positive_negative_pair_comparisons(self):
        scores = [.8, .8, .3, .1, .1]
        truth = [True, False, True, False, True]
        positives = [score for score, positive in zip(scores, truth) if positive]
        negatives = [score for score, positive in zip(scores, truth) if not positive]
        expected = sum((p > n) + .5 * (p == n)
                       for p in positives for n in negatives) / (
                           len(positives) * len(negatives))
        self.assertAlmostEqual(ceiling.auc(scores, truth), expected)
        self.assertAlmostEqual(ceiling.auc(scores[::-1], truth[::-1]), expected)

    def test_single_class_remains_an_undefined_diagnostic(self):
        for truth in ([True, True], [False, False], []):
            with self.subTest(truth=truth):
                self.assertTrue(math.isnan(ceiling.auc([.5] * len(truth), truth)))


if __name__ == '__main__':
    unittest.main()
