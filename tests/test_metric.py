from dataclasses import FrozenInstanceError
import math
import unittest
from reading_priority.metric import Evaluation, evaluate


class MetricTests(unittest.TestCase):
    def test_hand_perfect_reverse_all_and_none(self):
        truth = [('a', 5), ('b', 1), ('c', 3)]
        w2, w3 = 1/math.log2(3), .5
        perfect_q = (1 + w2*.5)/(1+w2+w3)
        reverse_q = (w2*.5+w3)/(1+w2+w3)
        best = evaluate(truth, [('a', 3), ('b', 1), ('c', 2)])
        worst = evaluate(truth, [('a', 1), ('b', 3), ('c', 2)])
        self.assertAlmostEqual(best.q, perfect_q)
        self.assertAlmostEqual(worst.q, reverse_q)
        self.assertGreater(best.q, worst.q)
        self.assertLess(best.q, 1)
        self.assertEqual(best.r, 1)
        self.assertAlmostEqual(best.score, 2*perfect_q/(perfect_q+1))
        self.assertEqual(best.n_selected, 3)
        self.assertEqual(best.selection_fraction, 1)
        self.assertEqual(best.n_worthwhile_recovered, 2)
        self.assertEqual(evaluate(truth, [('a', 0), ('b', 0), ('c', 0)]), Evaluation(0, 0, 0, 0, 0, 0))
        with self.assertRaises(FrozenInstanceError):
            best.q = 0

    def test_false_exclusion_and_partial_selection(self):
        result = evaluate([('a', 5), ('b', 3), ('c', 1), ('d', 1)],
                          [('a', 3), ('b', 0), ('c', 1), ('d', 0)])
        q = 1/(1+1/math.log2(3))
        self.assertAlmostEqual(result.q, q)
        self.assertEqual(result.r, .5)
        self.assertAlmostEqual(result.score, 2*q*.5/(q+.5))
        self.assertEqual((result.n_selected, result.selection_fraction, result.n_worthwhile_recovered), (2, .5, 1))

    def test_ties_string_ids_and_compressed_ranks(self):
        result = evaluate([('999', 1), ('1000', 5), ('excluded', 4)],
                          [('excluded', 0), ('999', 2), ('1000', 2)])
        self.assertAlmostEqual(result.q, 1/(1+1/math.log2(3)))
        self.assertEqual(result.r, .5)
        self.assertEqual(evaluate([('01', 5), ('1', 1)], [('1', 0), ('01', 1)]).q, 1)

    def test_rating_one_removal(self):
        truth = [('a', 1), ('b', 5), ('c', 3)]
        full = evaluate(truth, [('a', 3), ('b', 2), ('c', 1)])
        reduced = evaluate(truth, [('a', 0), ('b', 2), ('c', 1)])
        self.assertAlmostEqual(reduced.q, (1+.5/math.log2(3))/(1+1/math.log2(3)))
        self.assertGreater(reduced.q, full.q)
        self.assertEqual(reduced.r, full.r)

    def test_empty_and_no_worthwhile(self):
        self.assertEqual(evaluate([], []), Evaluation(0, 0, 0, 0, 0, 0))
        self.assertEqual(evaluate([('a', 1)], [('a', 1)]), Evaluation(0, 0, 0, 1, 1, 0))

    def test_invalid_values(self):
        for label in [True, False, 1.0, '1', None, 0, 6, float('nan')]:
            with self.subTest(label=label), self.assertRaises(ValueError):
                evaluate([('a', label)], [('a', 1)])
        for priority in [True, False, -1, float('nan'), float('inf'), -float('inf'), '2', None]:
            with self.subTest(priority=priority), self.assertRaises(ValueError):
                evaluate([('a', 1)], [('a', priority)])

    def test_identity_errors_and_shuffle(self):
        for truth, prediction in [([('a', 1), ('a', 2)], [('a', 1)]),
                                  ([('a', 1)], [('a', 1), ('a', 2)]),
                                  ([('a', 1)], []), ([], [('a', 1)]),
                                  ([('a', 1)], [('b', 1)]),
                                  ([('', 1)], [('', 1)]), ([(1, 1)], [(1, 1)])]:
            with self.subTest(truth=truth, prediction=prediction), self.assertRaises(ValueError):
                evaluate(truth, prediction)
        truth, pred = [('001', 4), ('1', 2), ('x', 1)], [('1', 0), ('x', 2), ('001', 3)]
        self.assertEqual(evaluate(truth, pred), evaluate(truth[::-1], pred[::-1]))

    def test_reference_randomized_and_replay(self):
        from tests.reference_metric import verify
        result = verify(scorer=evaluate)
        self.assertEqual(result, verify(scorer=evaluate))
        self.assertEqual(result['cases'], 1000)
        self.assertTrue(result['verified'])

    def test_reference_disagreement(self):
        from tests.reference_metric import verify
        with self.assertRaisesRegex(ValueError, 'disagreement'):
            verify(scorer=lambda truth, predictions: Evaluation(99, 99, 99, 99, 99, 99))

    def test_verification_cli_disagreement_exit(self):
        import contextlib
        import io
        from unittest.mock import patch
        from reading_priority.cli import main
        with patch('reading_priority.metric.evaluate', return_value=Evaluation(99, 99, 99, 99, 99, 99)):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(['verify-evaluator', '--cases', '1000']), 1)
                self.assertIn('disagreement', err.getvalue())
