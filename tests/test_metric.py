"""reading_priority.metric.score against hand-computed values and the independent reference."""
import math
import unittest

from reading_priority.metric import score

from tests.reference_metric import random_cases, reference

L3 = 1 / math.log2(3)  # weight of position 2


class MetricTests(unittest.TestCase):
    def assertTriple(self, got, expected):
        for g, e in zip(got, expected):
            self.assertAlmostEqual(g, e, places=12)

    def test_all_zero_priorities_score_zero(self):
        self.assertEqual(score(["1", "2", "3"], [0, 0, 0], [5, 4, 1]), (0.0, 0.0, 0.0))

    def test_all_selected(self):
        # Order 1 (rating 5), 2 (rating 1), 3 (rating 3): Q = (1 + 0*L3 + 0.5*L4) / (1 + L3 + L4), R = 1.
        l4 = 1 / math.log2(4)
        q = (1 + 0.5 * l4) / (1 + L3 + l4)
        self.assertTriple(score(["1", "2", "3"], [3, 2, 1], [5, 1, 3]), (2 * q / (q + 1), q, 1.0))

    def test_no_worthwhile_papers_score_zero(self):
        self.assertEqual(score(["1", "2"], [2, 1], [1, 1])[0], 0.0)

    def test_tie_break_by_id_as_text(self):
        # Equal priorities: "1000" < "999" as text, so 1000 (rating 5) comes first.
        s, q, r = score(["999", "1000"], [1, 1], [1, 5])
        self.assertAlmostEqual(q, 1 / (1 + L3), places=12)
        self.assertEqual(r, 1.0)
        # Integer ids are compared as text too.
        self.assertAlmostEqual(score([999, 1000], [1, 1], [1, 5])[1], q, places=12)
        # Numeric order would put 999 first: Q = L3 / (1 + L3), a different value.
        self.assertNotAlmostEqual(q, L3 / (1 + L3), places=6)

    def test_recall_denominator_counts_excluded_papers(self):
        # Worthwhile papers: a, b, d (3). Only a is recommended -> R = 1/3, Q = 1.
        s, q, r = score(["a", "b", "c", "d"], [1, 0, 0, 0], [5, 3, 1, 2])
        self.assertAlmostEqual(r, 1 / 3, places=12)
        self.assertAlmostEqual(q, 1.0, places=12)
        self.assertAlmostEqual(s, 2 * (1 / 3) / (1 + 1 / 3), places=12)

    def test_hand_computed_example(self):
        # a (rating 5) first, b (rating 1) second, c excluded. Q = 1 / (1 + L3) = 0.61315...,
        # R = 1/2 (a and c are worthwhile), score = 2QR / (Q + R) = Q / (Q + 0.5) = 0.55082...
        s, q, r = score(["a", "b", "c"], [3, 2, 0], [5, 1, 3])
        self.assertAlmostEqual(q, 0.6131471927654584, places=12)
        self.assertAlmostEqual(r, 0.5, places=12)
        self.assertAlmostEqual(s, 0.6131471927654584 / 1.1131471927654584, places=12)
        self.assertAlmostEqual(s, 0.55082, places=5)

    def test_matches_reference_on_random_splits(self):
        for n, (ids, pri, rat) in enumerate(random_cases(20261111, 500)):
            with self.subTest(case=n):
                self.assertTriple(score(ids, pri, rat), reference(ids, pri, rat))


if __name__ == "__main__":
    unittest.main()
