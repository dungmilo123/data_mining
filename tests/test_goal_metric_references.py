"""Independent references for the canonical metric used by the goal protocol."""
import math
import random
import unittest

from reading_priority.metric import evaluate


def reference(truth, priority):
    """Straightforward transcription of the Evaluation page, written independently."""
    labels = dict(truth)
    prio = dict(priority)
    if set(labels) != set(prio):
        raise ValueError('id sets differ')
    selected = [i for i in prio if prio[i] > 0]
    selected.sort(key=lambda i: (-prio[i], i))
    m = len(selected)
    if m:
        weights = [1.0 / math.log2(r + 1) for r in range(1, m + 1)]
        q = sum(w * (labels[i] - 1) / 4.0 for w, i in zip(weights, selected)) / sum(weights)
    else:
        q = 0.0
    total = sum(1 for y in labels.values() if y > 1)
    recovered = sum(1 for i in selected if labels[i] > 1)
    r = recovered / total if total else 0.0
    score = 2 * q * r / (q + r) if q > 0 and r > 0 else 0.0
    return score, q, r


def close(a, b, tol=1e-12):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


class MetricReferenceTests(unittest.TestCase):
    def assert_matches(self, truth, priority):
        got = evaluate(list(truth.items()), list(priority.items()))
        want = reference(truth, priority)
        for value, expected in zip((got.score, got.q, got.r), want):
            self.assertTrue(close(value, expected), (value, expected, truth, priority))
        return got

    def test_single_perfect_item(self):
        got = self.assert_matches({'a': 5}, {'a': 1.0})
        self.assertEqual(got.score, 1.0)
        self.assertEqual(got.n_selected, 1)

    def test_zero_priority_excludes(self):
        got = self.assert_matches({'a': 5, 'b': 1, 'c': 3}, {'a': 0.0, 'b': 0.0, 'c': 2.0})
        self.assertEqual(got.n_selected, 1)
        self.assertEqual(got.q, 0.5)
        self.assertEqual(got.r, 0.5)
        self.assertEqual(got.score, 0.5)

    def test_single_selected_label_one_has_zero_quality(self):
        got = self.assert_matches({'a': 1, 'b': 2}, {'a': 3.0, 'b': 0.0})
        self.assertEqual(got.q, 0.0)
        self.assertEqual(got.score, 0.0)

    def test_no_positives_in_split(self):
        got = self.assert_matches({'a': 1, 'b': 1}, {'a': 2.0, 'b': 1.0})
        self.assertEqual(got.r, 0.0)
        self.assertEqual(got.score, 0.0)

    def test_ordering_changes_quality(self):
        high = self.assert_matches({'a': 5, 'b': 1}, {'a': 2.0, 'b': 1.0})
        low = self.assert_matches({'a': 5, 'b': 1}, {'a': 1.0, 'b': 2.0})
        self.assertAlmostEqual(high.q, 1 / (1 + 1 / math.log2(3)), places=12)
        self.assertAlmostEqual(low.q, (1 / math.log2(3)) / (1 + 1 / math.log2(3)), places=12)
        self.assertGreater(high.score, low.score)

    def test_tie_break_uses_string_id_order(self):
        # String order puts '1000' before '999'; numeric order would invert this.
        got = self.assert_matches({'1000': 5, '999': 1}, {'999': 1.0, '1000': 1.0})
        self.assertAlmostEqual(got.q, 1 / (1 + 1 / math.log2(3)), places=12)

    def test_coverage_denominator_counts_excluded_positives(self):
        got = self.assert_matches({'a': 5, 'b': 3, 'c': 1},
                                  {'a': 0.0, 'b': 2.0, 'c': 1.0})
        self.assertEqual(got.r, 0.5)
        self.assertAlmostEqual(got.q, 0.5 / (1 + 1 / math.log2(3)), places=12)

    def test_recommend_all_is_not_normalized_by_ideal(self):
        got = self.assert_matches({'a': 2, 'b': 3, 'c': 4, 'd': 1},
                                  {'a': 4.0, 'b': 3.0, 'c': 2.0, 'd': 1.0})
        self.assertLess(got.q, 0.37)
        self.assertEqual(got.r, 1.0)

    def test_randomized_agreement(self):
        rng = random.Random(20261028)
        for _ in range(300):
            n = rng.randint(1, 24)
            truth = {f'{rng.randint(0, 99999)}-{k}': rng.randint(1, 5) for k in range(n)}
            priority = {}
            for pid in truth:
                roll = rng.random()
                priority[pid] = 0.0 if roll < 0.25 else rng.choice([1.0, 2.0, 2.0, 5.5])
            self.assert_matches(truth, priority)


if __name__ == '__main__':
    unittest.main()
