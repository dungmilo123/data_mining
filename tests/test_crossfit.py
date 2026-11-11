"""Cross-fit protocol (reading_priority.crossfit): folds, leak-free cutoffs, ranking-score calibration."""
import unittest
from unittest import mock

import numpy as np

from reading_priority import crossfit
from reading_priority import data

HAVE_DATA = data.TRAIN_ENRICHED.exists()


@unittest.skipUnless(HAVE_DATA, "datasets/train_enriched_reviewed_v3.csv missing")
class FoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = data.load_train()
        cls.y = cls.tr["Label"].to_numpy()

    def test_deterministic(self):
        a, b = crossfit.make_folds(self.tr, self.y), crossfit.make_folds(self.tr, self.y)
        self.assertEqual(len(a), crossfit.N_FOLDS)
        for (ta, va), (tb, vb) in zip(a, b):
            self.assertTrue(np.array_equal(ta, tb) and np.array_equal(va, vb))

    def test_partition_of_train(self):
        folds = crossfit.make_folds(self.tr, self.y)
        n = len(self.tr)
        val = np.concatenate([v for _, v in folds])
        self.assertTrue(np.array_equal(np.sort(val), np.arange(n)))  # every row exactly once
        for t, v in folds:
            self.assertFalse(set(t) & set(v))
            self.assertEqual(len(t) + len(v), n)
        idx = crossfit.fold_index(folds, n)
        self.assertEqual(set(idx), set(range(crossfit.N_FOLDS)))
        # Stratified: every fold holds about a fifth of each label.
        for label in range(1, 6):
            counts = np.bincount(idx[self.y == label], minlength=crossfit.N_FOLDS)
            self.assertLessEqual(counts.max() - counts.min(), 1)

    def test_matches_cached_folds(self):
        f = data.OOF / "folds.npy"
        if not f.exists():
            self.skipTest(f"{f} missing (built by scripts/oof_cache.py)")
        idx = crossfit.fold_index(crossfit.make_folds(self.tr, self.y), len(self.tr))
        self.assertTrue(np.array_equal(np.load(f), idx))


class CrossfitScoreTests(unittest.TestCase):
    """Synthetic data: 250 rows, 5 folds of 50 (small enough that every subset is scored exactly)."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 250
        self.y = rng.integers(1, 6, self.n)
        self.pred = self.y + rng.normal(0, 1.5, self.n)
        self.ids = np.array([str(1000 + i) for i in range(self.n)])
        self.folds = np.arange(self.n) % crossfit.N_FOLDS

    def run_recorded(self, pred, y):
        """crossfit_score with baseline.best_cutoff spied on: returns (result, [(tuning ids, cutoff)])."""
        calls, real = [], crossfit.B.best_cutoff

        def spy(ids, p, yy, seed):
            cut = real(ids, p, yy, seed)
            calls.append((set(ids), cut))
            return cut

        with mock.patch.object(crossfit.B, "best_cutoff", spy):
            res = crossfit.crossfit_score(pred, y, self.folds, self.ids, n_draws=5)
        return res, calls

    def test_cutoff_never_sees_the_scored_fold(self):
        (s, q, r, per_fold), calls = self.run_recorded(self.pred, self.y)
        self.assertEqual(len(calls), crossfit.N_FOLDS)
        for k, (tuning_ids, _) in enumerate(calls):
            self.assertEqual(tuning_ids, set(self.ids[self.folds != k]))
        self.assertEqual(len(per_fold), crossfit.N_FOLDS)
        self.assertTrue(0 < s <= 1 and 0 < q <= 1 and 0 < r <= 1)

    def test_scored_fold_labels_do_not_move_its_cutoff(self):
        _, base = self.run_recorded(self.pred, self.y)
        k = 2
        m = self.folds == k
        rng = np.random.default_rng(1)
        y2, p2 = self.y.copy(), self.pred.copy()
        y2[m] = rng.permutation(y2[m])  # scramble labels and predictions inside fold k only
        p2[m] = rng.normal(0, 5, m.sum())
        _, changed = self.run_recorded(p2, y2)
        self.assertEqual(changed[k][1], base[k][1])  # fold k's cutoff depends only on the other folds


class CalibrationTests(unittest.TestCase):
    def test_calibrate_oof_two_folds(self):
        # Each fold z-scores to (-1.2247, 0, 1.2247); the map fitted on the other fold sends it to (1, 2, 3).
        raw = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
        y = np.array([1, 2, 3, 1, 2, 3])
        folds = np.array([0, 0, 0, 1, 1, 1])
        np.testing.assert_allclose(crossfit.calibrate_oof(raw, y, folds), [1, 2, 3, 1, 2, 3], atol=1e-12)

    def test_calibrate_oof_ignores_own_fold_labels(self):
        raw = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0, -4.0, 0.0, 4.0])
        y = np.array([1, 2, 3, 1, 3, 5, 2, 2, 4])
        folds = np.repeat([0, 1, 2], 3)
        cal = crossfit.calibrate_oof(raw, y, folds)
        y2 = y.copy()
        y2[folds == 0] = [5, 5, 1]  # labels of fold 0 changed
        cal2 = crossfit.calibrate_oof(raw, y2, folds)
        np.testing.assert_allclose(cal[folds == 0], cal2[folds == 0], atol=1e-12)
        self.assertFalse(np.allclose(cal[folds != 0], cal2[folds != 0]))

    def test_calibrate_test(self):
        raw = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
        y = np.array([1, 2, 3, 1, 2, 3])
        folds = np.array([0, 0, 0, 1, 1, 1])
        cal, slope, icpt = crossfit.calibrate_test(raw, np.array([5.0, 6.0, 7.0]), y, folds)
        np.testing.assert_allclose(cal, [1, 2, 3], atol=1e-12)
        self.assertAlmostEqual(icpt, 2.0, places=12)
        self.assertAlmostEqual(slope, np.sqrt(2 / 3), places=12)  # z = +-1.2247 must map to +-1


if __name__ == "__main__":
    unittest.main()
