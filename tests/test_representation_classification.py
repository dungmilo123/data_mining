import math
import unittest

from reading_priority.representation_inclusion.classification import classify


class RepresentationClassificationTests(unittest.TestCase):
    def test_hand_calculated_ties_losses_bins_and_nonmutation(self):
        ids = ['a', 'b', 'c', 'd']
        truth = dict(zip(ids, [1, 5, 1, 4]))
        probability = [0.2, 0.8, 0.8, 0.2]
        original = probability[:]
        result = classify(ids, truth, probability)
        self.assertEqual(probability, original)
        self.assertEqual(result['precision_recall_f1']['precision'], 0.5)
        self.assertEqual(result['precision_recall_f1']['recall'], 0.5)
        self.assertEqual(result['precision_recall_f1']['f1'], 0.5)
        self.assertAlmostEqual(result['roc_auc'], 0.5)
        self.assertAlmostEqual(result['pr_auc'], 0.5)
        self.assertAlmostEqual(result['brier'], 0.34)
        self.assertAlmostEqual(result['log_loss'], -(math.log(.8) + math.log(.2)) / 2)
        self.assertEqual(len(result['reliability']['rows']), 10)
        self.assertAlmostEqual(result['ece'], 0.3)

    def test_single_class_undefined_reasons_and_exact_endpoint_clipping(self):
        result = classify(['a', 'b'], {'a': 1, 'b': 1}, [0.0, 1.0])
        self.assertIsNone(result['roc_auc'])
        self.assertIsNone(result['pr_auc'])
        self.assertTrue(result['undefined_reasons']['roc_auc'])
        self.assertTrue(result['undefined_reasons']['pr_auc'])
        self.assertTrue(result['undefined_reasons']['calibration'])
        self.assertTrue(math.isfinite(result['log_loss']))
