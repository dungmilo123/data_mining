from types import SimpleNamespace
import math
import unittest

from reading_priority.inclusion_head.diagnostics import (average_precision, brier_score,
                                                        calibration_line, classification,
                                                        example_details, log_loss,
                                                        paper_effect, precision_recall_f1,
                                                        reliability, roc_auc, selection)


class ClassificationMetricTests(unittest.TestCase):
    def test_hand_calculated_fixture(self):
        y = [1, 0, 1, 0]
        p = [0.9, 0.8, 0.4, 0.1]
        result = precision_recall_f1(y, p)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 1))
        self.assertAlmostEqual(result['precision'], 0.5)
        self.assertAlmostEqual(result['recall'], 0.5)
        self.assertAlmostEqual(result['f1'], 0.5)
        self.assertAlmostEqual(roc_auc(y, p), 0.75)
        self.assertAlmostEqual(average_precision(y, p), 5 / 6)
        expected_log = -(math.log(0.9) + math.log(0.2) + math.log(0.4) + math.log(0.9)) / 4
        self.assertAlmostEqual(log_loss(y, p), expected_log)
        self.assertAlmostEqual(brier_score(y, p), 0.255)
        calibration = reliability(y, p)
        self.assertAlmostEqual(calibration['ece'], 0.4)
        self.assertEqual(sum(row['n'] for row in calibration['rows']), 4)

    def test_rank_metrics_accept_decision_scores(self):
        self.assertAlmostEqual(roc_auc([1, 0, 1, 0], [2.0, 1.0, -0.5, -2.0]), 0.75)
        self.assertAlmostEqual(average_precision([1, 0, 1, 0], [2.0, 1.0, -0.5, -2.0]),
                               5 / 6)

    def test_calibration_line_and_classification_document(self):
        y = [1, 0, 1, 0, 1, 0]
        p = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3]
        line = calibration_line(y, p)
        self.assertGreater(line['slope'], 0)
        ids = [str(index) for index in range(6)]
        truth = dict(zip(ids, [5, 1, 4, 2, 3, 1]))
        document = classification(ids, truth, p, p, 'probability')
        self.assertEqual(document['n'], 6)
        self.assertTrue(document['raw_rank_equivalent'])
        self.assertIsNotNone(document['roc_auc'])
        self.assertIsNotNone(document['ece'])


class SelectionDiagnosticTests(unittest.TestCase):
    def test_overlap_denominators_venues_and_examples(self):
        ids = ('x', 'y', 'z')
        truth = {'x': 5, 'y': 1, 'z': 2}
        records = {'x': SimpleNamespace(venue='cav', title='X'),
                   'y': SimpleNamespace(venue='lics', title='Y'),
                   'z': SimpleNamespace(venue='cav', title='Z')}
        output = selection(ids, ['x', 'y'], ['x', 'z'], truth, records)
        self.assertEqual(output['overlap']['intersection'], 1)
        self.assertEqual(output['overlap']['union'], 3)
        self.assertAlmostEqual(output['overlap']['jaccard'], 1 / 3)
        self.assertEqual(output['overlap']['additions'], ['y'])
        self.assertEqual(output['overlap']['removals'], ['z'])
        self.assertEqual(output['overlap']['boundary_changes'], 2)
        self.assertEqual(output['rating1_included'], 1)
        self.assertEqual(output['rating1_inclusion_rate'], 1.0)
        self.assertEqual(output['false_exclusions']['2'], 1)
        self.assertEqual(output['false_exclusion_rates']['2'], 1.0)
        self.assertEqual(output['high_value_exclusion_rate'], 0.0)
        self.assertAlmostEqual(output['venues']['cav']['recall'], 0.5)
        self.assertIsNone(output['venues']['lics']['recall'])
        self.assertEqual(output['venues']['lics']['rating1_included'], 1)
        self.assertEqual(output['examples']['false_additions'][0]['id'], 'y')
        self.assertEqual(output['examples']['false_removals'][0]['id'], 'z')
        self.assertEqual(output['error_ids']['rating1_included'], ['y'])
        self.assertEqual(output['error_ids']['rating45_excluded'], [])

    def test_paper_effect_and_example_details(self):
        ids = tuple(['x', 'y', 'z'] + [f'p{index}' for index in range(7)])
        truth = {'x': 5, 'y': 1, 'z': 2, **{f'p{index}': 3 for index in range(7)}}
        gain = {'x': 0.9, 'y': 0.1, 'z': 0.05,
                **{f'p{index}': 0.5 for index in range(7)}}
        probability = {'x': 0.9, 'y': 0.8, 'z': 0.05,
                       **{f'p{index}': 0.5 for index in range(7)}}
        records = {'x': SimpleNamespace(venue='cav', title='X'),
                   'y': SimpleNamespace(venue='lics', title='Y'),
                   'z': SimpleNamespace(venue='cav', title='Z'),
                   **{f'p{index}': SimpleNamespace(venue='kr', title=f'P{index}')
                      for index in range(7)}}
        effect = paper_effect(ids, gain, probability, truth, 'z')
        self.assertEqual(effect['action'], 'add')
        self.assertTrue(all(math.isfinite(effect[key]) for key in
                            ('q_effect', 'r_effect', 'score_effect')))
        details = example_details(ids, truth, gain, probability, probability,
                                  'probability', ['x', 'y'], ['x', 'z'], records, 'z')
        for key in ('id', 'title', 'venue', 'label', 'gain', 'raw_score',
                    'raw_kind', 'calibrated_probability', 'selected_by_incumbent',
                    'selected_by_candidate', 'q_effect', 'r_effect', 'score_effect'):
            self.assertIn(key, details)


if __name__ == '__main__':
    unittest.main()
