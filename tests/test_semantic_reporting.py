from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.semantic import SemanticError
from reading_priority.semantic_reporting import (analyze_errors, build_comparison, build_recommendation,
                                                choose_leader, describe, error_counts,
                                                error_summaries, lics_analysis, paired_lics,
                                                ordering_diagnostic, render_markdown)
from tests.semantic_fixtures import reporting_fixture


class SemanticReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results, cls.config, cls.context = reporting_fixture()

    def test_complete_tables_canonical_fields_pairing_and_separate_geometries(self):
        report = build_comparison(self.results, self.config, self.context)
        self.assertEqual(set(report['tables']), {'development-matched', 'development-general'})
        for role, table in report['tables'].items():
            self.assertEqual(len(table['family_rows']), 15)
            self.assertEqual(len(table['control_rows']), 5)
            self.assertEqual(len(table['policy_rows']), 70)
            self.assertEqual(table['paired_vs_comparator']['ridge/char']['summary']['score']['mean'], 0)
            for row in table['family_rows']:
                self.assertEqual(row['n_splits'], 5)
                self.assertEqual(set(row['metrics']), {'q', 'r', 'score', 'n_selected',
                    'selection_fraction', 'n_worthwhile_recovered'})
                self.assertEqual(len(row['per_split']), 5)
        self.assertNotIn('score', report)
        self.assertEqual(describe([1, 2, 3]), {'mean': 2, 'sample_sd': 1.0, 'min': 1, 'max': 3, 'n': 3})

    def test_missing_misaligned_failed_and_corrupt_cells_cannot_be_complete(self):
        for mode in ('missing', 'ids', 'failed', 'metrics', 'control'):
            result = deepcopy(self.results)
            row = result['families'][0]['outer_results'][0]
            if mode == 'missing':
                result['families'][0]['outer_results'].pop()
            elif mode == 'ids':
                row['predictions']['ids'][0] = 'p00'
            elif mode == 'failed':
                result['families'][0]['complete'] = False
            elif mode == 'metrics':
                row['primary_metrics']['score'] += 0.1
            else:
                result['controls'].pop()
            with self.subTest(mode=mode), self.assertRaises(SemanticError):
                build_comparison(result, self.config, self.context)

    def test_fixed_and_tuned_contrasts_and_conditional_selection_effects_are_distinct(self):
        report = build_comparison(self.results, self.config, self.context)
        for table in report['tables'].values():
            self.assertEqual(len(table['fixed_representation_contrasts']), 6)
            self.assertEqual(len(table['tuned_within_estimator_contrasts']), 18)
            self.assertEqual(len(table['same_fit_selection_effects']), 20)
            for contrast in table['fixed_representation_contrasts']:
                self.assertIn('fixed operating point', contrast['interpretation'])
                self.assertEqual(len(contrast['per_split']), 5)
            for contrast in table['tuned_within_estimator_contrasts']:
                self.assertIn('not a representation-only', contrast['interpretation'])
                self.assertEqual(contrast['left'].split('/')[0], contrast['right'].split('/')[0])

    def test_procedure_identity_leader_ties_and_no_historical_public_dependency(self):
        comparison = build_comparison(self.results, self.config, self.context)
        self.assertEqual(set(comparison['procedures']), {'frozen_comparator',
            'classical_nested_winner', 'semantic_nested_winner'})
        first = build_recommendation(comparison, self.results, self.config)
        changed = deepcopy(self.results)
        changed['references']['historical_public'] = {'score': 99999}
        second = build_recommendation(comparison, changed, self.config)
        self.assertEqual(first, second)
        self.assertIn('optimistic', first['qualification'])
        rows = [{'family_id': name, 'metrics': {'score': {'mean': 0.5}}}
                for name in ('svr/char', 'kernel-ridge/char', 'ridge/bge', 'ridge/char')]
        self.assertEqual(choose_leader(rows)['family_id'], 'ridge/char')
        bad = deepcopy(self.results)
        bad['nested_winner']['outer_results'][0]['family_id'] = 'unknown'
        with self.assertRaisesRegex(SemanticError, 'inner-only'):
            build_comparison(bad, self.config, self.context)

    def test_summary_dispatcher_renders_persisted_full_precision_without_fits(self):
        from reading_priority.semantic_cli import main
        comparison = build_comparison(self.results, self.config, self.context)
        recommendation = build_recommendation(comparison, self.results, self.config)
        text = render_markdown(comparison, recommendation)
        for role, table in comparison['tables'].items():
            self.assertIn(role, text)
            for row in table['family_rows']:
                self.assertIn(f"{row['metrics']['score']['mean']:.6f}", text)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / 'results.json'
            source.write_text(json.dumps(self.results))
            args = ['summarize', '--results', str(source), '--out', str(tmp / 'comparison.md'),
                    '--json-out', str(tmp / 'comparison.json'),
                    '--recommendation-out', str(tmp / 'recommendation.json')]
            with patch('reading_priority.semantic_cli.load_protocol', return_value=self.context), \
                 patch('reading_priority.semantic_models.fit_gain', side_effect=AssertionError('fit')), \
                 patch('reading_priority.embeddings.FrozenEncoder.encode', side_effect=AssertionError('encode')):
                self.assertEqual(main(args), 0)
            self.assertEqual((tmp / 'comparison.md').read_text(), text)
            self.assertEqual(json.loads((tmp / 'comparison.json').read_text()), comparison)
            self.assertEqual(json.loads((tmp / 'recommendation.json').read_text()), recommendation)

    def test_error_denominators_ratings_and_undefined_venue_recall(self):
        from tests.semantic_fixtures import nested_fixture
        context, _, _, _ = nested_fixture()
        context.papers[0].venue = 'zero-positive'
        row = {'outer_id': 'fixture', 'role': 'development-matched',
               'predictions': {'ids': ['p00', 'p01', 'p02', 'p03', 'p04']},
               'primary_priorities': [['p00', 3], ['p01', 0], ['p02', 2], ['p03', 0], ['p04', 1]]}
        report = error_counts(context, row)
        self.assertEqual(report['rating1_inclusions']['count'], 1)
        self.assertEqual(report['rating1_inclusions']['denominator'], 1)
        self.assertEqual(report['false_exclusions']['2']['ids'], ['p01'])
        self.assertEqual(report['false_exclusions']['4']['ids'], ['p03'])
        self.assertEqual(report['high_value_recovery']['4']['rate'], 0)
        self.assertEqual(report['high_value_recovery']['5']['rate'], 1)
        self.assertEqual(report['high_value_recovery']['4-5']['rate'], 0.5)
        self.assertIsNone(report['venues']['zero-positive']['worthwhile_recall']['rate'])

    def test_error_reports_all_families_controls_comparator_and_distinct_appearances(self):
        reports = error_summaries(self.results, self.config, self.context)
        self.assertEqual(len(reports), 21)
        for report in reports.values():
            self.assertEqual(len(report['per_split']), 10)
            self.assertEqual(set(report['by_geometry']), {'development-matched', 'development-general'})
            for geometry in report['by_geometry'].values():
                self.assertGreaterEqual(geometry['rating1_inclusions']['split_appearances'],
                                        geometry['rating1_inclusions']['unique_papers'])

    def test_lics_rescue_loss_high_value_and_deterministic_examples(self):
        from tests.semantic_fixtures import nested_fixture
        context, _, _, _ = nested_fixture()
        ids = [p.id for p in context.papers[:6]]
        for paper in context.papers[:6]:
            paper.venue = 'lics'
        row = {'outer_id': 'fixture', 'role': 'development-matched',
               'predictions': {'ids': ids, 'expected_gain': [0.2]*6, 'p_positive': [0.5]*6},
               'primary_priorities': [[i, 6-j if i in ('p00', 'p01', 'p03') else 0] for j, i in enumerate(ids)]}
        reference = deepcopy(row)
        reference['primary_priorities'] = [[i, 6-j if i in ('p04', 'p05') else 0] for j, i in enumerate(ids)]
        report = paired_lics(context, row, reference)
        self.assertEqual(report['categories']['rescued_positive'], ['p01', 'p03'])
        self.assertEqual(report['categories']['lost_positive'], ['p04'])
        self.assertEqual(report['categories']['rescued_high_value'], ['p03'])
        self.assertEqual(report['categories']['lost_high_value'], ['p04'])
        self.assertEqual(report['categories']['new_rating1_inclusion'], ['p00'])
        self.assertEqual(report['categories']['avoided_rating1_inclusion'], ['p05'])
        self.assertEqual(report, paired_lics(context, row, reference))
        for example in report['examples']:
            self.assertNotIn(example['id'], context.reserved)
            self.assertIn('raw_gain', example['candidate'])
            self.assertIn('rank', example['comparator'])
            self.assertEqual(example['venue'], 'lics')
        full = lics_analysis(self.results, self.context)
        self.assertEqual(len(full), 20)
        for family in full.values():
            self.assertEqual(set(family['by_geometry']), {'development-matched', 'development-general'})
            for geometry in family['by_geometry'].values():
                for category in geometry['categories'].values():
                    self.assertGreaterEqual(category['split_appearances'], category['unique_papers'])

    def test_ordering_diagnostics_keep_mask_and_recall_use_shared_seeds_and_never_fit(self):
        row = self.results['families'][0]['outer_results'][0]
        reference = self.results['references']['comparator']['outer_results'][0]
        with patch('reading_priority.semantic_models.fit_gain', side_effect=AssertionError('fit')), \
             patch('reading_priority.semantic.tune_inner', side_effect=AssertionError('tune')), \
             patch('reading_priority.embeddings.FrozenEncoder.encode', side_effect=AssertionError('encode')):
            report = ordering_diagnostic(self.context, row, 0)
            other = ordering_diagnostic(self.context, reference, 0)
        self.assertEqual([r['seed'] for r in report['random_orders']], list(range(400000, 400010)))
        self.assertEqual([r['seed'] for r in report['random_orders']], [r['seed'] for r in other['random_orders']])
        for random_row in report['random_orders']:
            self.assertEqual(set(random_row['order']), set(row['selected_ids']))
            self.assertEqual(random_row['metrics']['r'], row['primary_metrics']['r'])
        self.assertEqual(report['same_fit_all_metrics'], row['policy_results']['all']['metrics'])
        self.assertIn('not additive', report['interpretation'])
        self.assertEqual(set(report['top50_high_value_recovery']), {'4', '5', '4-5'})
        self.assertEqual(report, ordering_diagnostic(self.context, row, 0))

    def test_error_dispatcher_regenerates_without_retuning_or_changing_inputs(self):
        from reading_priority.semantic_cli import main
        from reading_priority.splits import fingerprint
        before = fingerprint(self.results)
        expected = analyze_errors(self.results, self.config, self.context)
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / 'results.json', Path(tmp) / 'errors.json'
            source.write_text(json.dumps(self.results))
            original = source.read_bytes()
            with patch('reading_priority.semantic_cli.load_protocol', return_value=self.context), \
                 patch('reading_priority.semantic_models.fit_gain', side_effect=AssertionError('fit')), \
                 patch('reading_priority.semantic.tune_inner', side_effect=AssertionError('tune')), \
                 patch('reading_priority.embeddings.FrozenEncoder.encode', side_effect=AssertionError('encode')):
                self.assertEqual(main(['analyze-errors', '--results', str(source), '--out', str(out)]), 0)
                first = out.read_bytes()
                self.assertEqual(main(['analyze-errors', '--results', str(source), '--out', str(out)]), 0)
            self.assertEqual(out.read_bytes(), first)
            self.assertEqual(json.loads(first), expected)
            self.assertEqual(source.read_bytes(), original)
        self.assertEqual(fingerprint(self.results), before)

    def test_verify_never_marks_missing_execution_receipts_passed(self):
        from reading_priority.semantic_reporting import verify_acceptance
        with tempfile.TemporaryDirectory() as tmp, \
             patch('reading_priority.semantic.historical_inventory', return_value={}), \
             patch('reading_priority.semantic.semantic_source_fingerprint', return_value='fixture'):
            results = deepcopy(self.results)
            results['references']['historical_hashes'] = {}
            from reading_priority.data import ROOT, sha256
            results['identity'].update(source_implementation_fingerprint='fixture', lock_sha256=sha256(ROOT / 'uv.lock'))
            evidence = verify_acceptance(results, self.config, self.context, tmp)
            self.assertFalse(evidence['complete'])
            self.assertFalse(evidence['checks']['complete_suite'])
            self.assertFalse(evidence['checks']['fresh_extraction_reproduction'])


if __name__ == '__main__':
    unittest.main()
