from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.abstract_enrichment.cache import build_snapshot
from reading_priority.abstract_enrichment.config import load_config
from reading_priority.abstract_enrichment.metadata import population_ids, reserved_ids
from reading_priority.abstract_enrichment.reporting import (
    analyze, build_report, render_markdown)
from tests.abstract_fixtures import (
    config_and_checksum, fake_work, prepared_references, response_unit)


def make_snapshot(temporary):
    config, _ = config_and_checksum()
    references = prepared_references()
    units = {}
    for paper_id, abstract in (('1000', True), ('1001', False), ('1003', True)):
        paper = next(item for item in references['manifest']['papers']
                     if item['id'] == paper_id)
        key, unit = response_unit(config, references, paper_id, 0,
                                  work=fake_work(paper, abstract=abstract))
        units[key] = unit
    index_path = Path(temporary) / 'snapshot/index.json'
    index = build_snapshot(config, references, units, [], index_path.parent)
    return config, references, index_path, index


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        (cls.config, cls.references, cls.index_path,
         cls.index) = make_snapshot(cls.temporary.name)
        cls.quality = analyze(cls.config, cls.index_path)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_population_denominators_are_complete(self):
        coverage = self.quality['coverage']
        self.assertEqual(coverage['train']['total'], 2494)
        self.assertEqual(coverage['development']['total'], 2196)
        self.assertEqual(coverage['test']['total'], 596)
        self.assertEqual(coverage['train']['confirmed_work'], 2)
        self.assertEqual(coverage['train']['confirmed_usable_abstract'], 1)
        self.assertEqual(coverage['train']['not_attempted'], 2492)
        self.assertEqual(coverage['test']['confirmed_work'], 1)
        self.assertEqual(coverage['test']['confirmed_usable_abstract'], 1)
        self.assertEqual(self.quality['populations']['labels_used_for'],
                         'development-only coverage and missingness diagnostics')

    def test_matched_work_without_abstract_is_counted_separately(self):
        self.assertEqual(self.quality['coverage']['train']['confirmed_work'], 2)
        self.assertEqual(
            self.quality['coverage']['train']['confirmed_usable_abstract'], 1)
        self.assertIn('no_abstract',
                      self.quality['coverage']['train']['content_status'])

    def test_development_labels_exclude_reserved_and_test(self):
        rows = self.quality['label_coverage']['rows']
        self.assertEqual(set(rows), {'1', '2', '3', '4', '5'})
        self.assertEqual(sum(row['total'] for row in rows.values()), 2196)
        self.assertEqual(self.quality['label_coverage']['denominator'],
                         'development only')

    def test_lics_and_iclp_are_explicit(self):
        self.assertIn('lics', self.quality['by_venue']['test'])
        self.assertTrue(self.quality['iclp']['retained_in_training'])
        self.assertTrue(self.quality['iclp']['absent_from_test'])

    def test_conflicts_reuse_lengths_and_missingness_are_present(self):
        for key in ('counts', 'confidence_classes', 'invalid_doi_reasons'):
            self.assertIn(key, self.quality['conflicts'])
        self.assertIn('reused_work_groups', self.quality['reuse'])
        self.assertIn('raw_retrieved', self.quality['lengths'])
        self.assertIn('usable', self.quality['lengths'])
        self.assertIn('enriched', self.quality['metadata_comparison']['train'])
        self.assertIn('missing', self.quality['metadata_comparison']['train'])

    def test_audit_is_deterministic_bounded_and_non_reserved(self):
        audit = self.quality['audit']
        self.assertLessEqual(audit['selected_count'], 100)
        reserved = reserved_ids(self.config)
        for example in audit['selected']:
            self.assertNotIn(example['id'], reserved)
            self.assertIn(example['dataset'], ('train', 'test'))
            self.assertNotIn('label', example)
            self.assertFalse(audit['relevance_judgments_included'])
            self.assertFalse(audit['test_label_fields_included'])
        regenerated = analyze(self.config, self.index_path)
        self.assertEqual(audit['selected'], regenerated['audit']['selected'])


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        (cls.config, cls.references, cls.index_path,
         _) = make_snapshot(cls.temporary.name)
        cls.quality = analyze(cls.config, cls.index_path)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_low_coverage_recommends_collection_and_stays_awaiting_review(self):
        report = build_report(self.config, self.index_path, self.quality)
        self.assertEqual(report['recommendation'], 'collect-more-data')
        self.assertEqual(report['state'], 'awaiting-review')
        self.assertFalse(report['phase4_authorized'])
        self.assertIn('aggregate_usable_coverage', report['failed_criteria'])
        self.assertEqual(len(report['criteria']), 9)
        self.assertEqual(set(report['handoff']), {
            'changed_files', 'implementation_and_sources', 'coverage',
            'match_quality_and_conflicts', 'missingness_and_bias',
            'reproduction_instructions', 'resource_and_api_costs',
            'recommendation', 'limitations'})

    def test_integrity_failure_stops(self):
        quality = deepcopy(self.quality)
        quality['integrity']['passed'] = False
        report = build_report(self.config, self.index_path, quality)
        self.assertEqual(report['recommendation'], 'stop')
        self.assertFalse(report['phase4_authorized'])

    def test_all_criteria_pass_recommends_proceed_but_never_authorizes(self):
        quality = deepcopy(self.quality)
        for population in ('train', 'development', 'test'):
            row = quality['coverage'][population]
            row['attempted'] = row['total']
            row['not_attempted'] = 0
            row['confirmed_work'] = row['total']
            row['confirmed_usable_abstract'] = row['total']
            row['coverage'] = {'attempted': 1.0, 'confirmed_work': 1.0,
                               'confirmed_usable_abstract': 1.0}
            row['match_status'] = {'confirmed': row['total']}
            row['content_status'] = {'usable': row['total']}
        for population in ('train', 'development', 'test'):
            for row in quality['by_venue'][population].values():
                row['coverage'] = 1.0
                row['work_coverage'] = 1.0
            for row in quality['by_year'][population].values():
                row['coverage'] = 1.0
            for row in quality['by_decade'][population].values():
                row['coverage'] = 1.0
        for row in quality['label_coverage']['rows'].values():
            row['coverage'] = 1.0
        quality['label_coverage']['max_minus_min_coverage'] = 0.0
        quality['reuse']['quarantine_reasons'] = {}
        quality['conflicts']['counts'] = {}
        quality['integrity']['passed'] = True
        quality['acquisition_summary'] = {'paused': None, 'total_cost_usd': 0.0}
        quality['acquisition_completeness'] = {
            'unique_papers': 3090, 'transient_or_unattempted': 0,
            'fraction': 0.0}
        report = build_report(self.config, self.index_path, quality)
        self.assertEqual(report['recommendation'], 'proceed')
        self.assertEqual(report['failed_criteria'], [])
        self.assertEqual(report['state'], 'awaiting-review')
        self.assertFalse(report['phase4_authorized'])
        self.assertEqual(report['final_performance'], 'unmeasured')
        self.assertEqual(report['private_performance'], 'unknown')

    def test_markdown_records_all_handoff_sections_and_no_model_command(self):
        report = build_report(self.config, self.index_path, self.quality)
        markdown = render_markdown(report, self.quality)
        for heading in ('## Populations and denominators', '## Venue coverage',
                        '## Development-label coverage',
                        '## Matching, content and conflicts',
                        '## Reuse and quarantine', '## Abstract lengths',
                        '## Review criteria', '## Bibliographic audit',
                        '## Cost and runtime', '## Limitations',
                        '## Reproduction', '## Review request'):
            self.assertIn(heading, markdown)
        self.assertIn('Phase 4 is **not approved**', markdown)
        self.assertIn('Private performance: **unknown**', markdown)
        self.assertNotIn('scripts/abstracts.py acquire', markdown.split(
            '## Review request')[1])


if __name__ == '__main__':
    unittest.main()
