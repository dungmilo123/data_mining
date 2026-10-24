import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from reading_priority.finalization.config import load_config
import reading_priority.finalization.report as report_module


class ReportTests(unittest.TestCase):
    def test_report_replay_is_receipt_only_and_stops_for_review(self):
        config, _ = load_config('experiments/finalization.json')
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / 'run'
            (run / 'final').mkdir(parents=True)
            (run / 'submission').mkdir()
            (run / 'references.json').write_text(json.dumps({
                'configuration_checksum': 'config'}))
            receipt = {
                'decision': {'primary': 'semantic-krr-bge',
                             'fallback': 'classical-char'},
                'evaluation': {'candidates': {
                    'semantic-krr-bge': {'q': 0.5, 'r': 0.8, 'score': 0.61,
                                         'n_selected': 209,
                                         'n_worthwhile_recovered': 160},
                    'classical-char': {'q': 0.49, 'r': 0.79, 'score': 0.60,
                                       'n_selected': 209,
                                       'n_worthwhile_recovered': 158}},
                    'differences': {'primary-minus-fallback': {'score': 0.01}}},
                'audit': {'passed': True},
                'final_performance': 'measured once',
                'private_performance': 'unknown',
                'kaggle_action': 'none',
            }
            (run / 'decision.json').write_text(json.dumps({
                'decision': {'primary': 'semantic-krr-bge',
                             'fallback': 'classical-char'}}))
            (run / 'final/receipt.json').write_text(json.dumps(receipt))
            (run / 'submission/validation.json').write_text(json.dumps({
                'passed': True, 'candidate_id': 'semantic-krr-bge',
                'selected': 418, 'rows': 596,
                'policy': {'family': 'top-blend'},
                'checks': {'header': True}}))
            (run / 'submission/provenance.json').write_text(json.dumps({
                'csv_sha256': 'csv-sha', 'csv_bytes': 1000,
                'kaggle_action': 'none'}))
            (run / 'clean-reproduction.json').write_text(json.dumps({
                'passed': True, 'original_csv_sha256': 'csv-sha',
                'clean_csv_sha256': 'csv-sha', 'commands': [
                    {'argv': ['uv', 'sync', '--frozen']}]}))
            (run / 'comparison.json').write_text(json.dumps({
                'candidates': {
                    name: {'frozen': {'development-matched': {'score': {'mean': 0.6}}},
                           'original': {'development-matched': {'score': {'mean': 0.6}}}}
                    for name in ('semantic-krr-bge', 'classical-char')}}))
            (run / 'resources.json').write_text(json.dumps({
                'wall_seconds': 1.0, 'host_peak_rss_kib': 1000}))
            (run / 'execution-evidence.json').write_text(json.dumps({
                'commands': [{'argv': ['finalize.py', 'prepare'], 'exit_code': 0}]}))
            acceptance = {
                'complete': True,
                'deliverables': {'decision_and_rationale': True,
                                 'candidate_csv': True},
            }
            with mock.patch.object(report_module, 'verify_run',
                                   return_value=acceptance):
                result, text = report_module.report(config, run)
            self.assertTrue(result['complete'])
            self.assertIn('awaiting-human-review', text)
            self.assertIn('No Kaggle action', text)
            self.assertIn('Private performance:** unknown', text)
            self.assertTrue((run / 'report.md').is_file())
            self.assertEqual(json.loads((run / 'report.json').read_text())['status'],
                             'awaiting-human-review')
