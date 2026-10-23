import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reading_priority.classical import load_config, load_context, prepare_protocol
from reading_priority.classical_cli import write_json, write_markdown
from reading_priority.data import INPUTS, ROOT, sha256


class ClassicalCliTests(unittest.TestCase):
    def run_cli(self, *args, success=True):
        result = subprocess.run([sys.executable, 'scripts/classical.py', *map(str, args)],
                                cwd=ROOT, text=True, capture_output=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn('error', result.stderr.lower())
        return result

    def test_help_and_foundation_unchanged(self):
        self.run_cli('--help')
        for command in ('prepare-protocol', 'run', 'summarize', 'decompose',
                        'analyze-errors', 'global-oracle'):
            self.run_cli(command, '--help')
        from reading_priority import classical_cli
        choices = classical_cli._parser()._subparsers._group_actions[0].choices
        self.assertEqual(set(choices), {'prepare-protocol', 'run', 'summarize',
                                        'decompose', 'analyze-errors',
                                        'global-oracle'})

    def test_global_oracle_reports_every_development_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'oracle.json'
            self.run_cli('global-oracle', '--config',
                         ROOT / 'experiments/classical.json', '--out', out)
            document = json.loads(out.read_text())
            self.assertTrue(document['diagnostic_only'])
            self.assertFalse(document['deployable'])
            self.assertEqual(len(document['per_split']), 10)
            self.assertEqual(set(document['aggregates']),
                             {'development-matched', 'development-general'})
            for split in document['per_split']:
                self.assertEqual(split['n'], 298)
                self.assertEqual(len(split['curve']), 299)
                best = max(row['score'] for row in split['curve'])
                self.assertEqual(split['score'], best)
                self.assertEqual(split['n_selected'],
                                 len(split['selected_ids']))
                self.assertEqual(split['curve'][0]['score'], 0.0)
            for role in document['aggregates'].values():
                self.assertEqual(len(role['mean_curve']), 299)
        foundation = subprocess.run([sys.executable, 'scripts/foundation.py', '--help'],
                                    cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(foundation.returncode, 0, foundation.stderr)

    def test_prepare_protocol_is_deterministic_and_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / 'inner.json'
            self.run_cli('prepare-protocol', '--config', ROOT / 'experiments/classical.json',
                         '--out', out)
            document = json.loads(out.read_text())
            self.assertEqual(len(document['partitions']), 30)
            self.assertEqual(document['checks']['validation_sizes'], [298])
            again = tmp / 'inner-again.json'
            self.run_cli('prepare-protocol', '--config', ROOT / 'experiments/classical.json',
                         '--out', again)
            self.assertEqual(out.read_bytes(), again.read_bytes())
            with self.assertRaises(ValueError):
                write_json(out, document, [out])
            self.assertEqual(json.loads(out.read_text())['schema_version'], 1)

    def test_malformed_configuration_and_protected_destinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            malformed = tmp / 'bad.json'
            malformed.write_text('{')
            out = tmp / 'out.json'
            self.run_cli('prepare-protocol', '--config', malformed, '--out', out,
                         success=False)
            self.assertFalse(out.exists())
            self.run_cli('prepare-protocol', '--config', ROOT / 'experiments/classical.json',
                         '--out', ROOT / 'datasets/new.json', success=False)
            self.run_cli('prepare-protocol', '--config', ROOT / 'experiments/classical.json',
                         '--out', ROOT / 'src/reading_priority/../../datasets/new.json',
                         success=False)
            self.assertFalse((ROOT / 'datasets/new.json').exists())
            self.run_cli('prepare-protocol', '--config', ROOT / 'experiments/classical.json',
                         '--out', ROOT / 'experiments/classical.json', success=False)
            self.assertEqual(sha256(ROOT / 'experiments/classical.json'),
                             sha256(ROOT / 'experiments/classical.json'))
            run_out = tmp / 'results.json'
            self.run_cli('run', '--config', ROOT / 'experiments/classical.json',
                         '--inner-splits', ROOT / 'artifacts/change02/inner-splits.json',
                         '--out', run_out,
                         '--cache', ROOT / 'datasets/cache', success=False)
            self.assertFalse(run_out.exists())

    def test_symlink_and_hardlink_aliases_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            symlink = tmp / 'link.json'
            symlink.symlink_to(INPUTS['Submission.csv'])
            with self.assertRaises(ValueError):
                write_json(symlink, {'x': 1})
            hardlink = tmp / 'alias.json'
            hardlink.hardlink_to(INPUTS['Submission.csv'])
            with self.assertRaises(ValueError):
                write_json(hardlink, {'x': 1})
            protected_dir = ROOT / 'artifacts/change01/new.json'
            with self.assertRaises(ValueError):
                write_json(protected_dir, {'x': 1})
            self.assertFalse(protected_dir.exists())

    def test_write_failure_preserves_existing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out.json'
            out.write_text('original')
            with patch('reading_priority.classical_cli.os.replace',
                       side_effect=OSError('simulated')):
                with self.assertRaises(OSError):
                    write_json(out, {'x': 1})
            self.assertEqual(out.read_text(), 'original')
            report = Path(tmp) / 'report.md'
            report.write_text('original')
            with patch('reading_priority.classical_cli.os.replace',
                       side_effect=OSError('simulated')):
                with self.assertRaises(OSError):
                    write_markdown(report, 'new')
            self.assertEqual(report.read_text(), 'original')

    def test_extension_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_json(Path(tmp) / 'x.md', {})
            with self.assertRaises(ValueError):
                write_markdown(Path(tmp) / 'x.json', 'x')


if __name__ == '__main__':
    unittest.main()
