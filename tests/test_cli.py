"""Real-dispatcher acceptance with temporary outputs and immutable source checks."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from reading_priority.cli import write_json
from reading_priority.data import INPUTS, ROOT, sha256


class CliTests(unittest.TestCase):
    def run_cli(self, *args, success=True):
        result = subprocess.run([sys.executable, 'scripts/foundation.py', *map(str, args)],
                                cwd=ROOT, text=True, capture_output=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn('error', result.stderr.lower())
        return result

    def test_command_sequence_and_replay(self):
        before = {k: sha256(v) for k, v in INPUTS.items()}
        dataset_files = sorted(p.name for p in (ROOT/'datasets').iterdir())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = ROOT/'experiments/foundation.json'
            validated, splits, baseline = (tmp/name for name in ['validation.json', 'splits.json', 'baselines.json'])
            self.run_cli('validate-data', '--config', config, '--out', validated)
            report = json.loads(validated.read_text())
            self.assertEqual(report['expectation_discrepancies'], [])
            self.assertEqual(report['observed']['train']['rows'], 2494)
            a = self.run_cli('verify-evaluator', '--seed', 20261023, '--cases', 1000)
            b = self.run_cli('verify-evaluator', '--seed', 20261023, '--cases', 1000)
            self.assertEqual(a.stdout, b.stdout)
            self.run_cli('generate-splits', '--config', config, '--out', splits)
            again = tmp/'splits-again.json'
            self.run_cli('generate-splits', '--config', config, '--out', again)
            self.assertEqual(splits.read_bytes(), again.read_bytes())
            self.run_cli('run-baselines', '--config', config, '--splits', splits, '--out', baseline)
            repeated = tmp/'baselines-again.json'
            self.run_cli('run-baselines', '--config', config, '--splits', splits, '--out', repeated)
            a, b = json.loads(baseline.read_text()), json.loads(repeated.read_text())
            self.assertEqual(a['results'], b['results'])
            self.assertNotEqual(a['runtime'], b['runtime'])
            self.assertEqual(set(a), {'results', 'provenance', 'runtime'})
            provenance = a['provenance']
            for key in ['command', 'input_checksums', 'configuration_checksum', 'lock_checksum',
                        'manifest_checksum', 'python', 'dependencies', 'platform', 'machine',
                        'git_revision', 'git_dirty_state', 'seeds', 'random_policy_seed_offset']:
                self.assertIn(key, provenance)
            self.assertEqual(provenance['lock_checksum'], sha256(ROOT/'uv.lock'))
            self.assertEqual(provenance['manifest_checksum'], sha256(splits))
            # Replay rejects drift and never overwrites an existing report on failure.
            frozen = baseline.read_bytes()
            bad = json.loads(splits.read_text())
            bad['input_checksums']['train.csv'] = 'altered'
            splits.write_text(json.dumps(bad))
            error = self.run_cli('run-baselines', '--config', config, '--splits', splits, '--out', baseline, success=False)
            self.assertIn('replay', error.stderr)
            self.assertEqual(baseline.read_bytes(), frozen)
            self.assertFalse(any('submission' in p.name.lower() for p in tmp.iterdir()))
        self.assertEqual(before, {k: sha256(v) for k, v in INPUTS.items()})
        self.assertEqual(dataset_files, sorted(p.name for p in (ROOT/'datasets').iterdir()))

    def test_errors_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.run_cli('verify-evaluator', '--cases', 999, success=False)
            self.run_cli('validate-data', '--config', tmp/'missing.json', '--out', tmp/'out.json', success=False)
            malformed = tmp/'malformed.json'
            malformed.write_text('{')
            self.run_cli('validate-data', '--config', malformed, '--out', tmp/'out.json', success=False)
            bad_config = tmp/'config.json'
            bad_config.write_text('{}')
            self.run_cli('generate-splits', '--config', bad_config, '--out', tmp/'out.json', success=False)
            self.run_cli('validate-data', '--out', ROOT/'datasets/new.json', success=False)
            self.run_cli('validate-data', '--out', ROOT/'experiments/foundation.json', success=False)
            alias = tmp/'alias.json'
            alias.hardlink_to(INPUTS['Submission.csv'])
            self.run_cli('validate-data', '--out', alias, success=False)
            self.assertFalse((tmp/'out.json').exists())
        self.assertFalse((ROOT/'datasets/new.json').exists())

    def test_normal_runtime_does_not_import_reference(self):
        command = ("import sys; sys.path.insert(0, 'src'); import reading_priority.cli; "
                   "assert not any(k.startswith('tests') or k == 'foundation_reference' for k in sys.modules)")
        r = subprocess.run([sys.executable, '-c', command], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_json_write_failure_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out.json'
            out.write_text('original')
            with patch('reading_priority.cli.os.replace', side_effect=OSError('simulated')):
                with self.assertRaises(OSError):
                    write_json(out, {'x': 1})
            self.assertEqual(out.read_text(), 'original')
            self.assertEqual(list(Path(tmp).iterdir()), [out])
