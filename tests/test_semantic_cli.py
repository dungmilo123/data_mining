from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from copy import deepcopy

from reading_priority.data import ROOT
from reading_priority.semantic_cli import _parser
from reading_priority.semantic import SemanticError, historical_inventory, load_config
from reading_priority.semantic_io import write_json


class SemanticCliTests(unittest.TestCase):
    def test_verify_cannot_overwrite_consumed_sidecars(self):
        from reading_priority.semantic_cli import main
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / 'results.json'
            source.write_text('{}')
            sidecar = tmp / 'models.json'
            sidecar.write_text('{"unchanged": true}')
            with patch('reading_priority.semantic_cli.load_protocol', side_effect=AssertionError('analytical access')):
                self.assertEqual(main(['verify', '--results', str(source), '--out', str(sidecar)]), 1)
            self.assertEqual(sidecar.read_text(), '{"unchanged": true}')

    def run_cli(self, *args):
        return subprocess.run([sys.executable, 'scripts/semantic.py', *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True)

    def test_help_and_development_only_interface(self):
        commands = {'prepare', 'acquire-models', 'encode', 'run', 'summarize',
                    'analyze-errors', 'verify'}
        self.assertEqual(set(_parser()._subparsers._group_actions[0].choices), commands)
        for args in [('--help',)] + [(command, '--help') for command in commands]:
            result = self.run_cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
        for command in ('final', 'test', 'submit'):
            self.assertNotEqual(self.run_cli(command).returncode, 0)

    def test_malformed_or_unsupported_config_publishes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'bad.json'
            out = Path(tmp) / 'out.json'
            for text in ('{', '{"version": 999}', 'null'):
                config.write_text(text)
                result = self.run_cli('prepare', '--config', config, '--out', out)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('error:', result.stderr)
                self.assertFalse(out.exists())

    def test_prepare_dispatcher_writes_only_reference_metadata(self):
        config, _ = load_config(ROOT / 'experiments/semantic.json')
        before = historical_inventory(config)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'references.json'
            result = self.run_cli('prepare', '--out', out)
            self.assertEqual(result.returncode, 0, result.stderr)
            document = json.loads(out.read_text())
            self.assertEqual(document['historical_hashes'], before)
            self.assertEqual(document['checks']['outer_count'], 10)
            self.assertEqual(document['checks']['inner_count'], 30)
            self.assertIn('selection bias', document['comparator']['qualification'])
            self.assertEqual(len(document['classical_nested_winner']['outer_results']), 10)
            self.assertEqual(document['historical_public']['score'], 0.65882)
            self.assertEqual(set(Path(tmp).iterdir()), {out})
            saved = out.read_bytes()
            self.assertNotEqual(self.run_cli('prepare', '--out', out).returncode, 0)
            self.assertEqual(out.read_bytes(), saved)
        self.assertEqual(historical_inventory(config), before)

    def test_prepare_protects_history_and_aliases(self):
        for path in ('artifacts/change01/new.json', 'artifacts/change02/new.json',
                     'datasets/new.json', 'experiments/change02.md',
                     'experiments/classical.json'):
            result = self.run_cli('prepare', '--out', ROOT / path)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('protected', result.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = ROOT / 'artifacts/change02/results.json'
            link = tmp / 'alias.json'
            link.hardlink_to(source)
            with self.assertRaisesRegex(SemanticError, 'hardlinked'):
                write_json(link, {})
            link.unlink()
            link.symlink_to(source)
            with self.assertRaisesRegex(SemanticError, 'symlink'):
                write_json(link, {})
            directory = tmp / 'history'
            directory.symlink_to(source.parent, target_is_directory=True)
            with self.assertRaisesRegex(SemanticError, 'protected'):
                write_json(directory / 'new.json', {})

    def test_failed_publication_preserves_previous_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out.json'
            out.write_text('original')
            with patch('reading_priority.semantic_io.os.replace', side_effect=OSError('simulated')):
                with self.assertRaises(OSError):
                    write_json(out, {'new': True})
            self.assertEqual(out.read_text(), 'original')

    def test_real_dispatcher_synthetic_interrupt_resume_and_zero_fit_replay(self):
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.semantic import OUTER_ORDER
        from reading_priority.semantic_cli import main
        from reading_priority.semantic_models import fit_gain
        from reading_priority.models import ModelError
        context, store, parts, outer = nested_fixture()
        context.manifest = {'partitions': []}
        context.inner = {'partitions': []}
        for index, outer_id in enumerate(OUTER_ORDER):
            partition = {**deepcopy(outer), 'id': outer_id,
                         'role': 'development-matched' if index < 5 else 'development-general'}
            context.manifest['partitions'].append(partition)
            for j, part in enumerate(parts):
                context.inner['partitions'].append({**deepcopy(part),
                    'id': f'{outer_id}-inner-{j}', 'parent_outer_id': outer_id})
        references = {'original_protocol_hashes': {'synthetic': True}}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            embeddings = tmp / 'vectors' / 'index.json'
            embeddings.parent.mkdir()
            embeddings.write_text('{}')
            reference_path = tmp / 'references.json'
            reference_path.write_text('{}')
            out = tmp / 'results.json'
            out.write_text('prior completed bytes')
            args = ['run', '--references', str(reference_path), '--embeddings', str(embeddings),
                    '--cache', str(tmp / 'cache'), '--out', str(out)]
            calls = []
            def interrupted(*a, **kw):
                calls.append(True)
                if len(calls) == 2:
                    raise ModelError('synthetic interrupted fit')
                return fit_gain(*a, **kw)
            with patch('reading_priority.semantic_cli.load_execution_context', return_value=(context, store, references)):
                with patch('reading_priority.semantic_models.fit_gain', side_effect=interrupted):
                    self.assertEqual(main(args), 1)
                self.assertEqual(out.read_text(), 'prior completed bytes')
                completed = {p: p.read_bytes() for p in (tmp / 'cache').glob('*.json')}
                self.assertGreater(len(completed), 1)
                self.assertEqual(main(args), 0)
                first = json.loads(out.read_text())
                self.assertEqual(sum(len(f['outer_results']) for f in first['families']), 150)
                self.assertEqual(sum(len(f['outer_results']) for f in first['controls']), 50)
                self.assertGreater(first['runtime']['loaded_components'], 0)
                for p, data in completed.items():
                    self.assertEqual(p.read_bytes(), data)
                with patch('reading_priority.semantic_models.fit_gain', side_effect=AssertionError('fit')), \
                     patch('reading_priority.semantic_models.fit_inclusion', side_effect=AssertionError('fit')), \
                     patch('reading_priority.embeddings.FrozenEncoder.encode', side_effect=AssertionError('encode')):
                    self.assertEqual(main(args), 0)
                replay = json.loads(out.read_text())
                self.assertEqual(replay['runtime']['actual_executed_fits'], 0)
                for key in ('families', 'controls', 'nested_winner', 'identity'):
                    self.assertEqual(first[key], replay[key])

    def test_supplied_input_cache_and_output_aliases_fail_before_loading(self):
        from reading_priority.semantic_cli import main
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            supplied = tmp / 'references.json'
            supplied.write_text('{}')
            alias = tmp / 'alias.json'
            alias.hardlink_to(supplied)
            with patch('reading_priority.semantic_cli.load_execution_context', side_effect=AssertionError('loaded')):
                self.assertEqual(main(['run', '--references', str(supplied),
                    '--embeddings', str(tmp / 'vectors' / 'index.json'),
                    '--cache', str(tmp / 'cache'), '--out', str(alias)]), 1)


if __name__ == '__main__':
    unittest.main()
import json
