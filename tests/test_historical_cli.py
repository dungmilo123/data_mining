import contextlib
import io
import unittest

from reading_priority.historical_ensemble.cli import _parser


class HistoricalCliTests(unittest.TestCase):
    def test_help_and_command_surface(self):
        text = _parser().format_help()
        for command in ('prepare', 'verify-equivalence', 'run', 'summarize',
                        'analyze-errors', 'audit', 'verify'):
            self.assertIn(command, text)
        commands = set(_parser()._subparsers._group_actions[0].choices)
        self.assertEqual(commands, {'prepare', 'verify-equivalence', 'run', 'summarize',
                                    'analyze-errors', 'audit', 'verify'})

    def test_unknown_option_is_rejected(self):
        with self.assertRaises(SystemExit) as context:
            with contextlib.redirect_stderr(io.StringIO()):
                _parser().parse_args(['run', '--unknown-option'])
        self.assertEqual(context.exception.code, 2)

    def test_run_requires_references_embeddings_cache(self):
        with self.assertRaises(SystemExit) as context:
            with contextlib.redirect_stderr(io.StringIO()):
                _parser().parse_args(['run', '--out', 'x.json'])
        self.assertEqual(context.exception.code, 2)

    def test_prepare_requires_out(self):
        with self.assertRaises(SystemExit) as context:
            with contextlib.redirect_stderr(io.StringIO()):
                _parser().parse_args(['prepare'])
        self.assertEqual(context.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
