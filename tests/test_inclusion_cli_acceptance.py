from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.inclusion_head.acceptance import proof_checks, verify
from reading_priority.inclusion_head.cli import HANDLERS, parser
from reading_priority.inclusion_head.config import InclusionError, STAGES, protocol_defaults


class CliTests(unittest.TestCase):
    def test_handlers_cover_every_declared_stage(self):
        self.assertEqual(set(HANDLERS), set(STAGES))
        for stage in STAGES:
            argv = [stage, '--run', 'run']
            if stage == 'reproduce':
                argv += ['--workdir', 'work']
            args = parser().parse_args(argv)
            self.assertEqual(args.stage, stage)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(['undeclared-stage', '--run', 'run'])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(['prepare'])
        reproduce = parser().parse_args(['reproduce', '--run', 'run', '--workdir', 'work'])
        self.assertEqual(reproduce.workdir, Path('work'))


class AcceptanceTests(unittest.TestCase):
    def test_missing_proofs_cannot_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'preservation.json').write_text('{}')
            self.assertEqual(proof_checks(run, {'source_fingerprint': 'x'}),
                             {'clean-reproduction.json': False, 'checks/index.json': False})
            with patch('reading_priority.inclusion_head.acceptance.validate_submissions',
                       return_value={'passed': True, 'mode': 'refusal'}), \
                 patch('reading_priority.inclusion_head.acceptance.verify_inventory',
                       return_value={}), \
                 patch('reading_priority.inclusion_head.acceptance.sha256',
                       return_value=protocol_defaults()['references'][
                           'change07_final_journal']['sha256']), \
                 patch('reading_priority.inclusion_head.acceptance.write_json',
                       return_value=None):
                with self.assertRaisesRegex(InclusionError, 'acceptance incomplete'):
                    verify(protocol_defaults(), 'checksum', run)


if __name__ == '__main__':
    unittest.main()
