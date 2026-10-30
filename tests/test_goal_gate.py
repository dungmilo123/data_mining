"""Synthetic receipt fixtures test the gate, not any model's performance."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.goal import cli, protocol


class FixedGoalGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = protocol.load_training()
        cls.digest = protocol.manifest_digest(protocol.ensure_splits(dataset))

    def receipt(self, score=.66, seeds=protocol.SEEDS):
        return {'candidate': 'synthetic-gate-contract-fixture-not-a-model',
                'mean': score, 'protocol_digest': self.digest,
                'rows': [{'seed': seed, 'score': score} for seed in seeds]}

    def run_gate(self, receipt, baseline=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'receipt.json'
            path.write_text(json.dumps(receipt))
            args = ['gate', '--challenger', str(path)]
            if baseline is not None:
                base = Path(directory) / 'baseline.json'
                base.write_text(json.dumps(baseline))
                args += ['--baseline', str(base)]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = cli.main(args)
            return status, json.loads(output.getvalue())

    def test_pilot_cannot_pass_even_above_target(self):
        status, report = self.run_gate(self.receipt(.9, (42,)))
        self.assertNotEqual(status, 0)
        self.assertFalse(report['passed'])

    def test_complete_target_is_not_vetoed_by_descriptive_interval(self):
        status, report = self.run_gate(self.receipt(), self.receipt(.68))
        self.assertEqual(status, 0)
        self.assertTrue(report['passed'])
        self.assertLess(report['comparison']['t_ci_low'], 0)

    def test_other_manifest_is_not_the_fixed_validator(self):
        receipt = self.receipt(.9)
        receipt['protocol_digest'] = 'another-manifest'
        status, report = self.run_gate(receipt)
        self.assertNotEqual(status, 0)
        self.assertFalse(report['passed'])

    def test_duplicate_seed_cannot_replace_a_missing_partition(self):
        receipt = self.receipt(.9)
        receipt['rows'][-1]['seed'] = 42
        status, report = self.run_gate(receipt)
        self.assertNotEqual(status, 0)
        self.assertFalse(report['passed'])

    def test_reported_mean_cannot_hide_subtarget_fold_scores(self):
        receipt = self.receipt(.65)
        receipt['mean'] = .9
        status, report = self.run_gate(receipt)
        self.assertNotEqual(status, 0)
        self.assertFalse(report['passed'])

    def test_target_cannot_be_lowered_with_cli_option(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as failure:
                cli.main(['gate', '--challenger', 'unused', '--threshold', '.5'])
        self.assertEqual(failure.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
