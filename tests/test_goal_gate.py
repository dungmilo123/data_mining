"""Synthetic receipt fixtures test the gate, not any model's performance."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.goal import cli, policy, protocol, runner


class FixedGoalGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = protocol.load_training()
        built = protocol.ensure_splits(dataset)
        cls.digest = protocol.manifest_digest(built)
        labels = dataset.labels
        # Non-deployable label oracle: a complete receipt whose priorities the
        # gate can re-score (mean ~0.72 at the 66% control policy).
        oracle = {str(split.seed): {
            'gain': {i: (labels[i] - 1) / 4 for i in split.evaluate},
            'prob': {i: float(labels[i] > 1) for i in split.evaluate}} for split in built}
        result = runner.score_predictions('label-oracle-fixture', built, oracle, labels,
                                          policy.Policy(fraction=.66))
        cls.oracle = {**result.summary(), 'protocol_digest': cls.digest}

    def oracle_receipt(self):
        return copy.deepcopy(self.oracle)

    def receipt(self, score=.66, seeds=protocol.SEEDS):
        """Legacy-shaped receipt: self-reported fold scores, no priorities."""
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
        status, report = self.run_gate(self.oracle_receipt(), self.receipt(.9))
        self.assertEqual(status, 0)
        self.assertTrue(report['passed'])
        self.assertTrue(report['rescored'])
        self.assertLess(report['comparison']['t_ci_low'], 0)

    def test_self_reported_scores_without_priorities_cannot_pass(self):
        status, report = self.run_gate(self.receipt(.9))
        self.assertNotEqual(status, 0)
        self.assertFalse(report['passed'])
        self.assertFalse(report['rescored'])

    def test_edited_fold_score_is_detected_by_rescoring(self):
        receipt = self.oracle_receipt()
        receipt['rows'][3]['score'] += 1e-6
        receipt['mean'] = sum(row['score'] for row in receipt['rows']) / len(receipt['rows'])
        status, report = self.run_gate(receipt)
        self.assertNotEqual(status, 0)
        self.assertFalse(report['passed'])

    def test_priorities_must_cover_the_manifest_split(self):
        receipt = self.oracle_receipt()
        priorities = receipt['rows'][0]['priorities']
        del priorities[next(iter(priorities))]
        status, report = self.run_gate(receipt)
        self.assertNotEqual(status, 0)
        self.assertFalse(report['passed'])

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
