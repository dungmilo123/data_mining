"""Saved-evidence reporting never needs predictive fits or encoders."""
from copy import deepcopy
import unittest

from reading_priority.data import ROOT
from reading_priority.conditional_priority.qualification import qualification_document
from reading_priority.validation_reliability.config import defaults, read_json
from reading_priority.validation_reliability.guards import no_predictive_fits, offline
from reading_priority.validation_reliability.report import render_report


class ReliabilityReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The preserved first attempt is a fixed reporting fixture, not a source
        # for any new partition, predictive fit, or scientific choice.
        run = ROOT / 'artifacts/change11/main-v1'
        partitions = ROOT / 'artifacts/change11/partitions-v1'
        if not (run / 'diagnostics.json').exists():
            raise unittest.SkipTest('Change 11 saved reporting fixture not restored')
        cls.protocol = read_json(run / 'protocol.json')
        cls.shift = read_json(partitions / 'shift.json')
        cls.matching = read_json(partitions / 'matching.json')
        cls.reliability = read_json(run / 'reliability.json')
        cls.comparison = read_json(run / 'comparison.json')
        cls.diagnostics = read_json(run / 'diagnostics.json')
        cls.decision = qualification_document(cls.comparison, clean_replay_verified=True)['recommendation']

    def render(self, comparison=None):
        with offline(), no_predictive_fits():
            return render_report(defaults(), self.protocol, self.shift, self.matching, self.reliability,
                                 self.comparison if comparison is None else comparison, self.diagnostics, self.decision)

    def test_replay_is_fit_free_portable_and_contains_measured_shift_and_error_evidence(self):
        text = self.render()
        self.assertEqual(text, self.render())
        for term in ('author_overlap', 'Semantic region', 'Density-weight median', 'Mean Brier',
                     'Delta p2.5', 'nondeployable', 'P(Label|X)', 'Private performance is **unknown**',
                     'Rating-1 inclusions', 'retain-incumbent', '--run "$RUN"'):
            self.assertIn(term, text)
        self.assertNotIn(str(ROOT), text)

    def test_saved_error_changes_are_reflected_in_report_without_refitting(self):
        changed = deepcopy(self.comparison)
        changed['partitions'][0]['variants']['A']['errors']['rating1_false_inclusions'] += 1
        self.assertNotEqual(self.render(), self.render(changed))


if __name__ == '__main__':
    unittest.main()
