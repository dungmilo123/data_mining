import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from reading_priority.data import INPUTS, load_papers
from reading_priority.finalization.config import load_config
from reading_priority.finalization.submission import (render_csv, _selection_counts,
                                                      validate_submission)


class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/finalization.json')
        cls.test = load_papers(INPUTS['test_formatted.csv'])
        cls.ids = tuple(sorted(paper.id for paper in cls.test.papers))

    def _bundle(self, directory, candidate_id='classical-char'):
        bundle = Path(directory) / 'submission'
        bundle.mkdir(parents=True)
        candidate = next(item for item in self.config['candidates']
                         if item['id'] == candidate_id)
        count = _selection_counts(candidate, 596)
        selected = list(self.ids[:count])
        if candidate['policy']['family'] == 'top-blend':
            priority = {identity: count - index
                        for index, identity in enumerate(self.ids[:count])}
        else:
            values = np.linspace(10.0, 1.0, count)
            priority = {identity: float(values[index])
                        for index, identity in enumerate(self.ids[:count])}
        for identity in self.ids[count:]:
            priority[identity] = 0.0
        (bundle / 'configuration.json').write_text(json.dumps({
            'candidate': candidate, 'policy': candidate['policy']}))
        (bundle / 'predictions.json').write_text(json.dumps({
            'candidate_id': candidate_id, 'selected_ids': selected,
            'priority': [[identity, value] for identity, value in sorted(
                priority.items())]}))
        (bundle / 'submission.csv').write_bytes(
            render_csv(candidate, priority, self.ids))
        return bundle, candidate, selected, priority

    def test_valid_ceiling_and_historical_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            for candidate_id, expected in (('classical-char', 418),
                                           ('historical-bge', 387)):
                bundle, candidate, _, _ = self._bundle(
                    Path(directory) / candidate_id, candidate_id)
                report = validate_submission(self.config, bundle,
                                             expected_candidate=candidate)
                self.assertTrue(report['passed'], report)
                self.assertEqual(report['selected'], expected)
                self.assertEqual(report['rows'], 596)
                self.assertEqual(report['unique_ids'], 596)
                self.assertEqual(report['csv_sha256'],
                                 __import__('hashlib').sha256(
                                     (bundle / 'submission.csv').read_bytes()).hexdigest())

    def test_corruption_reports_fail_structurally(self):
        cases = {
            'header': lambda text: text.replace('id,priority', 'priority,id', 1),
            'extra_header': lambda text: text.replace('id,priority', 'id,priority,x', 1),
            'missing': lambda text: '\n'.join(text.splitlines()[:-1]) + '\n',
            'duplicate': lambda text: text.replace(text.splitlines()[1].split(',')[0],
                                                   text.splitlines()[2].split(',')[0], 1),
            'extra': lambda text: text.replace(text.splitlines()[1].split(',')[0],
                                               '999999', 1),
            'nan': lambda text: text.replace('1\n', 'nan\n', 1),
            'negative': lambda text: text.replace('1\n', '-1\n', 1),
            'tie': lambda text: text.replace(text.splitlines()[2].split(',')[1],
                                             text.splitlines()[1].split(',')[1], 1),
            'order': lambda text: '\n'.join([text.splitlines()[0],
                                             text.splitlines()[2],
                                             text.splitlines()[1],
                                             *text.splitlines()[3:]]) + '\n',
        }
        for name, mutate in cases.items():
            with tempfile.TemporaryDirectory() as directory:
                bundle, candidate, _, _ = self._bundle(directory)
                path = bundle / 'submission.csv'
                path.write_text(mutate(path.read_text()))
                report = validate_submission(self.config, bundle,
                                             expected_candidate=candidate)
                self.assertFalse(report['passed'], name)
                self.assertIn('csv_sha256', report)

    def test_changed_mask_and_count_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, candidate, selected, priority = self._bundle(directory)
            predictions = json.loads((bundle / 'predictions.json').read_text())
            predictions['selected_ids'] = predictions['selected_ids'][:-1]
            (bundle / 'predictions.json').write_text(json.dumps(predictions))
            self.assertFalse(validate_submission(
                self.config, bundle, expected_candidate=candidate)['passed'])
        with tempfile.TemporaryDirectory() as directory:
            bundle, candidate, selected, priority = self._bundle(directory)
            predictions = json.loads((bundle / 'predictions.json').read_text())
            excluded = self.ids[-1]
            predictions['priority'] = [[identity, 1 if identity == excluded else value]
                                       for identity, value in predictions['priority']]
            (bundle / 'predictions.json').write_text(json.dumps(predictions))
            self.assertFalse(validate_submission(
                self.config, bundle, expected_candidate=candidate)['passed'])

    def test_render_repeatability(self):
        bundle, candidate, selected, priority = self._bundle(tempfile.mkdtemp())
        first = render_csv(candidate, priority, self.ids)
        second = render_csv(candidate, priority, self.ids)
        self.assertEqual(first, second)
        self.assertTrue(first.startswith(b'id,priority\n'))
        self.assertTrue(first.endswith(b'\n'))
