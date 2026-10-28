"""Submission shape validation for the goal pipeline."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from reading_priority import data
from reading_priority.goal import cli


def write_rows(path, rows):
    Path(path).write_text('id,priority\n' + '\n'.join(f'{i},{p}' for i, p in rows) + '\n',
                          encoding='utf-8')


class SubmissionValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test = data.load_papers(data.INPUTS['test_formatted.csv'])
        cls.ids = sorted(p.id for p in cls.test.papers)

    def test_accepts_valid_submission(self):
        rows = [(pid, k + 1) for k, pid in enumerate(self.ids[:418])]
        rows += [(pid, 0) for pid in self.ids[418:]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sub.csv'
            write_rows(path, rows)
            self.assertEqual(cli.command_validate_submission(SimpleNamespace(csv=str(path))), 0)

    def test_rejects_missing_ids(self):
        rows = [(pid, k + 1) for k, pid in enumerate(self.ids[:10])]
        rows += [(pid, 0) for pid in self.ids[11:]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sub.csv'
            write_rows(path, rows)
            self.assertEqual(cli.command_validate_submission(SimpleNamespace(csv=str(path))), 1)

    def test_rejects_duplicate_positive_priority(self):
        rows = [(pid, 5) for pid in self.ids]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sub.csv'
            write_rows(path, rows)
            self.assertEqual(cli.command_validate_submission(SimpleNamespace(csv=str(path))), 1)

    def test_rejects_negative_and_nonfinite(self):
        for bad in ('-1', 'nan', 'inf'):
            rows = [(pid, 0) for pid in self.ids]
            rows[0] = (self.ids[0], bad)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'sub.csv'
                write_rows(path, rows)
                self.assertEqual(cli.command_validate_submission(
                    SimpleNamespace(csv=str(path))), 1, bad)


if __name__ == '__main__':
    unittest.main()
