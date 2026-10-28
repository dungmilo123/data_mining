"""Read-only regression for the completed saved scientific/checking evidence."""
import unittest
from unittest.mock import patch

from reading_priority.data import ROOT
from reading_priority.validation_reliability.acceptance import verify
from reading_priority.validation_reliability.config import defaults, read_json
from reading_priority.validation_reliability.guards import no_predictive_fits, offline


class ReliabilityAcceptanceTests(unittest.TestCase):
    def test_json_native_receipt_acceptance_preflight_never_publishes_to_preserved_run(self):
        run = ROOT / 'artifacts/change11/main-v2'
        partitions = ROOT / 'artifacts/change11/partitions-v2'
        if not (run / 'report.md').exists():
            self.skipTest('completed Change 11 checking fixture not restored')
        # The normal CLI separately authenticates the current source/protocol.
        # Here only the acceptance builder is exercised on a preserved fixture;
        # publication is mocked, so this cannot certify or modify that old run.
        with offline(), no_predictive_fits(), patch('reading_priority.validation_reliability.acceptance.emit') as publish:
            result = verify(defaults(), read_json(run / 'protocol.json'), run, partitions)
        self.assertTrue(result['complete'])
        self.assertTrue(result['preservation']['passed'])
        publish.assert_called_once()
        self.assertEqual(publish.call_args.args[0], run / 'acceptance.json')


if __name__ == '__main__':
    unittest.main()
