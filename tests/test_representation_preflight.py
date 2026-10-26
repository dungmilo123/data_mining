import unittest

from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.preflight import classify_execution, require_smoke_checks


class PreflightFailureTests(unittest.TestCase):
    def test_implementation_and_integrity_errors_are_never_infeasible(self):
        for error in ('RepresentationError: exactly the verified adapter must be active',
                      'TypeError: implementation error', 'MemoryError',
                      'ImportError: dependency missing', 'corrupt model weights'):
            with self.subTest(error=error), self.assertRaises(RepresentationError):
                classify_execution({'exit_code': 1, 'stderr': error, 'limit_reason': None})

    def test_only_measured_resource_guard_can_establish_infeasibility(self):
        for reason in ('worker-rss-limit', 'worker-time-limit'):
            self.assertEqual(classify_execution({'exit_code': -9, 'limit_reason': reason}),
                             'resource-infeasible')
        self.assertEqual(classify_execution({'exit_code': 0, 'limit_reason': None}), 'completed')
        with self.assertRaises(RepresentationError):
            classify_execution({'exit_code': -9, 'limit_reason': None})

    def test_failed_result_integrity_blocks_instead_of_excluding_a_candidate(self):
        checks = dict.fromkeys(('repeat', 'smaller_batch', 'frozen', 'alignment', 'nondegenerate'), True)
        require_smoke_checks({'passed': True, 'checks': checks, 'encodes': 48})
        for name in checks:
            with self.assertRaises(RepresentationError):
                require_smoke_checks({'passed': False, 'checks': {**checks, name: False}, 'encodes': 48})
