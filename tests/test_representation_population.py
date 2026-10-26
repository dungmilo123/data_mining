from copy import deepcopy
import hashlib
import unittest

from reading_priority.representation_inclusion.authority import authority_finding
from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.population import DevelopmentScope


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.scope = DevelopmentScope((('a', 'Original title'), ('b', 'Other title')),
                                      frozenset({'reserved'}), frozenset({'reserved title'}))

    def test_all_metadata_rejected_before_label_sentinel_lookup(self):
        class Sentinel:
            def labels_for(self, ids):
                raise AssertionError('label sentinel accessed')
        for identity in ('reserved', 'test'):
            with self.assertRaises(RepresentationError):
                self.scope.labels_for(['a', identity], Sentinel())

    def test_reserved_title_alias_and_test_requests_are_rejected(self):
        rows = self.scope.rows(['a'])
        for identity, title in [('reserved', 'Reserved title'), ('a', 'Reserved title'),
                                ('test', 'Original title'), ('a', 'Changed title')]:
            changed = [{'id': identity, 'title': title,
                        'input_sha256': hashlib.sha256(title.encode()).hexdigest()}]
            with self.assertRaises(RepresentationError):
                self.scope.validate_rows(changed)
        with self.assertRaises(RepresentationError):
            self.scope.validate_rows(rows, phase='submission')
        for field in ('Label', 'venue', 'authors', 'doi', 'abstract', 'year'):
            changed = deepcopy(rows)
            changed[0][field] = 'forbidden'
            with self.assertRaises(RepresentationError):
                self.scope.validate_rows(changed)

    def test_existing_permissions_do_not_authorize_representation(self):
        finding = authority_finding()
        self.assertFalse(finding['changed_representation_authorized'])
        self.assertEqual(len(finding['evidence']), 3)
        self.assertTrue(all(not r['permits_encoder_replacement'] for r in finding['evidence']))
        self.assertEqual(finding['new_final_evaluations'], 0)


if __name__ == '__main__':
    unittest.main()
