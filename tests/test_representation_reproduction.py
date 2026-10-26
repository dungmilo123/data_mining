import unittest

from reading_priority.representation_inclusion.reproduce import rebase_reference_locators


class ReproductionLocatorTests(unittest.TestCase):
    def test_only_verified_receipt_path_fields_are_rebased(self):
        original = {'path': '/physical/artifacts/ref.json', 'sha256': 'unchanged',
                    'title': '/physical/this is a title, not a locator',
                    'nested': [{'path': '/physical/datasets/train.csv', 'values': [0.1, 0.2]}]}
        changed = rebase_reference_locators(original, '/physical', '/origin')
        self.assertEqual(changed['path'], '/origin/artifacts/ref.json')
        self.assertEqual(changed['nested'][0]['path'], '/origin/datasets/train.csv')
        self.assertEqual(changed['nested'][0]['values'], original['nested'][0]['values'])
        self.assertEqual(changed['title'], original['title'])
        self.assertEqual(changed['sha256'], original['sha256'])
