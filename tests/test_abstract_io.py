import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from reading_priority.abstract_enrichment.config import EnrichmentError, load_config
from reading_priority.abstract_enrichment.io import (
    atomic_write, check_destination, preservation_inventory, verify_inventory)
from reading_priority.data import ROOT


def minimal_config(directory):
    return {
        'preservation': {
            'directories': [directory],
            'files': [],
            'excluded_suffixes': ['.pyc'],
            'excluded_parts': ['__pycache__'],
            'excluded_scripts': [],
            'excluded_prefixes': [],
        },
        'references': {},
    }


class OutputProtectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/abstracts.json')

    def test_protected_ancestor_and_exact_paths_are_rejected(self):
        for path in (
                ROOT / 'datasets/train.csv',
                ROOT / 'datasets/new-output.json',
                ROOT / 'artifacts/change04/final/results.json',
                ROOT / 'src/reading_priority/data.py',
                ROOT / 'experiments/abstracts.json',
                ROOT / 'README.md'):
            with self.subTest(path=path):
                with self.assertRaises(EnrichmentError):
                    check_destination(path, self.config)

    def test_symlink_destination_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            link = Path(temporary) / 'link.json'
            link.symlink_to(ROOT / 'datasets/train.csv')
            with self.assertRaises(EnrichmentError):
                check_destination(link, self.config)

    def test_hardlink_destination_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            link = Path(temporary) / 'hardlink.json'
            os.link(ROOT / 'datasets/train.csv', link)
            with self.assertRaises(EnrichmentError):
                check_destination(link, self.config)

    def test_failed_publication_preserves_prior_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'unit.json'
            path.write_bytes(b'{"old": true}\n')
            with mock.patch('reading_priority.abstract_enrichment.io.os.replace',
                            side_effect=OSError('simulated publication failure')):
                with self.assertRaises(OSError):
                    atomic_write(path, b'{"new": true}\n', self.config)
            self.assertEqual(path.read_bytes(), b'{"old": true}\n')
            leftovers = [item for item in Path(temporary).iterdir()
                         if item.name.startswith('tmp')]
            self.assertEqual(leftovers, [])


class PreservationTests(unittest.TestCase):
    def test_inventory_preserves_inputs_and_detects_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / 'preserved'
            directory.mkdir()
            first = directory / 'a.txt'
            first.write_text('original', encoding='utf-8')
            second = directory / 'b.txt'
            second.write_text('second', encoding='utf-8')
            config = minimal_config(str(directory))
            inventory = preservation_inventory(config)
            self.assertIn(str(first), inventory['files'])
            self.assertEqual(verify_inventory(inventory, config)['passed'], True)
            first.write_text('changed', encoding='utf-8')
            result = verify_inventory(inventory, config)
            self.assertFalse(result['passed'])
            self.assertIn(str(first), result['changed'])

    def test_repository_inventory_excludes_new_outputs_and_scripts(self):
        config, _ = load_config('experiments/abstracts.json')
        inventory = preservation_inventory(config)
        self.assertIn('datasets/train.csv', inventory['files'])
        self.assertIn('experiments/change04.md', inventory['files'])
        self.assertIn('artifacts/change04/final/acceptance.json', inventory['files'])
        self.assertFalse(any(name.startswith('artifacts/change05')
                             for name in inventory['files']))
        self.assertNotIn('scripts/abstracts.py', inventory['files'])
        self.assertNotIn('scripts/abstracts_acceptance.py', inventory['files'])


if __name__ == '__main__':
    unittest.main()
