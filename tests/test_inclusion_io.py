import os
from pathlib import Path
import tempfile
import unittest

from reading_priority.inclusion_head.config import InclusionError
from reading_priority.inclusion_head.io import (check_destination, inventory, publish,
                                               verify_inventory)


def make_root(directory):
    root = Path(directory)
    (root / 'datasets').mkdir(parents=True)
    (root / 'datasets/train.csv').write_text('id,title\n')
    for number in range(1, 9):
        (root / f'artifacts/change{number:02d}').mkdir(parents=True)
    (root / 'artifacts/change07/final-consumption.json').write_text('{}')
    (root / 'experiments').mkdir()
    for name in ('foundation', 'classical', 'semantic', 'ensemble', 'abstracts',
                 'enriched_pilot', 'finalization', 'selection', 'inclusion'):
        (root / f'experiments/{name}.json').write_text('{}')
    (root / 'artifacts/change09').mkdir(parents=True)
    for name in ('src', 'scripts', 'tests', 'openspec'):
        (root / name).mkdir()
    (root / 'pyproject.toml').write_text('')
    (root / 'uv.lock').write_text('')
    return root


class DestinationTests(unittest.TestCase):
    def test_valid_existing_symlink_hardlink_and_protected_destinations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_root(directory)
            run = root / 'artifacts/change09/run'
            run.mkdir()
            valid = check_destination(run / 'file.json', run, root=root)
            self.assertEqual(valid, run / 'file.json')
            publish(valid, b'first', run, root=root)
            self.assertEqual(valid.read_bytes(), b'first')
            with self.assertRaisesRegex(InclusionError, 'existing output'):
                publish(valid, b'second', run, root=root)
            self.assertEqual(valid.read_bytes(), b'first')
            with self.assertRaisesRegex(InclusionError, 'inside its run namespace'):
                check_destination(root / 'datasets/train.csv', run, root=root)
            # A symlinked run component is refused even when its target is inside.
            real = root / 'artifacts/change09/real'
            real.mkdir()
            link = root / 'artifacts/change09/link'
            link.symlink_to(real)
            with self.assertRaisesRegex(InclusionError, 'symlink'):
                check_destination(link / 'file.json', link, root=root)
            # A symlink inside an otherwise valid run is refused.
            inside = run / 'inside'
            outside = root / 'outside'
            outside.mkdir()
            inside.symlink_to(outside)
            with self.assertRaisesRegex(InclusionError, 'symlink'):
                check_destination(inside / 'file.json', run, root=root)
            # Hardlink aliases are rejected because the destination already exists.
            protected = root / 'datasets/train.csv'
            hard = run / 'hard.json'
            os.link(protected, hard)
            with self.assertRaisesRegex(InclusionError, 'existing output'):
                check_destination(hard, run, root=root)
            self.assertEqual(protected.read_text(), 'id,title\n')

    def test_run_namespace_must_be_versioned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_root(directory)
            with self.assertRaisesRegex(InclusionError, 'versioned namespace'):
                check_destination(root / 'artifacts/change09/file.json',
                                  root / 'artifacts/change09', root=root)
            with self.assertRaisesRegex(InclusionError, 'inside its run namespace'):
                check_destination(root / 'artifacts/change09/other/file.json',
                                  root / 'artifacts/change09/run', root=root)


class InventoryTests(unittest.TestCase):
    def test_inventory_detects_protected_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_root(directory)
            before = inventory(root)
            verify_inventory(before, root=root)
            (root / 'artifacts/change08/extra.json').write_text('{}')
            with self.assertRaisesRegex(InclusionError, 'protected evidence changed'):
                verify_inventory(before, root=root)


if __name__ == '__main__':
    unittest.main()
