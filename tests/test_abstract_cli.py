import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.abstract_enrichment.cli import main
from reading_priority.abstract_enrichment.io import read_json, write_json
from reading_priority.splits import fingerprint
from tests.abstract_fixtures import (
    config_and_checksum, prepared_references, small_references)


class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = config_and_checksum()
        cls.references = prepared_references()

    def test_dispatcher_prepare_acquire_and_resume_with_local_transport(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / 'references.json'
            code = main(['prepare', '--config', 'experiments/abstracts.json',
                         '--out', str(prepared)])
            self.assertEqual(code, 0)
            document = read_json(prepared)
            self.assertEqual(len(document['manifest']['papers']), 3090)
            self.assertEqual(document['protocol']['outer_count'], 10)
            # A small scripted subset keeps the dispatcher proof fast while the
            # committed production plan still declares the complete population.
            small = small_references(self.config, document, count=6)
            small['acquisition_plan']['counts']['papers'] = 3090
            small['references_sha256'] = fingerprint(
                {key: value for key, value in small.items()
                 if key != 'references_sha256'})
            small_path = root / 'small-references.json'
            write_json(small_path, small)
            fixture = root / 'fixture.json'
            write_json(fixture, {
                'default': {'status': 404, 'body': {
                    'meta': {'count': 0, 'per_page': 20, 'cost_usd': 0},
                    'results': []}},
                'responses': {}})
            cache = root / 'cache'
            receipt = root / 'receipt.json'
            command = ['acquire', '--config', 'experiments/abstracts.json',
                       '--references', str(small_path), '--cache', str(cache),
                       '--out', str(receipt), '--receipt-out',
                       str(receipt), '--transport-fixture', str(fixture)]
            self.assertEqual(main(command), 0)
            first = read_json(receipt)
            self.assertGreater(first['responses'], 0)
            self.assertGreater(first['receipts'], 0)
            # Resuming unchanged complete units makes no new network calls and
            # therefore cannot add receipts.
            self.assertEqual(main(command), 0)
            second = read_json(receipt)
            self.assertEqual(second['responses'], first['responses'])
            self.assertEqual(second['receipts'], first['receipts'])

    def test_prepare_refuses_existing_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / 'references.json'
            out.write_text('{}', encoding='utf-8')
            code = main(['prepare', '--config', 'experiments/abstracts.json',
                         '--out', str(out)])
            self.assertEqual(code, 1)


if __name__ == '__main__':
    unittest.main()
