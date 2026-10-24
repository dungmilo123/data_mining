import json
import unittest

from reading_priority.data import ROOT, sha256
from reading_priority.historical_ensemble.io import check_source_hashes
from reading_priority.historical_ensemble.protocol import fixture_manifest
from reading_priority.historical_ensemble.source import (SOURCE_FILES, SOURCE_HEAD,
                                                          portable_manifest)
from reading_priority.semantic import semantic_source_fingerprint


class HistoricalSourceTests(unittest.TestCase):
    def test_inspected_source_hashes_and_dirty_gitignore(self):
        checks = check_source_hashes()
        self.assertTrue(checks['available'])
        self.assertEqual(checks['head'], SOURCE_HEAD)
        self.assertEqual(checks['dirty_state'], [' M .gitignore'])
        self.assertEqual(checks['checks']['.gitignore']['sha256'],
                         'd6dad3abe2a141c8fc3adbc0e4ca2a8ee5440992e94ebffe3ccfd1cf887e7da0')

    def test_portable_manifest_excludes_payloads(self):
        manifest = portable_manifest()
        self.assertEqual(len(manifest['files']), len(SOURCE_FILES))
        paths = {entry['path'] for entry in manifest['files']}
        self.assertNotIn('gpt/results_embedding_ensemble/test_predictions.csv', paths)
        self.assertNotIn('gpt/results_embedding_ensemble/Submission.csv', paths)
        self.assertNotIn('gpt/embeddings', paths)
        self.assertFalse(manifest['license']['asserted'])
        self.assertEqual(len(manifest['mapping']), 18)
        self.assertEqual(len(manifest['discrepancies']), 9)

    def test_fixture_manifest_is_local_and_attributed(self):
        manifest = fixture_manifest()
        names = {entry['path'] for entry in manifest['files']}
        self.assertIn('reference.py', names)
        self.assertIn('synthetic.py', names)
        self.assertIn('source-provenance.json', names)
        self.assertIn('cross_version.py', names)
        provenance = json.loads((ROOT / 'tests/fixtures/historical_ensemble/'
                                 'source-provenance.json').read_text())
        self.assertFalse(provenance['historical_payloads_read'])
        self.assertEqual(provenance['runtime_imports'], [])
        self.assertFalse(provenance['license']['asserted'])

    def test_semantic_source_fingerprint_and_top_level_bytes_unchanged(self):
        self.assertEqual(semantic_source_fingerprint(),
                         'ecb94bc3d274e25dd8589f1959252210cf9e6c71470e68ad2c1cd67638b2dd9b')
        self.assertEqual(sha256(ROOT / 'src/reading_priority/semantic.py'),
                         '11359ace12be6c711b31140f0f59135dabdf4d6ef2f291c2f6e0245d648bd3c7')
        self.assertEqual(sha256(ROOT / 'scripts/semantic.py'),
                         '9960781fb2fce02a0557ffedd1f0e85e36a115f605ff0f3de05b487e66a45d19')


if __name__ == '__main__':
    unittest.main()
