from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from reading_priority.representation_inclusion.assets import (
    REPOSITORIES, file_hashes, validate_upstream, verify_file)
from reading_priority.representation_inclusion.config import RepresentationError


class AssetTests(unittest.TestCase):
    def metadata(self, key):
        row = REPOSITORIES[key]
        required = ['README.md', 'adapter_config.json', row['weight']]
        return {'id': row['model'], 'sha': row['revision'], 'siblings': [
            {'rfilename': name, 'size': 1, 'blobId': row['card_blob'] if name == 'README.md' else 'blob',
             **({'lfs': {'sha256': row['weight_sha256']}} if name == row['weight'] else {})}
            for name in required]}

    def test_wrong_revision_missing_assets_and_wrong_adapter_fail(self):
        document = self.metadata('classification')
        validate_upstream('classification', document)
        for field, value in [('sha', 'main'), ('id', REPOSITORIES['proximity']['model']),
                             ('siblings', document['siblings'][:-1])]:
            changed = deepcopy(document)
            changed[field] = value
            with self.assertRaises(RepresentationError):
                validate_upstream('classification', changed)
        changed = deepcopy(document)
        changed['siblings'][-1]['lfs']['sha256'] = REPOSITORIES['proximity']['weight_sha256']
        with self.assertRaises(RepresentationError):
            validate_upstream('classification', changed)

    def test_corrupted_weight_cannot_match_lfs_or_git_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.bin'
            path.write_bytes(b'valid weights')
            hashes = file_hashes(path)
            for upstream in ({'size': hashes['size'], 'lfs': {'sha256': hashes['sha256']}},
                             {'size': hashes['size'], 'blobId': hashes['blob_id']}):
                verify_file(path, upstream)
                path.write_bytes(b'wrong weights')
                with self.assertRaises(RepresentationError):
                    verify_file(path, upstream)
                path.write_bytes(b'valid weights')


if __name__ == '__main__':
    unittest.main()
