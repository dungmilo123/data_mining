"""NPZ loading must stay bounded by the cache, not population times cache."""
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from reading_priority.goal import protocol, runner


class SpecterMemoryTests(unittest.TestCase):
    def test_bundle_reorders_npz_without_population_sized_copies(self):
        # The previous row-view comprehension retained 256 full arrays (~64 MiB).
        # Keep this fixture small enough that a regression is safe in the suite.
        ids = [str(i) for i in range(256)]
        vectors = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
        papers = [SimpleNamespace(id=pid, title=f'Paper {pid}', venue='kr',
                                  year=2025, authors='') for pid in reversed(ids)]
        dataset = SimpleNamespace(papers=papers, labels={pid: 1 for pid in ids})
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            (cache / 'embeddings').mkdir()
            np.savez(cache / 'embeddings/specter-title.npz', ids=np.array(ids), vectors=vectors)
            was_tracing = tracemalloc.is_tracing()
            if was_tracing:
                self.skipTest('requires an isolated allocation trace')
            with patch.object(protocol, 'CACHE', cache), patch.object(
                    protocol, 'load_training', return_value=dataset):
                tracemalloc.start()
                try:
                    result = runner.build_bundle(use=('specter',))
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
        self.assertEqual(result.ids, list(reversed(ids)))
        np.testing.assert_array_equal(result.dense['specter'], vectors[::-1])
        self.assertLess(peak, vectors.nbytes * 32,
                        'NPZ loader retained a full matrix per requested row')


if __name__ == '__main__':
    unittest.main()
