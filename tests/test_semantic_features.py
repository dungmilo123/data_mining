from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse

from reading_priority.embeddings import EmbeddingStore, TitlePool
from reading_priority.semantic import REPRESENTATIONS
from reading_priority.semantic_features import SemanticFeatures


def feature_fixture():
    papers = tuple(SimpleNamespace(id=str(i), title=title) for i, title in enumerate(
        ('aaaa aaaa', 'aaaa aaaa', 'bbbb bbbb', 'bbbb bbbb', '漢漢')))
    pool = TitlePool(tuple((p.id, p.title) for p in papers))
    matrix = np.zeros((5, 768), dtype=np.float32)
    for i in range(5):
        matrix[i, i] = 1
    store = EmbeddingStore(pool, {'mpnet': matrix.copy(), 'bge': matrix.copy()},
                           pool.ids, pool.fingerprints, 'fixture')
    return papers, store


class SemanticFeatureTests(unittest.TestCase):
    def test_fold_local_vocab_sparse_hybrids_shapes_and_zero_validation_lexical(self):
        papers, store = feature_fixture()
        features = SemanticFeatures(papers[:4], store)
        training = features.transform(papers[:4])
        validation = features.transform(papers[4:])
        self.assertEqual(set(training), set(REPRESENTATIONS))
        self.assertEqual(features.training_ids, ('0', '1', '2', '3'))
        lexical_width = training['char'].shape[1]
        self.assertGreater(lexical_width, 0)
        self.assertEqual(validation['char'].nnz, 0)
        for name in ('mpnet', 'bge'):
            self.assertEqual(training[name].shape, (4, 768))
            self.assertEqual(training[name].dtype, np.float64)
            hybrid = training[f'{name}-char']
            self.assertTrue(sparse.issparse(hybrid))
            self.assertEqual(hybrid.shape, (4, lexical_width + 768))
            np.testing.assert_allclose(hybrid.multiply(hybrid).sum(axis=1), 1)
            np.testing.assert_allclose(validation[f'{name}-char'][:, :768].toarray(),
                                       validation[name])
        vectorizer = features.lexical._blocks[0][1]
        self.assertFalse(any('漢' in token for token in vectorizer.vocabulary_))

    def test_requested_order_and_no_metadata_predictors(self):
        papers, store = feature_fixture()
        features = SemanticFeatures(papers[:4], store)
        first = features.transform((papers[0], papers[3]))
        reversed_rows = features.transform((papers[3], papers[0]))
        for name in REPRESENTATIONS:
            left, right = first[name], reversed_rows[name]
            if sparse.issparse(left):
                left, right = left.toarray(), right.toarray()
            np.testing.assert_array_equal(left, right[::-1])
        # Bare id/title objects have no metadata attributes to access.
        self.assertEqual(first['mpnet'].shape, (2, 768))


if __name__ == '__main__':
    unittest.main()
