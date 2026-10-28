"""Feature-block contracts for the goal pipeline."""
import unittest

from reading_priority import data
from reading_priority.goal import features, protocol


class SpecterInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = data.load_papers(data.INPUTS['train.csv'], training=True)
        cls.test = data.load_papers(data.INPUTS['test_formatted.csv'])

    def test_title_rows_cover_both_populations(self):
        rows = features.specter_rows('title', self.train, self.test)
        self.assertEqual(len(rows), len(self.train.papers) + len(self.test.papers))
        ids = [row['id'] for row in rows]
        self.assertEqual(len(ids), len(set(ids)))
        by_id = {p.id: p.title for p in self.train.papers}
        for row in rows[:50]:
            if row['id'] in by_id:
                self.assertEqual(row['text'], by_id[row['id']])

    def test_full_rows_add_abstracts_when_available(self):
        if not features.ABSTRACTS.exists():
            self.skipTest('Change 05 abstract snapshot is not present')
        rows = features.specter_rows('full', self.train, self.test)
        self.assertEqual(len(rows), 3090)
        self.assertGreater(sum(' [SEP] ' in row['text'] for row in rows), 1000)

    def test_tfidf_vocabulary_is_fold_fit(self):
        fit_matrix, eval_matrix = features.tfidf_block(
            ['alpha beta gamma', 'alpha beta'], ['delta epsilon zeta'], 'word')
        self.assertGreater(fit_matrix.nnz, 0)
        self.assertEqual(eval_matrix.nnz, 0)

    def test_metadata_scaling_ignores_evaluation_rows(self):
        from reading_priority.goal import runner
        bundle = runner.build_bundle(use=())
        built = protocol.ensure_splits(self.train)[:1]
        split = built[0]
        block = runner.Block('meta')
        fit_a, _ = runner._sim(block, bundle, list(split.fit), list(split.evaluate))
        fit_b, _ = runner._sim(block, bundle, list(split.fit),
                               list(split.evaluate)[:100])
        self.assertTrue((fit_a == fit_b).all())

    def test_qwen_vectors_cover_all_supplied_ids(self):
        if not features.QWEN.exists():
            self.skipTest('Change 10 vector bundle is not present')
        ids, vectors = features.load_qwen()
        self.assertEqual(len(ids), 3090)
        self.assertEqual(vectors.shape, (3090, 1024))
        self.assertEqual(len(set(ids)), 3090)


if __name__ == '__main__':
    unittest.main()
