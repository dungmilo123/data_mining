import unittest

import numpy as np
from scipy import sparse

from reading_priority.data import Paper
from reading_priority.historical_ensemble.config import load_config
from reading_priority.historical_ensemble.features import (FeatureError,
                                                           HistoricalFeatures,
                                                           author_tokens, clean_text,
                                                           fixture_view, view)
from reading_priority.historical_ensemble.verification import synthetic_setup


class HistoricalFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/ensemble.json')
        cls.setup = synthetic_setup()

    def features(self, prediction=None):
        prediction = self.setup['test_views'] if prediction is None else prediction
        return HistoricalFeatures(self.setup['train_views'], prediction,
                                  self.setup['store'])

    def test_cleaner_nested_html_unicode_and_whitespace(self):
        self.assertEqual(clean_text('  &amp;lt;Tag&amp;gt;  LOGIC\tReasoning '),
                         '&lt;tag&gt; logic reasoning')
        self.assertEqual(clean_text('  &lt;Tag&gt;  LOGIC '), '<tag> logic')
        self.assertEqual(clean_text('  Données   &amp; ÉQUATIONS '), 'données & équations')
        self.assertEqual(clean_text('A\n\tB'), 'a b')

    def test_author_tokens_pre_clean_filter_and_full_names(self):
        self.assertEqual(author_tokens(' Alice Smith ,  Bob Jones '),
                         ['alice smith', 'bob jones'])
        self.assertEqual(author_tokens(' ,  , '), [])
        self.assertEqual(author_tokens('&amp;lt;Team&amp;gt; Member, Alice Smith'),
                         ['&lt;team&gt; member', 'alice smith'])
        self.assertEqual(author_tokens('&lt;Team&gt; Member, Alice Smith'),
                         ['<team> member', 'alice smith'])
        self.assertEqual(author_tokens('  Carol   Nguyễn  '), ['carol nguyễn'])

    def test_model_view_decodes_once_and_leaves_paper_unchanged(self):
        paper = Paper('x', 'A &amp;lt;b&amp;gt; Title', 'c&amp;av', 2020,
                      'Alice &amp; Bob', '10.1/x')
        model = view(paper)
        self.assertEqual(model.title, 'A &lt;b&gt; Title')
        self.assertEqual(model.venue, 'c&av')
        self.assertEqual(model.authors, 'Alice & Bob')
        self.assertEqual(paper.title, 'A &amp;lt;b&amp;gt; Title')
        self.assertEqual(paper.authors, 'Alice &amp; Bob')
        self.assertEqual(clean_text(model.title), 'a <b> title')

    def test_metadata_venue_year_affine_and_missing_indicator(self):
        features = self.features()
        train_years = [p.year for p in features.training if p.year is not None]
        median = float(np.median(train_years))
        self.assertAlmostEqual(features.metadata.year_median, median)
        metadata = features.metadata_predict
        venues = list(features.metadata.venue.categories_[0])
        self.assertIn('new-venue', [p.venue for p in features.prediction])
        unknown = next(index for index, paper in enumerate(features.prediction)
                       if paper.venue == 'new-venue')
        self.assertTrue(np.all(metadata[unknown, :len(venues)] == 0))
        missing = next(index for index, paper in enumerate(features.prediction)
                       if paper.year is None)
        self.assertAlmostEqual(metadata[missing, len(venues)], (median - 2021) / 5)
        empty_author = next(index for index, paper in enumerate(features.prediction)
                            if paper.authors == '')
        self.assertEqual(metadata[empty_author, -1], 1.0)
        self.assertEqual(features.metadata.n_features, len(venues) + 2)

    def test_metadata_fit_uses_training_only(self):
        features = self.features()
        before = features.metadata_predict.copy()
        sentinel = fixture_view('sentinel', 'Unseen title', 'never-seen', None, '')
        features2 = HistoricalFeatures(self.setup['train_views'], [sentinel],
                                       self.setup['store'])
        self.assertEqual(list(features2.metadata.venue.categories_[0]),
                         list(features.metadata.venue.categories_[0]))
        self.assertEqual(features2.metadata.year_median, features.metadata.year_median)
        sentinel_row = features2.metadata_predict[0]
        self.assertTrue(np.all(sentinel_row[:len(features2.metadata.venue.categories_[0])] == 0))
        self.assertAlmostEqual(sentinel_row[-2],
                               (features2.metadata.year_median - 2021) / 5)
        self.assertEqual(sentinel_row[-1], 1.0)
        self.assertTrue(np.array_equal(before, features.metadata_predict))

    def test_title_and_author_tfidf_training_only_csr(self):
        features = self.features()
        self.assertEqual(features.title_train.dtype, np.float64)
        self.assertEqual(features.author_train.dtype, np.float64)
        self.assertTrue(sparse.isspmatrix_csr(features.title_train))
        self.assertTrue(sparse.isspmatrix_csr(features.author_train))
        self.assertIn('alice smith', features.authors.vocabulary_)
        self.assertIn('bob jones', features.authors.vocabulary_)
        self.assertNotIn('new person', features.authors.vocabulary_)
        self.assertEqual(features.title_train.shape[0], len(self.setup['train_views']))
        self.assertEqual(features.title_predict.shape[0], len(self.setup['test_views']))
        self.assertGreater(features.title_train.shape[1], 0)
        self.assertGreater(features.author_train.shape[1], 0)

    def test_zero_prediction_rows(self):
        features = HistoricalFeatures(self.setup['train_views'], [],
                                      self.setup['store'])
        for variant in ('full', 'no-authors', 'no-lexical'):
            train, test = features.lexical(variant)
            self.assertEqual(train.shape[0], len(self.setup['train_views']))
            self.assertEqual(test.shape[0], 0)
            self.assertEqual(train.shape[1], test.shape[1])

    def test_empty_author_training_vocabulary_fails(self):
        train = [
            fixture_view('1', 'First title', 'cav', 2020, 'Unique One'),
            fixture_view('2', 'Second title', 'cav', 2021, 'Unique Two'),
        ]
        with self.assertRaises(FeatureError):
            HistoricalFeatures(train, [], self.setup['store'])

    def test_empty_title_training_vocabulary_fails(self):
        train = [fixture_view('1', '   ', 'cav', 2020, 'Alice Smith, Bob Jones'),
                 fixture_view('2', '', 'cav', 2021, 'Alice Smith, Bob Jones')]
        with self.assertRaises(FeatureError):
            HistoricalFeatures(train, [], self.setup['store'])

    def test_variant_scales_masks_and_no_renormalization(self):
        features = self.features()
        full_train, _ = features.lexical('full')
        no_authors_train, _ = features.lexical('no-authors')
        no_lexical_train, _ = features.lexical('no-lexical')
        metadata = sparse.csr_matrix(features.metadata_train)
        self.assertTrue(np.allclose(
            no_lexical_train.toarray(), (0.3 * metadata).toarray()))
        self.assertEqual(no_authors_train.shape[1],
                         features.title_train.shape[1] + features.metadata.n_features)
        self.assertEqual(full_train.shape[1],
                         features.title_train.shape[1] + features.author_train.shape[1]
                         + features.metadata.n_features)
        # Source blocks are not renormalized after concatenation.
        norms = np.linalg.norm(full_train.toarray(), axis=1)
        self.assertFalse(np.allclose(norms, 1.0))
        semantic_train, semantic_test = features.semantic('mpnet', 'full')
        self.assertTrue(np.allclose(
            semantic_train[:, -features.metadata.n_features:],
            features.metadata_train * 0.1))
        self.assertFalse(np.allclose(np.linalg.norm(semantic_train, axis=1), 1.0))
        self.assertEqual(semantic_test.shape[0], len(self.setup['test_views']))

    def test_no_character_or_doi_feature(self):
        features = self.features()
        self.assertFalse(any('char' in name for name in features.title.vocabulary_))
        self.assertFalse(any('char' in name for name in features.authors.vocabulary_))
        self.assertFalse(hasattr(features, 'char'))
        self.assertIsNone(self.config['features']['view']['title_length'])
        self.assertFalse(self.config['features']['view']['doi_id_predictors'])


if __name__ == '__main__':
    unittest.main()
