import math
import unittest

import numpy as np
from scipy import sparse

from reading_priority.classical import load_config
from reading_priority.data import Paper
from reading_priority.features import (FeatureError, FittedFeatures,
                                        resolve_feature_spec)


def papers(specs):
    return tuple(Paper(str(index), title, venue, year, authors, doi)
                 for index, (title, venue, year, authors, doi) in enumerate(specs))


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/classical.json')

    def test_fixed_definitions(self):
        word = resolve_feature_spec('word', self.config['features'])
        char = resolve_feature_spec('char', self.config['features'])
        self.assertEqual(word.blocks[0][0].analyzer, 'word')
        self.assertEqual(word.blocks[0][0].ngram_range, (1, 2))
        self.assertEqual(char.blocks[0][0].analyzer, 'char_wb')
        self.assertEqual(char.blocks[0][0].ngram_range, (2, 5))
        self.assertEqual(char.blocks[0][0].max_features, 50000)
        defined = {feature: resolve_feature_spec(feature, self.config['features']).definition()
                   for feature in ('word', 'char', 'word-char', 'metadata', 'char-metadata')}
        self.assertEqual(len(defined), 5)
        self.assertEqual(defined['metadata']['blocks'][0]['fields'],
                         ['venue', 'year', 'title_length'])

    def test_sparse_and_deterministic(self):
        data = papers([('Alpha beta', 'kr', 2020, '', 'x'),
                       ('Beta gamma', 'cav', 2021, '', 'y'),
                       ('Gamma alpha', 'kr', 2022, '', 'z')])
        for feature in ('word', 'char', 'word-char', 'metadata', 'char-metadata'):
            with self.subTest(feature=feature):
                spec = resolve_feature_spec(feature, self.config['features'])
                first = FittedFeatures(spec).fit(data).transform(data)
                second = FittedFeatures(spec).fit(data).transform(data)
                self.assertTrue(sparse.issparse(first))
                self.assertEqual(first.shape[0], 3)
                self.assertGreater(first.shape[1], 0)
                self.assertTrue(np.isfinite(first.data).all())
                self.assertTrue((first != second).nnz == 0)

    def test_title_length_is_original_unicode_characters(self):
        titles = ['A', 'ββ', 'Straße', 'ＡＢ']
        data = papers([(title, 'kr', 2020, '', '') for title in titles])
        spec = resolve_feature_spec('metadata', self.config['features'])
        pipeline = FittedFeatures(spec).fit(data)
        matrix = pipeline.transform(data).toarray()
        # One venue column, then standardized year and title length.
        lengths = np.asarray([len(title) for title in titles], dtype=float)
        observed = matrix[:, 2]
        expected = (lengths - lengths.mean()) / lengths.std(ddof=0)
        np.testing.assert_allclose(observed, expected, atol=1e-12)

    def test_training_only_vocabulary_and_unseen_venue(self):
        train = papers([('shared token', 'kr', 2020, '', ''),
                        ('other token', 'cav', 2021, '', '')])
        validation = papers([('validation-onlytoken', 'lics', 2035, '', '')])
        spec = resolve_feature_spec('char-metadata', self.config['features'])
        pipeline = FittedFeatures(spec).fit(train)
        before = pipeline.transform(train)
        after = pipeline.transform(validation)
        self.assertTrue(sparse.issparse(after))
        self.assertEqual(before.shape[1], after.shape[1])
        # The venue one-hot block is first; an unseen venue is all zero.
        venue_width = len(pipeline.venue_categories_[0])
        self.assertEqual(after[:, :venue_width].nnz, 0)
        self.assertGreater(len(pipeline.metadata_fields_[0]), 0)

    def test_ids_authors_doi_are_not_features(self):
        base = ('Same title', 'kr', 2020, 'Author', 'doi-a')
        changed = ('Same title', 'kr', 2020, 'Different', 'doi-b')
        left = papers([base, ('Another title', 'cav', 2021, '', '')])
        right = papers([changed, ('Another title', 'cav', 2021, '', '')])
        for feature in ('word', 'char', 'word-char', 'metadata', 'char-metadata'):
            with self.subTest(feature=feature):
                spec = resolve_feature_spec(feature, self.config['features'])
                a = FittedFeatures(spec).fit(left).transform(left)
                b = FittedFeatures(spec).fit(right).transform(right)
                self.assertTrue((a != b).nnz == 0)

    def test_title_length_removal_only_removes_metadata_field(self):
        spec = resolve_feature_spec('metadata', self.config['features'],
                                    ('title_length',))
        self.assertNotIn('title_length', spec.definition()['blocks'][0]['fields'])
        spec = resolve_feature_spec('char-metadata', self.config['features'],
                                    ('title_length',))
        fields = spec.definition()['blocks'][1]['fields']
        self.assertEqual(fields, ['venue', 'year'])
        with self.assertRaises(FeatureError):
            resolve_feature_spec('metadata', self.config['features'], ('doi',))

    def test_empty_vocabulary_and_empty_input_fail(self):
        data = papers([('uniqueone', 'kr', 2020, '', ''),
                       ('uniquetwo', 'cav', 2021, '', '')])
        spec = resolve_feature_spec('word', self.config['features'])
        # min_df=2 and disjoint tokens leave no vocabulary.
        with self.assertRaises(FeatureError):
            FittedFeatures(spec).fit(data)
        with self.assertRaises(FeatureError):
            FittedFeatures(resolve_feature_spec('word', self.config['features'])).fit(())


if __name__ == '__main__':
    unittest.main()
