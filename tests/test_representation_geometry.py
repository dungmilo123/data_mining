import unittest

import numpy as np

from reading_priority.representation_inclusion.geometry import class_similarity, neighborhood


class RepresentationGeometryTests(unittest.TestCase):
    def test_class_pairs_match_independent_small_geometry_and_exclude_duplicates(self):
        matrix = np.array([[1., 0], [1., 0], [0, 1.], [0, 1.]])
        ids = ['a', 'b', 'c', 'd']
        labels = {'a': 5, 'b': 4, 'c': 1, 'd': 1}
        titles = {i: i for i in ids}
        result = class_similarity(matrix, ids, labels, titles, block_size=1)
        self.assertEqual(result['pairs']['positive_positive']['mean'], 1)
        self.assertEqual(result['pairs']['negative_negative']['mean'], 1)
        self.assertEqual(result['pairs']['between']['mean'], 0)
        self.assertEqual(result['separation'], 1)
        self.assertIsNone(result['standardized_separation'])
        self.assertIn('zero', result['undefined_reason'])
        titles['b'] = titles['a']
        result = class_similarity(matrix, ids, labels, titles)
        self.assertEqual(result['pairs']['positive_positive']['n_pairs'], 0)
        self.assertIsNone(result['separation'])

    def test_neighbor_lexical_ties_duplicate_group_exclusion_and_denominators(self):
        train = np.array([[1., 0], [1., 0], [1., 0]])
        query = np.array([[1., 0]])
        ids = ['999', '1000', 'duplicate']
        titles = {'999': 'first', '1000': 'second', 'duplicate': 'same title', 'q': 'Same Title'}
        result = neighborhood(train, query, ids, ['q'], {'999': 1, '1000': 5, 'duplicate': 5},
                              {'q': 4}, titles, {'q': 'lics'})
        self.assertEqual(result['rows'][0]['neighbor_ids'], ['1000', '999'])
        self.assertEqual(result['rows'][0]['n_neighbors'], 2)
        self.assertEqual(result['summaries']['lics']['positive_query_purity'], .5)
        self.assertEqual(result['summaries']['lics']['n_positive_queries'], 1)
        result = neighborhood(train, query, ids, ['q'], {'999': 1, '1000': 5, 'duplicate': 5},
                              {'q': 1}, titles, {'q': 'lics'})
        self.assertIsNone(result['summaries']['overall']['positive_query_purity'])
        self.assertTrue(result['summaries']['overall']['reason'])
