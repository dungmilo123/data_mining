from dataclasses import replace
import unittest

import numpy as np

from reading_priority.data import Paper
from reading_priority.validation_reliability.config import ReliabilityError, defaults
from reading_priority.validation_reliability.shift import (
    author_tokens, density_weights, domain_cv, nearest_distances, observable, semantic_summaries)


class ReliabilityShiftTests(unittest.TestCase):
    def test_missing_authors_punctuation_case_and_title_lengths(self):
        source = Paper('a', 'Repeated title!', 'cav', 2018, 'Alice, BOB', '')
        test = replace(source, id='b', authors='alice; Bob!', year=2026)
        self.assertEqual(author_tokens(source.authors), author_tokens(test.authors))
        rows = observable([source, test, replace(test, id='c', authors='   ')], [source])
        self.assertEqual(rows[1]['author_overlap_count'], 2)
        self.assertEqual(rows[2]['author_missing'], 1)
        self.assertEqual(rows[0]['doi_missing'], 1)
        self.assertEqual([r['year_bucket'] for r in rows], [0, 2, 2])
        self.assertEqual(rows[0]['title_length'], len(source.title))

    def test_same_title_neighbours_excluded_in_both_populations(self):
        matrix = np.asarray([[1., 0.], [1., 0.], [0., 1.]])
        result = nearest_distances(matrix, matrix, ['same', 'same', 'other'], ['same', 'same', 'other'])
        np.testing.assert_array_equal(result, [1., 1., 1.])
        with self.assertRaisesRegex(ReliabilityError, 'distinct-title'):
            nearest_distances(matrix[:2], matrix[:2], ['same']*2, ['same']*2)

    def test_semantic_identity_replays_without_rating_labels(self):
        rng = np.random.default_rng(12)
        matrix = rng.normal(size=(64, 40))
        papers = tuple(Paper(str(i), f'Paper {i}', 'cav', 2020, '', '') for i in range(64))
        a = semantic_summaries(matrix[:32], matrix[32:], papers[:32], papers[32:], defaults()['domain'])
        b = semantic_summaries(matrix[:32], matrix[32:], papers[:32], papers[32:], defaults()['domain'])
        self.assertEqual(a['identity'], b['identity'])
        self.assertEqual(len(a['pca'][0]), 32)
        self.assertEqual(len(set(a['clusters'])), 8)

    def test_domain_folds_group_repeated_titles_and_fail_single_class(self):
        papers = tuple(Paper(str(i), f'Group {i//2}', 'cav' if i % 3 else 'kr',
                             2016 + i % 11, '', '') for i in range(60))
        labels = [i % 2 for i in range(60)]
        settings = defaults()['domain']
        result = domain_cv(papers, labels, np.zeros((60, 32)), 'metadata', .1, settings)
        lookup = {p.id: p.title for p in papers}
        for fold in result['folds']:
            self.assertFalse({lookup[i] for i in fold['train_ids']} & {lookup[i] for i in fold['validation_ids']})
        self.assertEqual(len(result['probabilities']), 60)
        with self.assertRaisesRegex(ReliabilityError, 'both domain'):
            domain_cv(papers, [0]*60, np.zeros((60, 32)), 'metadata', .1, settings)

    def test_density_rule_clipping_normalization_and_ess(self):
        result = density_weights([.1, .2, .5, .99])
        weights = np.asarray(result['values'])
        self.assertAlmostEqual(weights.mean(), 1)
        self.assertAlmostEqual(result['ess'], weights.sum()**2 / (weights**2).sum())
        self.assertEqual(result['clipped_fraction'], .25)
        self.assertFalse(result['training_use'])


if __name__ == '__main__':
    unittest.main()
