"""Focused contracts for label-free retrieval folds.

These tests exercise the retrieval/leakage rules that the dispatcher and worker
depend on: own-title-group exclusion, unique support groups, fit-only labels,
deterministic tie-breaking and content-bound fingerprints/digests.
"""
import unittest

import numpy as np

from reading_priority.goal.retrieval_data import RetrievalIndex


def build_index(ids=None, titles=None, vectors=None):
    ids = ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'x', 'y') if ids is None else ids
    titles = ('Alpha', ' ALPHA ', 'Beta', 'Gamma', 'Delta', 'Epsilon',
              'Zeta', 'Eta', 'Alpha!', 'Theta') if titles is None else titles
    vectors = np.asarray([
        [1.0, 0.0],   # a
        [1.0, 0.0],   # b, same normalized title as a
        [0.9, 0.1],   # c
        [0.0, 1.0],   # d
        [0.8, 0.2],   # e
        [0.7, 0.3],   # f
        [0.6, 0.4],   # g
        [1.0, 0.0],   # h, different title, identical vector (exact score tie)
        [1.0, 0.0],   # x, held-out copy of the alpha title
        [0.5, 0.5],   # y
    ], dtype=np.float32) if vectors is None else np.asarray(vectors, dtype=np.float32)
    return RetrievalIndex(ids, vectors, titles)


class RetrievalFoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index()
        cls.fit = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
        cls.labels = {'a': 5, 'b': 4, 'c': 3, 'd': 2,
                      'e': 3, 'f': 4, 'g': 5, 'h': 2}

    def test_retrieval_excludes_own_group_and_dedupes_groups(self):
        fold = self.index.make_fold(42, self.fit, ['x'], ['y'], self.labels)
        self.assertEqual(set(fold['neighbors']), set(self.fit + ['x', 'y']))
        # Query x carries the alpha title; neither alpha training episode a/b
        # may become support. h (eta) has an identical vector, not a title
        # duplicate, so it is a valid best group.
        self.assertEqual(fold['neighbors']['x'][:4], ['h', 'c', 'e', 'f'])
        self.assertNotIn('a', fold['neighbors']['x'])
        self.assertNotIn('b', fold['neighbors']['x'])
        # Query a is a training episode: it must not retrieve itself or its
        # same-title sibling, despite carrying the alpha label itself.
        self.assertEqual(fold['neighbors']['a'][:4], ['h', 'c', 'e', 'f'])
        self.assertNotIn('a', fold['neighbors']['a'])
        self.assertNotIn('b', fold['neighbors']['a'])
        # a/b/h tie on the same score. b is dropped with a's alpha group and
        # the remaining tie breaks on ascending string ID: a then h.
        self.assertEqual(fold['neighbors']['c'][:3], ['a', 'h', 'e'])
        self.assertNotIn('b', fold['neighbors']['c'])

    def test_every_reference_is_fit_only_with_unique_title_groups(self):
        fold = self.index.make_fold(42, self.fit, ['x'], ['y'], self.labels)
        fit_set = set(self.fit)
        for query, references in fold['neighbors'].items():
            self.assertEqual(len(references), len(set(references)))
            self.assertNotIn(query, references)
            keys = [self.index.groups_by_id[pid] for pid in references]
            self.assertEqual(len(keys), len(set(keys)),
                             f'{query}: duplicate title groups in {references}')
            self.assertNotIn(self.index.groups_by_id[query], keys)
            self.assertTrue(set(references) <= fit_set)

    def test_same_title_different_id_never_shortcuts_its_label(self):
        low = dict(self.labels)
        low['a'] = 1
        high = dict(self.labels)
        high['a'] = 5
        first = self.index.make_fold(42, self.fit, ['x'], ['y'], low)
        second = self.index.make_fold(42, self.fit, ['x'], ['y'], high)
        self.assertEqual(first['neighbors'], second['neighbors'])
        self.assertNotIn('a', second['neighbors']['x'])
        self.assertNotIn('b', second['neighbors']['x'])
        self.assertNotIn('a', second['neighbors']['a'])
        self.assertNotEqual(first['digest'], second['digest'])

    def test_labels_cover_exactly_fit_and_reject_heldout_injection(self):
        for bad in ({**self.labels, 'x': 5}, {**self.labels, 'y': 5}):
            with self.subTest(bad=sorted(set(bad) - set(self.labels))):
                with self.assertRaises(ValueError):
                    self.index.make_fold(42, self.fit, ['x'], ['y'], bad)
        missing = {pid: value for pid, value in self.labels.items() if pid != 'd'}
        with self.assertRaises(ValueError):
            self.index.make_fold(42, self.fit, ['x'], ['y'], missing)
        with self.assertRaises(ValueError):
            self.index.make_fold(42, self.fit, ['x'], ['y'],
                                 {**self.labels, 'not-an-id': 3})
        with self.assertRaises(ValueError):
            self.index.make_fold(42, ['a', 'b'], ['x'], ['y'],
                                 {'a': 3, 'b': 2, 'e': 5})
        for value in (0, 6, 3.0, True):
            with self.subTest(value=value):
                bad = dict(self.labels)
                bad['d'] = value
                with self.assertRaises(ValueError):
                    self.index.make_fold(42, self.fit, ['x'], ['y'], bad)
        fold = self.index.make_fold(42, self.fit, ['x'], ['y'], self.labels)
        self.assertEqual(set(fold['labels']), set(self.fit))
        self.assertNotIn('x', fold['labels'])
        self.assertNotIn('y', fold['labels'])

    def test_pool_overlap_and_duplicate_rejection(self):
        with self.assertRaises(ValueError):
            self.index.make_fold(42, ['a', 'b'], [], ['a'], {'a': 3, 'b': 2})
        with self.assertRaises(ValueError):
            self.index.make_fold(42, ['a', 'b'], ['a'], [], {'a': 3, 'b': 2})
        with self.assertRaises(ValueError):
            self.index.make_fold(42, ['a', 'b'], ['c'], ['c'], {'a': 3, 'b': 2})
        with self.assertRaises(ValueError):
            self.index.make_fold(42, ['a', 'a'], [], [], {'a': 3})
        with self.assertRaises(ValueError):
            self.index.make_fold(42, self.fit, ['missing'], [], self.labels)

    def test_digest_is_deterministic_and_binds_fit_labels_and_config(self):
        first = self.index.make_fold(42, self.fit, ['x'], ['y'], self.labels)
        second = self.index.make_fold(42, self.fit, ['x'], ['y'], self.labels)
        self.assertEqual(first, second)

        changed_labels = dict(self.labels)
        changed_labels['d'] = 4
        relabelled = self.index.make_fold(42, self.fit, ['x'], ['y'], changed_labels)
        self.assertEqual(relabelled['neighbors'], first['neighbors'])
        self.assertNotEqual(relabelled['digest'], first['digest'])

        fewer = self.index.make_fold(42, self.fit, ['x'], ['y'], self.labels,
                                     candidate_count=3)
        self.assertNotEqual(fewer['digest'], first['digest'])
        self.assertTrue(all(len(refs) <= 3 for refs in fewer['neighbors'].values()))

        other_seed = self.index.make_fold(43, self.fit, ['x'], ['y'], self.labels)
        self.assertNotEqual(other_seed['digest'], first['digest'])

    def test_fingerprint_binds_ids_titles_and_vectors(self):
        self.assertEqual(self.index.fingerprint, build_index().fingerprint)
        self.assertNotEqual(self.index.fingerprint,
                            build_index(titles=('Alpha', ' ALPHA ', 'Beta Two', 'Gamma',
                                                'Delta', 'Epsilon', 'Zeta', 'Eta',
                                                'Alpha!', 'Theta')).fingerprint)
        # A raw-title spelling change that keeps the normalized group still
        # changes the text fingerprint.
        self.assertNotEqual(self.index.fingerprint,
                            build_index(titles=('ALPHA', ' ALPHA ', 'Beta', 'Gamma',
                                                'Delta', 'Epsilon', 'Zeta', 'Eta',
                                                'Alpha!', 'Theta')).fingerprint)
        changed = np.asarray(self.index.vectors).copy()
        changed[3, 0] = 0.25
        self.assertNotEqual(self.index.fingerprint,
                            build_index(vectors=changed).fingerprint)
        changed_ids = list(self.index.ids)
        changed_ids[0] = 'A'
        self.assertNotEqual(self.index.fingerprint,
                            build_index(ids=changed_ids).fingerprint)

    def test_candidate_count_truncates_after_group_deduplication(self):
        fit = ['a', 'b', 'h', 'c']
        labels = {'a': 3, 'b': 4, 'h': 2, 'c': 5}
        fold = self.index.make_fold(7, fit, ['d'], [], labels, candidate_count=10)
        # c (.1104), then the alpha group once (a), then the eta group (h):
        # only three unique groups exist in this fit pool.
        self.assertEqual(fold['neighbors']['d'], ['c', 'a', 'h'])
        only = self.index.make_fold(7, fit, ['d'], [], labels, candidate_count=1)
        self.assertEqual(only['neighbors']['d'], ['c'])

    def test_index_rejects_mapping_titles_that_would_defeat_grouping(self):
        # A {id: title} mapping has the same length as the ID sequence, so a
        # length check alone would silently accept tuple(mapping) == IDs as
        # titles; real duplicate-title papers would then fall into different
        # groups, enabling the own-paper duplicate-label shortcut this API
        # must prevent.
        titles_by_id = {pid: title for pid, title in zip(self.index.ids,
                                                         self.index.titles)}
        with self.assertRaises(ValueError):
            RetrievalIndex(self.index.ids, self.index.vectors, titles_by_id)
        with self.assertRaises(ValueError):
            RetrievalIndex(titles_by_id, self.index.vectors, self.index.titles)
        ordered = [titles_by_id[pid] for pid in self.index.ids]
        rebuilt = RetrievalIndex(self.index.ids, self.index.vectors, ordered)
        fold = rebuilt.make_fold(42, self.fit, ['x'], ['y'], self.labels)
        self.assertNotIn('a', fold['neighbors']['x'])
        self.assertNotIn('b', fold['neighbors']['x'])

    def test_index_rejects_invalid_matrix_and_identity(self):
        ids, titles, vectors = build_index().ids, build_index().titles, build_index().vectors
        with self.assertRaises(ValueError):
            RetrievalIndex(('a', 'a'), vectors[:2], ('One', 'Two'))
        bad = np.asarray(vectors).copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            RetrievalIndex(ids, bad, titles)
        zero = np.asarray(vectors).copy()
        zero[0] = 0.0
        with self.assertRaises(ValueError):
            RetrievalIndex(ids, zero, titles)
        with self.assertRaises(ValueError):
            RetrievalIndex(ids, np.asarray(vectors)[:-1], titles)
        with self.assertRaises(ValueError):
            RetrievalIndex(ids, vectors, list(titles[:-1]) + ['   '])


if __name__ == '__main__':
    unittest.main()
