"""Focused contracts for the inductive typed paper graph data folds.

These tests exercise real leakage and isolation rules: held-out labels,
pool/group disjointness, fit-only transforms, fit-only supports, own-group
exclusion, group dedup, deterministic tie-breaking, zero-message relations and
stale published-source identities.  They do not call the cached-population
loader, do not need the network/GPU and do not run the worker.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from reading_priority.goal.graph_data import (
    DENSE_BLOCKS,
    RELATIONS,
    GraphIndex,
    _validate_sources,
)

IDS = ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l')
TITLES = ('Alpha', ' ALPHA ', 'Beta', 'Gamma', 'Delta', 'Epsilon',
          'Zeta', 'Eta', 'Theta', 'Iota', 'Kappa', 'Lambda')
BGE = np.asarray([
    [1.0, 0.0],   # a  alpha, exact tie with b and h
    [1.0, 0.0],   # b  same normalized title as a
    [0.9, 0.1],   # c
    [0.0, 1.0],   # d
    [0.8, 0.2],   # e
    [0.7, 0.3],   # f
    [0.6, 0.4],   # g
    [1.0, 0.0],   # h  eta: same vector, different title
    [0.5, 0.5],   # i
    [0.4, 0.6],   # j
    [0.3, 0.7],   # k
    [0.2, 0.8],   # l
], dtype=np.float32)
QWEN = np.asarray([[1.0, 0.5 + 0.1 * row] for row in range(len(IDS))],
                  dtype=np.float32)
SPECTER = np.asarray([[0.5 + 0.1 * row, 1.0] for row in range(len(IDS))],
                     dtype=np.float32)
VENUE = {'a': 'cav', 'b': 'cav', 'c': 'lics', 'd': 'kr', 'e': 'lpnmr',
         'f': 'cav', 'g': 'lics', 'h': 'kr', 'i': 'iclp', 'j': 'other',
         'k': 'cav', 'l': 'lics'}
YEAR = {'a': 2018, 'b': 2018, 'c': 2019, 'd': 2020, 'e': 2021, 'f': 2022,
        'g': 2023, 'h': 2024, 'i': 2025, 'j': 1999, 'k': 2017, 'l': 2016}
AUTHORS = {
    'a': 'Alice Smith and Bob Jones',
    'b': 'Alice Smith',
    'c': 'Carol Lee; Dan Brown',
    'd': 'Eve Adams',
    'e': 'Frank Castle & Grace Hopper',
    'f': 'Alice Smith',
    'g': 'Carol Lee',
    'h': 'Henry Ford',
    'i': 'Ivy Lane',
    'j': 'Jack Ma',
    'k': 'Kim Ng',
    'l': 'Luis Ortiz',
}
ABOUTNESS = {
    'a': {'keyword:ml': 0.9, 'keyword:graphs': 0.4},
    'b': {'keyword:ml': 0.8},
    'c': {'keyword:nlp': 0.7},
    'd': {'keyword:vision': 0.6},
    'e': {},
    'f': {'keyword:ml': 0.5},
    'g': {'keyword:nlp': 0.4},
    'h': {},
    'i': {'keyword:ml': 0.9},
    'j': {'keyword:vision': 0.9},
    'k': {'keyword:systems': 0.3},
    'l': {},
}
REFERENCES = {
    'a': ['W1', 'W2'],
    'b': ['W1'],
    'c': ['W2', 'W3'],
    'd': ['W4'],
    'e': ['W5'],
    'f': ['W1', 'W6'],
    'g': ['W2'],
    'h': ['W7'],
    'i': ['W1'],
    'j': ['W4'],
    'k': ['W8'],
    'l': [],
}
FIT = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
LABELS = {'a': 5, 'b': 4, 'c': 3, 'd': 2, 'e': 3, 'f': 4, 'g': 5, 'h': 2}


def kwargs():
    return {
        'ids': IDS,
        'dense': {'bge': BGE.copy(), 'qwen': QWEN.copy(), 'specter': SPECTER.copy()},
        'titles': TITLES,
        'venue': dict(VENUE),
        'year': dict(YEAR),
        'authors': dict(AUTHORS),
        'aboutness': {pid: dict(row) for pid, row in ABOUTNESS.items()},
        'references': {pid: list(row) for pid, row in REFERENCES.items()},
        'provenance': {'fixture': 'goal-graph-data'},
    }


def build_index(**overrides):
    values = kwargs()
    values.update(overrides)
    return GraphIndex(**values)


def read_fold(fold):
    with np.load(fold['arrays'], allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    raw = arrays['metadata'].reshape(-1)[0]
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8')
    arrays['metadata'] = json.loads(str(raw))
    return arrays


def pool_rows(fold):
    """Yield (prefix, row, id) in NPZ row order."""
    for prefix, key in (('fit', 'fit'), ('inner', 'inner_evaluate'),
                        ('outer', 'evaluate')):
        for row, pid in enumerate(fold[key]):
            yield prefix, row, pid


class GraphFoldContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index()
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / 'fold-42.npz'
        cls.fold = cls.index.make_fold(42, FIT, ['i'], ['j'], LABELS, cls.path,
                                      neighbors=4)
        cls.arrays = read_fold(cls.fold)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_fit_statistics_are_fit_only(self):
        metadata = self.arrays['metadata']['features']
        venues = metadata['venue_vocabulary']
        expected_venues = sorted({VENUE[pid] for pid in FIT})
        self.assertEqual(venues, expected_venues)
        years = np.asarray([YEAR[pid] for pid in FIT], dtype=np.float64)
        self.assertAlmostEqual(metadata['year_mean'], float(years.mean()))
        self.assertAlmostEqual(metadata['year_std'], float(years.std(ddof=0)))

        fit_x = self.arrays['fit_x']
        dense_dimension = sum(self.index.dense[name].shape[1] for name in DENSE_BLOCKS)
        base = metadata['dimension'] - (len(venues) + 1)
        self.assertEqual(base, dense_dimension)
        year_column = fit_x[:, -1]
        expected = 0.3 * (years - years.mean()) / years.std(ddof=0)
        np.testing.assert_allclose(year_column, expected.astype(np.float32),
                                   atol=1e-6)

    def test_edges_are_fit_only_unique_groups_and_normalized(self):
        fit_ids = self.fold['fit']
        groups = self.index.groups_by_id
        for prefix, row, pid in pool_rows(self.fold):
            neighbors = self.arrays[f'{prefix}_neighbors'][row]
            weights = self.arrays[f'{prefix}_weights'][row]
            for relation_index, relation in enumerate(RELATIONS):
                positive = weights[relation_index] > 0
                total = float(weights[relation_index].sum())
                if positive.any():
                    self.assertAlmostEqual(total, 1.0, places=5,
                                           msg=f'{pid}/{relation}')
                else:
                    self.assertEqual(total, 0.0, msg=f'{pid}/{relation}')
                chosen = neighbors[relation_index][positive]
                self.assertEqual(len(chosen), len(set(chosen.tolist())))
                self.assertTrue((chosen >= 0).all())
                self.assertTrue((chosen < len(fit_ids)).all())
                support_groups = [groups[fit_ids[column]] for column in chosen]
                self.assertEqual(len(support_groups), len(set(support_groups)))
                self.assertNotIn(groups[pid], support_groups,
                                 f'{pid}/{relation} references its own title group')
                # Padding is index 0 with weight 0; it may repeat.
                padding = ~positive
                self.assertTrue((neighbors[relation_index][padding] == 0).all())
                self.assertTrue((weights[relation_index][padding] == 0).all())

    def test_fit_node_excludes_its_own_duplicate_title_group(self):
        row = self.fold['fit'].index('a')
        fit_ids = self.fold['fit']
        for relation_index, relation in enumerate(RELATIONS):
            chosen = self.arrays['fit_neighbors'][row, relation_index]
            weights = self.arrays['fit_weights'][row, relation_index]
            chosen_ids = [fit_ids[int(column)] for column in chosen[weights > 0]]
            self.assertNotIn('a', chosen_ids)
            self.assertNotIn('b', chosen_ids,
                             f'alpha duplicate leaked into {relation}')

    def test_exact_score_ties_break_on_ascending_string_id(self):
        # Query c: a, b and h all share vector [1, 0] and score exactly the
        # same.  a and b are the same title group, so a is kept, b dropped and
        # h follows on the ID tie-break; e/f/g follow on lower scores.
        fit_ids = self.fold['fit']
        row = fit_ids.index('c')
        semantic = self.arrays['fit_neighbors'][row, 0]
        weights = self.arrays['fit_weights'][row, 0]
        retained = [fit_ids[int(column)] for column in semantic[weights > 0]]
        self.assertEqual(retained, ['a', 'h', 'e', 'f'])

    def test_repeated_fold_is_byte_deterministic(self):
        directory = tempfile.TemporaryDirectory()
        try:
            other = Path(directory.name) / 'repeat.npz'
            again = self.index.make_fold(42, FIT, ['i'], ['j'], LABELS, other,
                                         neighbors=4)
            self.assertEqual(again['digest'], self.fold['digest'])
            self.assertEqual(again['array_sha256'], self.fold['array_sha256'])
            self.assertEqual(sorted(path.name for path in Path(directory.name).iterdir()),
                             ['repeat.npz'])
            np.testing.assert_array_equal(read_fold(again)['fit_x'],
                                          self.arrays['fit_x'])
        finally:
            directory.cleanup()

    def test_empty_inner_pool_keeps_contract_shapes(self):
        directory = tempfile.TemporaryDirectory()
        try:
            path = Path(directory.name) / 'full.npz'
            fold = self.index.make_fold(43, FIT, [], ['j'], LABELS, path,
                                        neighbors=3)
            self.assertEqual(fold['inner_evaluate'], [])
            arrays = read_fold(fold)
            self.assertEqual(arrays['inner_x'].shape[0], 0)
            self.assertEqual(arrays['inner_neighbors'].shape,
                             (0, len(RELATIONS), 3))
            self.assertEqual(arrays['inner_weights'].shape,
                             (0, len(RELATIONS), 3))
            self.assertEqual(arrays['metadata']['inner_evaluate'], [])
        finally:
            directory.cleanup()


class GraphLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index()

    def test_heldout_labels_and_invalid_ratings_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fold.npz'
            for bad in ({**LABELS, 'i': 5}, {**LABELS, 'j': 5}):
                with self.subTest(held=set(bad) - set(LABELS)):
                    with self.assertRaises(ValueError):
                        self.index.make_fold(42, FIT, ['i'], ['j'], bad,
                                             Path(directory) / 'bad.npz')
            missing = {pid: value for pid, value in LABELS.items() if pid != 'd'}
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT, ['i'], ['j'], missing, path)
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT, ['i'], ['j'],
                                     {**LABELS, 'not-an-id': 3}, path)
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT, ['i'], ['j'],
                                     {pid: LABELS[pid] for pid in FIT[:3]}, path)
            for value in (0, 6, 3.0, True):
                with self.subTest(value=value):
                    bad = dict(LABELS)
                    bad['d'] = value
                    with self.assertRaises(ValueError):
                        self.index.make_fold(42, FIT, ['i'], ['j'], bad, path)

    def test_neighbor_bounds_match_the_worker_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            for value in (0, 33, True):
                with self.subTest(neighbors=value):
                    with self.assertRaises(ValueError):
                        self.index.make_fold(42, FIT, ['i'], ['j'], LABELS,
                                             Path(directory) / 'bad.npz',
                                             neighbors=value)

    def test_pool_overlap_group_overlap_and_duplicates_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fold.npz'
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT, ['a'], ['j'], LABELS, path)
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT, [], ['b'], LABELS, path)
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT, ['i'], ['i'], LABELS, path)
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT + ['a'], ['i'], ['j'], LABELS, path)
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT, ['missing'], ['j'], LABELS, path)
            with self.assertRaises(ValueError):
                self.index.make_fold(42, FIT, ['i'], [], LABELS, path)

            # 'x' shares the alpha title group with fit IDs a/b but is not an
            # ID overlap: still forbidden because held-out titles must stay out
            # of the fitting graph.
            ids = IDS + ('x',)
            titles = TITLES + ('Alpha!',)
            dense = {name: np.vstack([block, block[:1]]) for name, block in
                     kwargs()['dense'].items()}
            values = kwargs()
            values.update({
                'ids': ids,
                'titles': titles,
                'dense': dense,
                'venue': {**VENUE, 'x': 'cav'},
                'year': {**YEAR, 'x': 2025},
                'authors': {**AUTHORS, 'x': 'Xavier Young'},
                'aboutness': {**ABOUTNESS, 'x': {}},
                'references': {**REFERENCES, 'x': []},
            })
            index = GraphIndex(**values)
            with self.assertRaises(ValueError):
                index.make_fold(42, FIT, ['x'], ['j'], LABELS, path)
            with self.assertRaises(ValueError):
                index.make_fold(42, FIT, [], ['x'], LABELS, path)

    def test_changing_query_metadata_cannot_alter_fit_transforms_or_graph(self):
        values = kwargs()
        venue = dict(values['venue'])
        year = dict(values['year'])
        authors = dict(values['authors'])
        aboutness = {pid: dict(row) for pid, row in values['aboutness'].items()}
        references = {pid: list(row) for pid, row in values['references'].items()}
        dense = {name: block.copy() for name, block in values['dense'].items()}
        venue['i'] = 'unseen-venue'
        venue['j'] = 'another-unseen-venue'
        year['i'] = 1900
        year['j'] = 2100
        authors['i'] = 'Zed Zulu'
        authors['j'] = 'Yan Xu'
        aboutness['i'] = {'keyword:new': 0.99}
        aboutness['j'] = {}
        references['i'] = ['W9']
        references['j'] = ['W9', 'W10']
        dense['bge'][8:] = dense['bge'][8:][::-1]
        dense['qwen'][8:] = dense['qwen'][8:][::-1]
        dense['specter'][8:] = dense['specter'][8:][::-1]
        changed = GraphIndex(values['ids'], dense, values['titles'], venue, year,
                             authors, aboutness, references)

        with tempfile.TemporaryDirectory() as directory:
            first = self.index.make_fold(44, FIT, ['i'], ['j'], LABELS,
                                         Path(directory) / 'first.npz',
                                         neighbors=4)
            second = changed.make_fold(44, FIT, ['i'], ['j'], LABELS,
                                       Path(directory) / 'second.npz',
                                       neighbors=4)
            left = read_fold(first)
            right = read_fold(second)
            for name in ('fit_x', 'fit_neighbors', 'fit_weights', 'fit_groups'):
                np.testing.assert_array_equal(left[name], right[name])
            self.assertEqual(left['metadata']['features'],
                             right['metadata']['features'])
            self.assertEqual(left['metadata']['features']['venue_vocabulary'],
                             sorted({VENUE[pid] for pid in FIT}))
            self.assertFalse(np.array_equal(left['outer_x'], right['outer_x']))

            features = left['metadata']['features']
            venues = features['venue_vocabulary']
            base = features['dimension'] - (len(venues) + 1)
            # Unknown query venues contribute an all-zero one-hot, and the
            # year uses the fitting mean/std, not query statistics.
            for matrix, pid in ((left['inner_x'], 'i'), (left['outer_x'], 'j')):
                self.assertTrue((matrix[0, base:base + len(venues)] == 0).all())
                expected = (0.3 * (YEAR[pid] - features['year_mean'])
                            / features['year_std'])
                self.assertAlmostEqual(float(matrix[0, -1]),
                                       float(np.float32(expected)), places=5)

    def test_empty_relations_are_zero_messages_not_fabricated_edges(self):
        values = kwargs()
        values['authors'] = {pid: '' for pid in IDS}
        values['aboutness'] = {pid: {} for pid in IDS}
        values['references'] = {pid: [] for pid in IDS}
        index = GraphIndex(**values)
        with tempfile.TemporaryDirectory() as directory:
            fold = index.make_fold(46, FIT, ['i'], ['j'], LABELS,
                                   Path(directory) / 'fold.npz', neighbors=3)
            arrays = read_fold(fold)
            for relation_index in (1, 2, 3):
                weights = np.concatenate([
                    arrays['fit_weights'][:, relation_index],
                    arrays['inner_weights'][:, relation_index],
                    arrays['outer_weights'][:, relation_index]])
                neighbors = np.concatenate([
                    arrays['fit_neighbors'][:, relation_index],
                    arrays['inner_neighbors'][:, relation_index],
                    arrays['outer_neighbors'][:, relation_index]])
                self.assertTrue((weights == 0).all())
                self.assertTrue((neighbors == 0).all())
            semantic = arrays['fit_weights'][:, 0]
            self.assertTrue((semantic.sum(axis=1) > 0).all())

    def test_no_positive_scores_is_padding_only(self):
        ids = ('a', 'b')
        values = kwargs()
        values.update({
            'ids': ids,
            'titles': ('Alpha', 'Beta'),
            'dense': {
                'bge': np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                'qwen': np.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
                'specter': np.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
            },
            'venue': {'a': 'cav', 'b': 'cav'},
            'year': {'a': 2020, 'b': 2020},
            'authors': {'a': '', 'b': ''},
            'aboutness': {'a': {}, 'b': {}},
            'references': {'a': [], 'b': []},
        })
        index = GraphIndex(**values)
        with tempfile.TemporaryDirectory() as directory:
            fold = index.make_fold(47, ['a'], [], ['b'], {'a': 3},
                                   Path(directory) / 'fold.npz', neighbors=4)
            arrays = read_fold(fold)
            self.assertTrue((arrays['outer_weights'] == 0).all())
            self.assertTrue((arrays['outer_neighbors'] == 0).all())


class GraphSourceAndValueTests(unittest.TestCase):
    def test_stale_or_incomplete_source_identity_is_rejected(self):
        ids = ['a', 'b']
        titles = ['Alpha', ' ALPHA ']
        aboutness = {
            'queries': [{'id': 'a', 'title': 'Alpha'},
                        {'id': 'b', 'title': ' ALPHA '}],
            'topics-keywords': {'a': {'keyword:ml': 0.5}, 'b': {}},
        }
        references = {
            'queries': [{'id': 'a', 'title': 'Alpha'},
                        {'id': 'b', 'title': ' ALPHA '}],
            'references': {'a': ['W1'], 'b': []},
        }
        aboutness_rows, reference_rows = _validate_sources(
            aboutness, references, ids, titles)
        self.assertEqual(aboutness_rows, {'a': {'keyword:ml': 0.5}, 'b': {}})
        self.assertEqual(reference_rows, {'a': ['W1'], 'b': []})

        stale_title = json.loads(json.dumps(aboutness))
        stale_title['queries'][1]['title'] = 'Alpha'
        with self.assertRaises(ValueError):
            _validate_sources(stale_title, references, ids, titles)

        missing_query = json.loads(json.dumps(references))
        missing_query['queries'] = missing_query['queries'][:1]
        with self.assertRaises(ValueError):
            _validate_sources(aboutness, missing_query, ids, titles)

        missing_value = json.loads(json.dumps(aboutness))
        del missing_value['topics-keywords']['b']
        with self.assertRaises(ValueError):
            _validate_sources(missing_value, references, ids, titles)

        missing_reference_value = json.loads(json.dumps(references))
        del missing_reference_value['references']['a']
        with self.assertRaises(ValueError):
            _validate_sources(aboutness, missing_reference_value, ids, titles)

        duplicate = json.loads(json.dumps(aboutness))
        duplicate['queries'].append({'id': 'a', 'title': 'Alpha'})
        with self.assertRaises(ValueError):
            _validate_sources(duplicate, references, ids, titles)

        non_object = {'queries': 'not-a-list', 'topics-keywords': {}}
        with self.assertRaises(ValueError):
            _validate_sources(non_object, references, ids, titles)

    def test_constructor_rejects_invalid_identity_values(self):
        with self.assertRaises(ValueError):
            GraphIndex(**{**kwargs(), 'titles': dict(zip(IDS, TITLES))})
        with self.assertRaises(ValueError):
            GraphIndex(**{**kwargs(), 'ids': ('a', 'a')})

        missing_block = kwargs()
        del missing_block['dense']['specter']
        with self.assertRaises(ValueError):
            GraphIndex(**missing_block)

        zero_row = kwargs()
        zero_row['dense']['bge'][0] = 0.0
        with self.assertRaises(ValueError):
            GraphIndex(**zero_row)

        not_finite = kwargs()
        not_finite['dense']['qwen'][3, 0] = np.nan
        with self.assertRaises(ValueError):
            GraphIndex(**not_finite)

        bad_venue = kwargs()
        bad_venue['venue']['a'] = 3
        with self.assertRaises(ValueError):
            GraphIndex(**bad_venue)

        bad_year = kwargs()
        bad_year['year']['a'] = 2020.0
        with self.assertRaises(ValueError):
            GraphIndex(**bad_year)
        bad_year['year']['a'] = True
        with self.assertRaises(ValueError):
            GraphIndex(**bad_year)

        bad_authors = kwargs()
        bad_authors['authors']['a'] = None
        with self.assertRaises(ValueError):
            GraphIndex(**bad_authors)

        for confidence in (1.5, -0.1, float('nan'), True, '0.5'):
            with self.subTest(confidence=confidence):
                bad = kwargs()
                bad['aboutness']['a'] = {'keyword:ml': confidence}
                with self.assertRaises(ValueError):
                    GraphIndex(**bad)

        for reference in ('X1', 'W', 'W1 W2', 4):
            with self.subTest(reference=reference):
                bad = kwargs()
                bad['references']['a'] = [reference]
                with self.assertRaises(ValueError):
                    GraphIndex(**bad)
        duplicate = kwargs()
        duplicate['references']['a'] = ['W1', 'W1']
        with self.assertRaises(ValueError):
            GraphIndex(**duplicate)

        for scale in (-0.1, float('nan'), True):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    GraphIndex(**{**kwargs(), 'metadata_scale': scale})

        with self.assertRaises(ValueError):
            GraphIndex(**{**kwargs(), 'provenance': {'bad': {1, 2}}})

    def test_fingerprint_binds_dense_metadata_references_and_groups(self):
        base = build_index()
        changed = kwargs()
        changed['dense']['bge'] = changed['dense']['bge'].copy()
        changed['dense']['bge'][0, 1] = 0.25
        self.assertNotEqual(base.fingerprint, GraphIndex(**changed).fingerprint)

        changed = kwargs()
        changed['aboutness']['a'] = {'keyword:ml': 0.1}
        self.assertNotEqual(base.fingerprint, GraphIndex(**changed).fingerprint)

        changed = kwargs()
        changed['references']['a'] = ['W2']
        self.assertNotEqual(base.fingerprint, GraphIndex(**changed).fingerprint)

        changed = kwargs()
        changed['titles'] = list(TITLES)
        changed['titles'][0] = 'ALPHA'
        self.assertNotEqual(base.fingerprint, GraphIndex(**changed).fingerprint)

        changed = kwargs()
        changed['year']['j'] = 1998
        self.assertNotEqual(base.fingerprint, GraphIndex(**changed).fingerprint)


if __name__ == '__main__':
    unittest.main()
