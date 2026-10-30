"""Focused consumer-boundary tests for the pair cross-encoder dispatcher.

These exercise the data/leakage decisions the GPU slice depends on: only
fitting labels may reach a request, stale corpus or fold caches must be
rejected, and epoch selection may read inner rows only.  They never train,
import torch or touch the network.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import goal_pair_crossencoder as pair  # noqa: E402
from reading_priority.goal import policy, protocol  # noqa: E402
from reading_priority.goal.retrieval_data import RetrievalIndex  # noqa: E402


IDS = ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'o', 'x')
TITLES = ('Alpha paper', ' ALPHA  paper', 'Beta paper', 'Gamma paper',
          'Delta paper', 'Epsilon paper', 'Zeta paper', 'Eta paper',
          'Theta paper', 'Iota paper', 'Alpha paper')
VECTORS = np.asarray([
    [1.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.9, 0.1, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.9, 0.1, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.9, 0.1],
    [0.0, 0.0, 0.0, 1.0],
    [0.8, 0.2, 0.0, 0.0],
    [0.1, 0.1, 0.1, 0.7],
    [1.0, 0.0, 0.0, 0.0],
], dtype=np.float32)

FIT = ('a', 'b', 'c', 'd', 'e', 'f')
INNER = ('g', 'h')
OUTER = ('i', 'o')
LABELS = {'a': 5, 'b': 4, 'c': 3, 'd': 2, 'e': 5, 'f': 1,
          'g': 1, 'h': 5, 'i': 4, 'o': 2, 'x': 5}

METADATA = [
    {'id': paper_id, 'title': title, 'venue': 'cav' if position % 2 else 'kr',
     'year': 2020 + position, 'authors': f'Author {position}', 'doi': f'd-{paper_id}',
     'dataset': 'train' if position < 8 else 'test'}
    for position, (paper_id, title) in enumerate(zip(IDS, TITLES))
]


def build_index():
    return RetrievalIndex(IDS, VECTORS, TITLES)


def metadata_copy():
    return [dict(row) for row in METADATA]


def fold_for(index, *, epochs=None):
    return pair.build_fold(index, 42, FIT, INNER, OUTER, LABELS, epochs=epochs,
                           candidate_count=pair.TRAINING_CANDIDATES)


def request_kwargs(index, fold, metadata=None):
    return {'seed': 20261030, 'source_sha256': 'synthetic-source',
            'memory_fraction': .6, 'corpus_path': '/tmp/pair-corpus.json',
            'corpus_sha256': 'a' * 64,
            'metadata': metadata_copy() if metadata is None else metadata,
            'text_mode': 'title', 'groups': index.groups_by_id,
            'hyper': dict(pair.DEFAULT_HYPER), 'folds': [fold]}


def corpus_document(rows):
    papers = []
    for row in rows:
        papers.append({**row, 'abstract': None, 'abstract_sha256': None,
                       'abstract_provenance': None})
    return {'schema_version': 1, 'kind': 'reading-priority-metadata-corpus',
            'provenance': {'tool': 'dispatcher-test'}, 'coverage': {'papers': len(rows)},
            'papers': papers}


class FoldBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index()

    def test_held_out_labels_never_enter_a_fold(self):
        fold = fold_for(self.index)
        self.assertEqual(set(fold['labels']), set(FIT))
        for held_out in INNER + OUTER:
            self.assertNotIn(held_out, fold['labels'])
        self.assertEqual(set(fold['neighbors']), set(FIT + INNER + OUTER))
        for references in fold['neighbors'].values():
            self.assertTrue(set(references) <= set(FIT))

    def test_missing_fitting_label_is_rejected(self):
        labels = dict(LABELS)
        labels.pop('c')
        with self.assertRaises(ValueError):
            pair.build_fold(self.index, 42, FIT, INNER, OUTER, labels)

    def test_pools_may_not_share_a_normalized_title_group(self):
        index = RetrievalIndex(IDS, VECTORS, TITLES)
        with self.assertRaises(ValueError):
            pair.build_fold(index, 42, FIT, INNER, ('x',), LABELS)

    def test_empty_inner_pool_and_epoch_override_binding(self):
        one = pair.build_fold(self.index, 42, FIT, (), OUTER, LABELS, epochs=1)
        two = pair.build_fold(self.index, 42, FIT, (), OUTER, LABELS, epochs=2)
        self.assertEqual(one['inner_evaluate'], [])
        self.assertEqual(set(one['labels']), set(FIT))
        self.assertEqual(two['epochs'], 2)
        # The epoch override must bind the fold digest so a stale one-epoch
        # fold can never satisfy a two-epoch request.
        self.assertNotEqual(one['digest'], two['digest'])
        self.assertEqual(two['digest'],
                         pair.build_fold(self.index, 42, FIT, (), OUTER, LABELS,
                                         epochs=2)['digest'])


class RequestBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index()
        cls.fold = fold_for(cls.index)


    def test_tampered_held_out_label_is_rejected(self):
        fold = copy.deepcopy(self.fold)
        fold['labels']['i'] = 5
        with self.assertRaises(ValueError):
            pair.build_request(**request_kwargs(self.index, fold))

    def test_non_fit_neighbor_is_rejected(self):
        fold = copy.deepcopy(self.fold)
        fold['neighbors']['a'] = ['g']
        with self.assertRaises(ValueError):
            pair.build_request(**request_kwargs(self.index, fold))

    def test_metadata_target_column_is_rejected(self):
        metadata = metadata_copy()
        metadata[0]['Label'] = 3
        with self.assertRaises(ValueError):
            pair.build_request(**request_kwargs(self.index, self.fold, metadata))

    def test_epoch_override_must_not_exceed_the_pilot_budget(self):
        fold = copy.deepcopy(self.fold)
        fold['epochs'] = pair.DEFAULT_HYPER['epochs'] + 1
        with self.assertRaises(ValueError):
            pair.build_request(**request_kwargs(self.index, fold))

    def test_relative_corpus_path_is_rejected(self):
        kwargs = request_kwargs(self.index, self.fold)
        kwargs['corpus_path'] = 'artifacts/goal3/metadata-corpus-v2.json'
        with self.assertRaises(ValueError):
            pair.build_request(**kwargs)


    def test_metadata_projection_drops_unrelated_paper_attributes(self):
        train = [types.SimpleNamespace(
            id='p1', title='First paper', venue='cav', year=2020,
            authors='A', doi='d1', label=5, rating=2)]
        test = [types.SimpleNamespace(
            id='p2', title='Second paper', venue='kr', year=2021,
            authors='B', doi='d2', label=4, rating=3)]
        rows = pair.request_metadata(train, test)
        self.assertEqual([row['id'] for row in rows], ['p1', 'p2'])
        self.assertEqual([row['dataset'] for row in rows], ['train', 'test'])
        for row in rows:
            self.assertEqual(set(row), set(pair.METADATA_KEYS))


class CorpusBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'corpus.json'
        self.rows = metadata_copy()[:3]

    def write(self, document):
        self.path.write_text(json.dumps(document), encoding='utf-8')

    def test_stale_metadata_is_rejected(self):
        self.write(corpus_document(self.rows))
        self.assertEqual(len(pair.load_validated_corpus(self.path, self.rows)['texts']), 3)
        stale = metadata_copy()[:3]
        stale[0]['title'] = 'A different current title'
        with self.assertRaises(ValueError):
            pair.load_validated_corpus(self.path, stale)

    def test_label_bearing_corpus_is_rejected(self):
        document = corpus_document(self.rows)
        document['papers'][0]['Label'] = 5
        self.write(document)
        with self.assertRaises(ValueError):
            pair.load_validated_corpus(self.path, self.rows)

    def test_abstract_texts_follow_the_pair_contract(self):
        document = corpus_document(self.rows)
        abstract = 'An exact original abstract.'
        document['papers'][0]['abstract'] = abstract
        document['papers'][0]['abstract_sha256'] = hashlib.sha256(
            abstract.encode('utf-8')).hexdigest()
        document['papers'][0]['abstract_provenance'] = {'source': 'fixture'}
        self.write(document)
        corpus = pair.load_validated_corpus(self.path, self.rows)
        self.assertEqual(corpus['texts'][0], self.rows[0]['title'] + '\n\n' + abstract)
        self.assertEqual(corpus['texts'][1], self.rows[1]['title'])


class EpochChoiceTests(unittest.TestCase):
    def setUp(self):
        self.chosen = policy.Policy(blend=.75, fraction=.66)
        self.labels = {'g': 5, 'h': 1, 'i': 5, 'o': 5}

    @staticmethod
    def block(ids, gain, prob):
        return {'ids': list(ids), 'gain': list(gain), 'prob': list(prob)}

    def rows(self):
        return [
            {'epoch': 1,
             'inner': self.block(INNER, [0.0, 0.0], [0.0, 1.0]),
             'outer': self.block(OUTER, [0.0, 1.0], [0.0, 1.0])},
            {'epoch': 2,
             'inner': self.block(INNER, [1.0, 0.0], [1.0, 0.0]),
             'outer': self.block(OUTER, [0.0, 0.0], [0.0, 0.0])},
        ]

    def test_choice_reads_inner_rows_only(self):
        picks, inner = pair.choose_inner_epochs({42: self.rows()}, self.labels,
                                                self.chosen)
        self.assertEqual(picks[42]['epoch'], 2)
        self.assertEqual(picks[42]['inner_score'], 1.0)
        self.assertEqual(set(inner['42']), {'1', '2'})

    def test_earliest_epoch_wins_an_inner_tie(self):
        rows = self.rows()
        rows[1]['inner'] = copy.deepcopy(rows[0]['inner'])
        picks, _ = pair.choose_inner_epochs({42: rows}, self.labels, self.chosen)
        self.assertEqual(picks[42]['epoch'], 1)


class CacheProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        index = build_index()
        self.fold = fold_for(index, epochs=2)

    def value(self):
        epochs = []
        for epoch in (1, 2):
            row = {'epoch': epoch}
            for key, ids in (('inner', self.fold['inner_evaluate']),
                             ('outer', self.fold['evaluate'])):
                row[key] = {'ids': list(ids), 'gain': [.5] * len(ids),
                            'prob': [.5] * len(ids)}
            epochs.append(row)
        return {'seed': self.fold['seed'], 'digest': self.fold['digest'],
                'source': 'source-a', 'epochs': epochs}

    def test_stale_source_digest_or_epoch_count_invalidates_the_cache(self):
        path = Path(self.directory.name) / f"fold-{self.fold['seed']}.json"
        path.write_text(json.dumps(self.value()), encoding='utf-8')
        self.assertIsNotNone(pair.cached_fold(
            Path(self.directory.name), self.fold, 'source-a', 2))
        self.assertIsNone(pair.cached_fold(
            Path(self.directory.name), self.fold, 'source-b', 2))
        stale = dict(self.fold)
        stale['digest'] = 'different-digest'
        self.assertIsNone(pair.cached_fold(
            Path(self.directory.name), stale, 'source-a', 2))
        self.assertIsNone(pair.cached_fold(
            Path(self.directory.name), self.fold, 'source-a', 3))

    def test_out_of_range_cached_probability_is_rejected(self):
        value = self.value()
        value['epochs'][1]['outer']['prob'][0] = 1.5
        path = Path(self.directory.name) / f"fold-{self.fold['seed']}.json"
        path.write_text(json.dumps(value), encoding='utf-8')
        self.assertIsNone(pair.cached_fold(
            Path(self.directory.name), self.fold, 'source-a', 2))


class VectorCacheTests(unittest.TestCase):
    def test_stale_id_order_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vectors.npz'
            np.savez(path, ids=np.asarray(['b', 'a']),
                     vectors=np.eye(2, dtype=np.float32))
            with self.assertRaises(ValueError):
                pair.load_title_vectors(path, ['a', 'b'])
            vectors = pair.load_title_vectors(path, ['b', 'a'])
            self.assertEqual(vectors.shape, (2, 2))

    def test_missing_vectors_never_fall_back_to_a_download(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                pair.load_title_vectors(Path(directory) / 'missing.npz', ['a'])


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.corpus = {key: f'value-{key}' for key in pair.CORPUS_IDENTITY_KEYS}
        self.corpus.update({'schema_version': 1, 'kind': 'corpus', 'paper_count': 3})
        self.vectors = {'path': 'vectors.npz', 'sha256': 'v' * 64, 'rows': 3,
                        'dimension': 4, 'dtype': 'float32'}
        self.index = types.SimpleNamespace(
            fingerprint='index-fingerprint',
            fingerprints={'ids': 'ids-fingerprint', 'titles': 'titles-fingerprint'})
        self.hyper = dict(pair.DEFAULT_HYPER)
        self.chosen = policy.Policy(blend=.75, fraction=.66)

    def identity(self, **overrides):
        values = {'corpus': self.corpus, 'text_mode': 'title',
                  'vectors': self.vectors, 'index': self.index,
                  'hyper': self.hyper, 'mode': 'rated', 'chosen': self.chosen,
                  'manifest': 'manifest-digest', 'training_seed': 20261030,
                  'source': 'source-digest', 'seeds': (42,),
                  'candidate_count': 32}
        values.update(overrides)
        return pair.cache_identity(**values)

    def test_seed_set_does_not_fragment_the_cache(self):
        first = self.identity(seeds=(42,))
        second = self.identity(seeds=(42, 43))
        self.assertEqual(first, second)
        self.assertNotIn('seeds', first)
        self.assertNotIn('selection', first)

    def test_content_or_source_change_changes_the_identity(self):
        base = self.identity()
        corpus = dict(self.corpus)
        corpus['file_sha256'] = 'different'
        vectors = dict(self.vectors)
        vectors['sha256'] = 'different'
        index = types.SimpleNamespace(
            fingerprint='different',
            fingerprints=self.index.fingerprints)
        hyper = dict(self.hyper)
        hyper['epochs'] += 1
        for changed in (self.identity(corpus=corpus),
                        self.identity(text_mode='title-abstract'),
                        self.identity(mode='fixed-origin'),
                        self.identity(vectors=vectors),
                        self.identity(index=index),
                        self.identity(hyper=hyper),
                        self.identity(training_seed=20261031),
                        self.identity(source='other-source'),
                        self.identity(manifest='other-manifest')):
            self.assertNotEqual(base, changed)


class SeedProtocolTests(unittest.TestCase):

    def test_non_selection_or_malformed_seeds_are_rejected(self):
        for value in ('62', '42,,43', '', '42,63', 'abc'):
            with self.assertRaises(ValueError):
                pair.parse_seeds(value)


if __name__ == '__main__':
    unittest.main()
