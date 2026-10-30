"""CPU contract regressions for the relative pair cross-encoder worker.

These tests exercise the pure validation, relative-grade translation, rating
anchor, probability averaging and empty-pool helpers.  They never import torch,
touch CUDA, load a model or read the original train CSV.
"""
import copy
import hashlib
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from reading_priority.data import ROOT
from reading_priority.splits import normalize_title

SPEC = importlib.util.spec_from_file_location(
    'pair_crossencoder_worker', ROOT / 'runtimes/gpu/pair_crossencoder_worker.py')
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)

ORDER = ('p0', 'p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7')
TITLES = {
    'p0': 'Paper Zero',
    'p1': 'Paper One',
    'p2': 'Paper Two',
    'p3': 'Paper Three',
    'p4': 'Paper Four',
    # Same normalized title group as p0: both are fitting rows, so this can
    # exercise own-group and duplicate-reference-group rejection.
    'p5': 'PAPER ZERO.',
    # Another unused row in the same normalized group as p0, for pool-level
    # title-group disjointness checks.
    'p6': 'paper zero',
    'p7': 'Paper Seven',
}
FIT = ('p0', 'p1', 'p2', 'p5')
INNER = ('p3',)
EVALUATE = ('p4',)
LABELS = {'p0': 1, 'p1': 3, 'p2': 5, 'p5': 4}
NEIGHBORS = {
    'p0': ['p1', 'p2'],
    'p1': ['p0', 'p2'],
    'p2': ['p0', 'p1'],
    'p5': ['p1', 'p2'],
    'p3': ['p0', 'p1'],
    'p4': ['p0', 'p2'],
}
HYPER = {
    'epochs': 2,
    'batch_size': 2,
    'encoder_lr': 2e-5,
    'head_lr': 1e-3,
    'weight_decay': .01,
    'hidden': 8,
    'rating_dim': 4,
    'trainable_layers': 1,
    'dropout': .2,
    'label_smoothing': .05,
    'max_length': 32,
    'train_references': 2,
    'eval_references': 2,
    'mode': 'rated',
}


def metadata_rows():
    return [
        {'id': pid, 'title': TITLES[pid], 'venue': 'venue', 'year': 2020,
         'authors': 'Author', 'doi': f'10.1000/{pid}', 'dataset': 'train'}
        for pid in ORDER
    ]


def corpus_document(rows, abstracts):
    papers = []
    covered = 0
    for row in rows:
        paper = dict(row)
        abstract = abstracts.get(row['id'])
        if abstract is None:
            paper['abstract'] = None
            paper['abstract_sha256'] = None
            paper['abstract_provenance'] = None
        else:
            paper['abstract'] = abstract
            paper['abstract_sha256'] = hashlib.sha256(
                abstract.encode('utf-8')).hexdigest()
            paper['abstract_provenance'] = {'source': 'synthetic-fixture'}
            covered += 1
        papers.append(paper)
    return {
        'schema_version': 1,
        'kind': 'reading-priority-metadata-corpus',
        'provenance': {'source': 'synthetic-test-fixture'},
        'coverage': {'covered': covered, 'missing': len(rows) - covered},
        'papers': papers,
    }


class RequestFixture:
    """A small, fully valid corpus/request pair in a temporary directory."""

    def __init__(self, directory, text_mode='title', abstracts=None, hyper=None):
        self.directory = Path(directory)
        self.metadata = metadata_rows()
        document = corpus_document(self.metadata, abstracts or {})
        payload = json.dumps(document).encode('utf-8')
        self.corpus_path = self.directory / 'corpus.json'
        self.corpus_path.write_bytes(payload)
        self.hyper = dict(HYPER)
        if hyper:
            self.hyper.update(hyper)
        self.request = {
            'seed': 20261030,
            'source_sha256': 'synthetic-source-digest',
            'memory_fraction': .6,
            'corpus': str(self.corpus_path.resolve()),
            'corpus_sha256': hashlib.sha256(payload).hexdigest(),
            'metadata': self.metadata,
            'text_mode': text_mode,
            'groups': {row['id']: normalize_title(row['title'])
                       for row in self.metadata},
            'hyper': self.hyper,
            'folds': [{
                'seed': 42,
                'fit': list(FIT),
                'inner_evaluate': list(INNER),
                'evaluate': list(EVALUATE),
                'labels': dict(LABELS),
                'neighbors': {key: list(value) for key, value in NEIGHBORS.items()},
                'digest': 'a' * 64,
            }],
        }

    def validated(self):
        return WORKER.validate_request(self.request)


class RelativeGradeTranslationTests(unittest.TestCase):
    def test_anchor_one_uses_exactly_the_valid_delta_columns(self):
        self.assertEqual(WORKER.absolute_column_indices(1), (4, 5, 6, 7, 8))
        logits = np.arange(9, dtype=np.float64)
        np.testing.assert_allclose(
            WORKER.gather_absolute_logits(logits, 1), logits[4:9])
        expected = np.exp(logits[4:9] - logits[4:9].max())
        expected = expected / expected.sum()
        np.testing.assert_allclose(
            WORKER.absolute_probabilities(logits, 1), expected)
        inflated = logits.copy()
        inflated[:4] = 1e9  # absolute grades <= 0: invalid for anchor 1
        np.testing.assert_allclose(
            WORKER.absolute_probabilities(inflated, 1), expected)
        peaked = np.full(9, -20.0)
        peaked[6] = 20.0  # delta +2 -> absolute grade 3 when anchor is 1
        self.assertEqual(
            int(np.argmax(WORKER.absolute_probabilities(peaked, 1))), 2)

    def test_anchor_five_uses_exactly_the_valid_delta_columns(self):
        self.assertEqual(WORKER.absolute_column_indices(5), (0, 1, 2, 3, 4))
        logits = np.arange(9, dtype=np.float64)
        np.testing.assert_allclose(
            WORKER.gather_absolute_logits(logits, 5), logits[0:5])
        expected = np.exp(logits[0:5] - logits[0:5].max())
        expected = expected / expected.sum()
        np.testing.assert_allclose(
            WORKER.absolute_probabilities(logits, 5), expected)
        inflated = logits.copy()
        inflated[5:] = 1e9  # absolute grades > 5: invalid for anchor 5
        np.testing.assert_allclose(
            WORKER.absolute_probabilities(inflated, 5), expected)
        peaked = np.full(9, -20.0)
        peaked[2] = 20.0  # delta -2 -> absolute grade 3 when anchor is 5
        self.assertEqual(
            int(np.argmax(WORKER.absolute_probabilities(peaked, 5))), 2)

    def test_batched_translation_matches_row_by_row(self):
        logits = np.arange(18, dtype=np.float64).reshape(2, 9)
        gathered = WORKER.gather_absolute_logits(logits, 1)
        np.testing.assert_allclose(gathered[0], logits[0, 4:9])
        np.testing.assert_allclose(gathered[1], logits[1, 4:9])
        probabilities = WORKER.absolute_probabilities(logits, 5)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_invalid_anchors_and_widths_are_rejected(self):
        for anchor in (0, 6, True, None):
            with self.subTest(anchor=anchor):
                with self.assertRaises(ValueError):
                    WORKER.absolute_column_indices(anchor)
        with self.assertRaises(ValueError):
            WORKER.gather_absolute_logits(np.zeros(8), 3)
        with self.assertRaises(ValueError):
            WORKER.gather_absolute_logits(np.zeros((2, 8)), 3)


class FixedOriginInvarianceTests(unittest.TestCase):
    def test_fixed_origin_anchor_and_embedding_ignore_support_ratings(self):
        contexts = {
            WORKER.rating_context('fixed-origin', value)
            for value in (None, 1, 2, 3, 4, 5)
        }
        self.assertEqual(contexts, {(0, 3)})

    def test_rated_context_uses_the_known_fitting_reference_rating(self):
        for rating in range(1, 6):
            self.assertEqual(
                WORKER.rating_context('rated', rating), (rating, rating))
        for rating in (0, 6, True):
            with self.subTest(rating=rating):
                with self.assertRaises(ValueError):
                    WORKER.rating_context('rated', rating)
        with self.assertRaises(ValueError):
            WORKER.rating_context('scored', 3)


class ProbabilityAggregationTests(unittest.TestCase):
    def setUp(self):
        self.first = np.array([.10, .20, .30, .25, .15], dtype=np.float64)
        self.second = np.array([0.0, .10, .20, .30, .40], dtype=np.float64)

    def test_equal_paper_average_is_order_and_replication_independent(self):
        expected = (self.first + self.second) / 2.0
        np.testing.assert_allclose(
            WORKER.aggregate_reference_probabilities([self.first, self.second]),
            expected)
        np.testing.assert_allclose(
            WORKER.aggregate_reference_probabilities([self.second, self.first]),
            expected)
        np.testing.assert_allclose(
            WORKER.aggregate_reference_probabilities(
                [self.first, self.second, self.first, self.second]),
            expected)

    def test_paper_predictions_average_references_and_preserve_order(self):
        predictions = WORKER.paper_predictions(
            ['query-b', 'query-a'], [[self.first, self.second], [self.second]])
        self.assertEqual(predictions['ids'], ['query-b', 'query-a'])
        mean = (self.first + self.second) / 2.0
        np.testing.assert_allclose(
            predictions['gain'][0], float(np.dot(mean, WORKER.GRADE_GAIN)))
        np.testing.assert_allclose(
            predictions['prob'][0], float(1.0 - mean[0]))
        np.testing.assert_allclose(
            predictions['gain'][1], float(np.dot(self.second, WORKER.GRADE_GAIN)))
        np.testing.assert_allclose(
            predictions['prob'][1], float(1.0 - self.second[0]))

    def test_empty_pool_yields_empty_arrays(self):
        self.assertEqual(
            WORKER.paper_predictions([], []),
            {'ids': [], 'gain': [], 'prob': []})
        self.assertEqual(
            WORKER.empty_prediction(),
            {'ids': [], 'gain': [], 'prob': []})

    def test_invalid_probability_blocks_are_rejected(self):
        for block in ([], [[.5, .5, .5, .5]], [[-.1, .3, .3, .3, .2]],
                      [[.1, .1, .1, .1, 1.2]]):
            with self.subTest(block=block):
                with self.assertRaises(ValueError):
                    WORKER.aggregate_reference_probabilities(block)
        with self.assertRaises(ValueError):
            WORKER.paper_predictions(['query'], [])


class RequestValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.fixture = RequestFixture(self.directory.name)

    def request(self):
        return copy.deepcopy(self.fixture.request)



    def test_held_out_labels_are_rejected(self):
        request = self.request()
        request['folds'][0]['labels']['p4'] = 2
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)
        request = self.request()
        request['labels'] = {'p0': 1}
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)
        request = self.request()
        request['folds'][0]['labels']['p0'] = 0
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)
        request = self.request()
        request['folds'][0]['inner_evaluate'] = []
        del request['folds'][0]['neighbors']['p3']
        WORKER.validate_request(request)
        request['folds'][0]['labels']['p3'] = 1
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

    def test_support_leakage_own_group_and_duplicate_groups_are_rejected(self):
        mutations = (
            ('held-out reference', 'p0', ['p4', 'p1']),
            ('own title group', 'p0', ['p5', 'p1']),
            ('duplicate reference group', 'p1', ['p0', 'p5']),
            ('self reference', 'p0', ['p0', 'p1']),
            ('duplicate reference ID', 'p0', ['p1', 'p1']),
            ('too few fitting references', 'p0', ['p1']),
        )
        for name, query, candidates in mutations:
            with self.subTest(name=name):
                request = self.request()
                request['folds'][0]['neighbors'][query] = candidates
                with self.assertRaises(ValueError):
                    WORKER.validate_request(request)

    def test_pool_id_and_title_group_disjointness_are_required(self):
        request = self.request()
        request['folds'][0]['inner_evaluate'] = ['p0']
        request['folds'][0]['neighbors']['p0'] = ['p1', 'p2']
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

        request = self.request()
        fold = request['folds'][0]
        fold['evaluate'] = ['p6']
        del fold['neighbors']['p4']
        fold['neighbors']['p6'] = ['p1', 'p2']
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

    def test_stale_corpus_and_group_bindings_are_rejected(self):
        request = self.request()
        request['corpus_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

        request = self.request()
        request['corpus_sha256'] = 'not-a-digest'
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

        request = self.request()
        request['metadata'][0]['title'] = 'Changed Title'
        request['groups']['p0'] = normalize_title('Changed Title')
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

        request = self.request()
        used = set(FIT) | set(INNER) | set(EVALUATE)
        request['groups'] = {
            pid: title for pid, title in request['groups'].items() if pid in used}
        WORKER.validate_request(request)
        request['groups']['p0'] = 'paper one'
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

        request = self.request()
        request['metadata'][0]['label'] = 1
        with self.assertRaises(ValueError):
            WORKER.validate_request(request)

    def test_invalid_values_are_rejected(self):
        def reject(mutator):
            request = self.request()
            mutator(request)
            with self.assertRaises(ValueError):
                WORKER.validate_request(request)

        reject(lambda request: request.__setitem__('memory_fraction', .61))
        reject(lambda request: request.__setitem__('memory_fraction', 0.0))
        reject(lambda request: request.__setitem__('text_mode', 'abstract'))
        reject(lambda request: request['hyper'].__setitem__('mode', 'blend'))
        reject(lambda request: request['hyper'].__setitem__('max_length', 513))
        reject(lambda request: request['hyper'].__setitem__('trainable_layers', 13))
        reject(lambda request: request['hyper'].__setitem__('train_references', 33))
        reject(lambda request: request['hyper'].__setitem__('eval_references', 0))
        reject(lambda request: request['hyper'].__setitem__('epochs', 0))
        reject(lambda request: request['hyper'].__setitem__('encoder_lr', 0.0))
        reject(lambda request: request['hyper'].__setitem__('dropout', 1.0))
        reject(lambda request: request['hyper'].__setitem__('extra', 1))
        reject(lambda request: request['folds'][0].__setitem__('epochs', 3))
        reject(lambda request: request['folds'][0].__setitem__('epochs', 0))
        reject(lambda request: request['folds'][0].__setitem__('version', 1))
        reject(lambda request: request['folds'][0].__setitem__('seed', True))



class TextModeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def test_title_mode_uses_exact_titles_even_when_abstracts_exist(self):
        fixture = RequestFixture(
            self.directory.name, text_mode='title',
            abstracts={'p0': 'Abstract zero.'})
        validated = fixture.validated()
        texts = WORKER.pair_texts(validated['corpus'], 'title')
        self.assertEqual(texts['p0'], 'Paper Zero')
        self.assertEqual(texts['p1'], 'Paper One')

    def test_title_abstract_mode_uses_validated_title_abstract_texts(self):
        fixture = RequestFixture(
            self.directory.name, text_mode='title-abstract',
            abstracts={'p0': 'Abstract zero.'})
        validated = fixture.validated()
        texts = WORKER.pair_texts(validated['corpus'], 'title-abstract')
        self.assertEqual(texts['p0'], 'Paper Zero\n\nAbstract zero.')
        self.assertEqual(texts['p1'], 'Paper One')


class SamplingTests(unittest.TestCase):
    def test_sampling_is_deterministic_without_replacement(self):
        candidates = [f'p{index}' for index in range(8)]
        first = WORKER.sample_training_references(
            candidates, 2, random.Random(7))
        second = WORKER.sample_training_references(
            candidates, 2, random.Random(7))
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), 2)
        for bad in (0, 9):
            with self.subTest(count=bad):
                with self.assertRaises(ValueError):
                    WORKER.sample_training_references(
                        candidates, bad, random.Random(7))
        with self.assertRaises(ValueError):
            WORKER.sample_training_references(
                ['p0', 'p0'], 1, random.Random(7))


if __name__ == '__main__':
    unittest.main()
