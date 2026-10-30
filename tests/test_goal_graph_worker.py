"""Array-binding, label-boundary and title-group masking regressions.

The inductive graph worker may only ever see fitting ratings, must mask every
member of a minibatch target's title group *before* any graph layer, and must
reject held-out labels, out-of-fit support indices and own-group support edges.
These regressions exercise the pure, torch-free validation and masking helpers
against a synthetic NPZ whose schema matches ``graph_data.make_fold``.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from reading_priority.data import ROOT

SPEC = importlib.util.spec_from_file_location(
    'inductive_graph_worker', ROOT / 'runtimes/gpu/graph_worker.py')
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)

RELATIONS = list(WORKER.RELATIONS)
HYPER = {'epochs': 2, 'batch_size': 4, 'lr': .001, 'weight_decay': .01,
         'hidden': 64, 'layers': 2, 'dropout': .2, 'label_smoothing': .05,
         'mode': 'rated-graph'}


def request(fold, groups, *, hyper=None, folds=None, **overrides):
    merged = dict(HYPER)
    if hyper:
        merged.update(hyper)
    payload = {'seed': 20261030,
               'source_sha256': 'synthetic-contract-fixture',
               'memory_fraction': .6,
               'groups': dict(groups),
               'hyper': merged,
               'folds': folds if folds is not None else [fold]}
    payload.update(overrides)
    return payload


class Fixture:
    """One synthetic, schema-valid fold NPZ plus its request fold dict."""

    def __init__(self, root, *, inner=None, duplicate=None, neighbors=3,
                 dimension=6):
        self.root = Path(root)
        self.neighbors = neighbors
        self.dimension = dimension
        self.fit = [f'fit-{index:02d}' for index in range(6)]
        self.inner = ['inner-0', 'inner-1'] if inner is None else list(inner)
        self.outer = ['outer-0']
        self.titles = {pid: f'Paper {index}.'
                       for index, pid in enumerate(self.fit)}
        self.titles.update({'inner-0': 'Inner zero paper',
                            'inner-1': 'Inner one paper',
                            'outer-0': 'Outer zero paper'})
        groups = list(range(len(self.fit)))
        if duplicate is not None:
            left, right = duplicate
            self.titles[self.fit[right]] = self.titles[self.fit[left]]
            groups[right] = groups[left]
        self.fit_groups = np.asarray(groups, dtype=np.int64)
        generator = np.random.default_rng(20261030)
        self.fit_x = generator.normal(
            size=(len(self.fit), dimension)).astype(np.float32)
        self.inner_x = generator.normal(
            size=(len(self.inner), dimension)).astype(np.float32)
        self.outer_x = generator.normal(
            size=(len(self.outer), dimension)).astype(np.float32)
        shape = (len(self.fit), len(RELATIONS), neighbors)
        self.fit_neighbors = np.zeros(shape, dtype=np.int64)
        self.fit_weights = np.zeros(shape, dtype=np.float32)
        for index in range(len(self.fit)):
            for relation in range(len(RELATIONS)):
                picks = self._supports(index)
                self.fit_neighbors[index, relation, :2] = picks
                self.fit_weights[index, relation, :2] = (0.75, 0.25)
        self.inner_neighbors, self.inner_weights = self._query_pool(
            len(self.inner))
        self.outer_neighbors, self.outer_weights = self._query_pool(
            len(self.outer))
        self.metadata = {'fit': list(self.fit),
                         'inner_evaluate': list(self.inner),
                         'evaluate': list(self.outer),
                         'relations': RELATIONS,
                         'version': 1,
                         'neighbors': neighbors}

    def _supports(self, index):
        chosen = []
        offset = 1
        while len(chosen) < 2:
            candidate = (index + offset) % len(self.fit)
            offset += 1
            if self.fit_groups[candidate] == self.fit_groups[index] or candidate in chosen:
                continue
            if any(self.fit_groups[chosen_one] == self.fit_groups[candidate]
                   for chosen_one in chosen):
                continue
            chosen.append(candidate)
        return chosen

    def _query_supports(self, position):
        chosen = []
        offset = 0
        while len(chosen) < 2:
            candidate = (position + offset) % len(self.fit)
            offset += 1
            if candidate in chosen:
                continue
            if any(self.fit_groups[chosen_one] == self.fit_groups[candidate]
                   for chosen_one in chosen):
                continue
            chosen.append(candidate)
        return chosen

    def _query_pool(self, count):
        shape = (count, len(RELATIONS), self.neighbors)
        neighbors = np.zeros(shape, dtype=np.int64)
        weights = np.zeros(shape, dtype=np.float32)
        for position in range(count):
            picks = self._query_supports(position)
            for relation in range(len(RELATIONS)):
                neighbors[position, relation, :2] = picks
                weights[position, relation, :2] = (0.5, 0.5)
        return neighbors, weights

    def arrays(self):
        return {'fit_x': self.fit_x, 'inner_x': self.inner_x,
                'outer_x': self.outer_x,
                'fit_neighbors': self.fit_neighbors,
                'inner_neighbors': self.inner_neighbors,
                'outer_neighbors': self.outer_neighbors,
                'fit_weights': self.fit_weights,
                'inner_weights': self.inner_weights,
                'outer_weights': self.outer_weights,
                'fit_groups': self.fit_groups}

    def store(self, fold, *, arrays=None, metadata=None, name='fold.npz'):
        path = self.root / name
        payload = dict(self.arrays() if arrays is None else arrays)
        payload['metadata'] = np.asarray(json.dumps(
            self.metadata if metadata is None else metadata))
        np.savez(path, **payload)
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        updated = dict(fold)
        updated['arrays'] = str(path.resolve())
        updated['array_sha256'] = digest
        return updated

    def make_fold(self):
        fold = {'seed': 42, 'digest': 'fixture-digest',
                'fit': list(self.fit),
                'inner_evaluate': list(self.inner),
                'evaluate': list(self.outer),
                'labels': {pid: (index % 5) + 1
                           for index, pid in enumerate(self.fit)}}
        return self.store(fold)


class FixtureTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory

    def fixture(self, **kwargs):
        return Fixture(self.directory.name, **kwargs)


class RequestBoundaryTests(FixtureTestCase):
    def test_held_out_label_map_is_rejected(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        WORKER.validate_request(request(fold, fixture.titles))
        for held_out in ('inner-0', 'outer-0'):
            mutated = dict(fold)
            mutated['labels'] = dict(fold['labels'])
            mutated['labels'][held_out] = 5
            with self.assertRaises(ValueError):
                WORKER.validate_request(request(mutated, fixture.titles))
            with self.assertRaises(ValueError):
                WORKER.validate_fold(mutated, 0, fixture.titles, dict(HYPER))

    def test_fit_label_keyset_must_be_exact(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        missing = dict(fold)
        missing['labels'] = dict(fold['labels'])
        missing['labels'].pop(fixture.fit[0])
        with self.assertRaises(ValueError):
            WORKER.validate_request(request(missing, fixture.titles))

    def test_labels_must_be_integer_ratings_one_to_five(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        for invalid in (0, 6, True, 2.0, '3'):
            mutated = dict(fold)
            mutated['labels'] = dict(fold['labels'])
            mutated['labels'][fixture.fit[0]] = invalid
            with self.assertRaises(ValueError):
                WORKER.validate_request(request(mutated, fixture.titles))

    def test_population_level_labels_are_forbidden(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        payload = request(fold, fixture.titles)
        payload['labels'] = {'inner-0': 5}
        with self.assertRaises(ValueError):
            WORKER.validate_request(payload)

    def test_fold_seeds_must_be_unique(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        duplicate = dict(fold)
        with self.assertRaises(ValueError):
            WORKER.validate_request(
                request(fold, fixture.titles, folds=[fold, duplicate]))

    def test_fit_labels_must_agree_across_folds(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        altered = dict(fold)
        altered['seed'] = 43
        altered['labels'] = dict(fold['labels'])
        altered['labels'][fixture.fit[0]] = 1 + (
            altered['labels'][fixture.fit[0]] % 5)
        with self.assertRaises(ValueError):
            WORKER.validate_request(
                request(fold, fixture.titles, folds=[fold, altered]))

    def test_folded_title_groups_must_be_disjoint(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        groups = dict(fixture.titles)
        groups['inner-0'] = groups[fixture.fit[0]]
        with self.assertRaises(ValueError):
            WORKER.validate_request(request(fold, groups))

    def test_epoch_override_must_stay_within_hyper(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        too_long = dict(fold)
        too_long['epochs'] = 3
        with self.assertRaises(ValueError):
            WORKER.validate_request(request(too_long, fixture.titles))
        allowed = dict(fold)
        allowed['epochs'] = 1
        WORKER.validate_request(request(allowed, fixture.titles))

    def test_gpu_memory_fraction_is_capped(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        with self.assertRaises(ValueError):
            WORKER.validate_request(
                request(fold, fixture.titles, memory_fraction=.61))
        WORKER.validate_request(
            request(fold, fixture.titles, memory_fraction=.6))


class ArrayBindingTests(FixtureTestCase):
    def test_stale_array_digest_is_rejected(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        WORKER.load_fold_arrays(fold, fixture.titles)
        stale = dict(fold)
        stale['array_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(stale, fixture.titles)

    def test_metadata_pool_order_must_match_the_request(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        metadata = dict(fixture.metadata)
        metadata['fit'] = list(reversed(fixture.fit))
        reordered = fixture.store(fold, metadata=metadata)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(reordered, fixture.titles)

    def test_relation_order_must_match_the_contract(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        metadata = dict(fixture.metadata)
        metadata['relations'] = list(reversed(RELATIONS))
        reordered = fixture.store(fold, metadata=metadata)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(reordered, fixture.titles)

    def test_out_of_fit_neighbor_index_is_rejected(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        fixture.fit_neighbors[2, 0, 0] = len(fixture.fit)
        broken = fixture.store(fold)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_query_neighbor_index_must_address_fitting_rows(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        fixture.inner_neighbors[0, 0, 0] = len(fixture.fit)
        broken = fixture.store(fold)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_duplicate_fit_titles_are_valid_when_edges_avoid_the_group(self):
        fixture = self.fixture(duplicate=(0, 1))
        fold = fixture.make_fold()
        arrays = WORKER.load_fold_arrays(fold, fixture.titles)
        self.assertEqual(arrays.rows['fit'], 6)
        self.assertEqual(arrays.fit_groups[0], arrays.fit_groups[1])

    def test_own_title_group_fit_edge_is_rejected(self):
        fixture = self.fixture(duplicate=(0, 1))
        fold = fixture.make_fold()
        fixture.fit_neighbors[0, 0, 0] = 1
        broken = fixture.store(fold)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_query_own_title_group_edge_is_rejected(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        groups = dict(fixture.titles)
        groups['inner-0'] = groups[fixture.fit[0]]
        fixture.inner_neighbors[0, 0, 0] = 0
        broken = fixture.store(fold)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, groups)

    def test_duplicate_support_title_group_is_rejected(self):
        fixture = self.fixture(duplicate=(0, 1))
        fold = fixture.make_fold()
        fixture.fit_neighbors[2, 1, 0] = 0
        fixture.fit_neighbors[2, 1, 1] = 1
        fixture.fit_weights[2, 1, :2] = (0.5, 0.5)
        broken = fixture.store(fold)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_duplicate_support_id_is_rejected(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        fixture.fit_neighbors[2, 0, 0] = 3
        fixture.fit_neighbors[2, 0, 1] = 3
        fixture.fit_weights[2, 0, :2] = (0.5, 0.5)
        broken = fixture.store(fold)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_relation_weights_must_sum_to_zero_or_one(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        fixture.fit_weights[2, 0, :] = (0.3, 0.3, 0.0)
        broken = fixture.store(fold)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_negative_weights_are_rejected(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        fixture.fit_weights[2, 0, 0] = -0.5
        broken = fixture.store(fold)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_label_arrays_are_rejected(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        arrays = fixture.arrays()
        arrays['fit_labels'] = np.arange(len(fixture.fit), dtype=np.int64)
        broken = fixture.store(fold, arrays=arrays)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_missing_arrays_are_rejected(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        arrays = fixture.arrays()
        arrays.pop('outer_weights')
        broken = fixture.store(fold, arrays=arrays)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_fit_groups_must_reproduce_the_title_partition(self):
        fixture = self.fixture()
        fold = fixture.make_fold()
        arrays = fixture.arrays()
        array = np.asarray(fixture.fit_groups, dtype=np.int64).copy()
        array[1] = array[0]
        arrays['fit_groups'] = array
        broken = fixture.store(fold, arrays=arrays)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_duplicate_titles_must_share_one_group_value(self):
        fixture = self.fixture(duplicate=(0, 1))
        fold = fixture.make_fold()
        arrays = fixture.arrays()
        array = np.asarray(fixture.fit_groups, dtype=np.int64).copy()
        array[1] = 42
        arrays['fit_groups'] = array
        broken = fixture.store(fold, arrays=arrays)
        with self.assertRaises(ValueError):
            WORKER.load_fold_arrays(broken, fixture.titles)

    def test_empty_inner_pool_is_accepted(self):
        fixture = self.fixture(inner=[])
        fold = fixture.make_fold()
        WORKER.validate_request(request(fold, fixture.titles))
        arrays = WORKER.load_fold_arrays(fold, fixture.titles)
        self.assertEqual(arrays.rows['inner'], 0)
        self.assertEqual(arrays.inner_x.shape, (0, fixture.dimension))
        self.assertEqual(arrays.inner_neighbors.shape,
                         (0, len(RELATIONS), fixture.neighbors))


class DenseAggregationTests(unittest.TestCase):
    def test_padding_does_not_erase_positive_index_zero_or_add_absent_bias(self):
        neighbors = np.array([[[0, 1, 0], [0, 0, 0]]], dtype=np.int64)
        weights = np.array([[[.75, .25, 0], [0, 0, 0]]], dtype=np.float32)
        adjacency, mass = WORKER._dense_adjacency(neighbors, weights, 3)
        features = np.array([[4, 1], [8, 5], [-1, 2]], dtype=np.float32)
        bias = np.array([9, -3], dtype=np.float32)
        messages = adjacency @ features + mass.T[:, :, None] * bias
        np.testing.assert_allclose(messages, [[[14, -1]], [[0, 0]]])


class MaskingTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.asarray([5, 4, 3, 2, 1, 5], dtype=np.int64)
        self.groups = np.asarray([10, 10, 20, 30, 40, 50], dtype=np.int64)

    def test_every_member_of_a_target_title_group_is_masked(self):
        for target in (0, 1):
            masked, references = WORKER.episode_context(
                self.labels, self.groups, [target], 'rated-graph')
            self.assertEqual(masked.tolist(), [0, 0, 3, 2, 1, 5])
            self.assertEqual(references.tolist(), [False, False, True, True, True, True])
        self.assertEqual(self.labels.tolist(), [5, 4, 3, 2, 1, 5])

    def test_target_label_cannot_change_the_masked_context(self):
        for target in (0, 2, 4):
            changed = self.labels.copy()
            changed[target] = 1 + (int(changed[target]) % 5)
            original, references = WORKER.episode_context(
                self.labels, self.groups, [target], 'rated-graph')
            altered, other_references = WORKER.episode_context(
                changed, self.groups, [target], 'rated-graph')
            self.assertEqual(altered.tolist(), original.tolist())
            self.assertEqual(int(original[target]), WORKER.UNKNOWN_RATING)
            np.testing.assert_array_equal(references, other_references)

    def test_every_target_group_in_a_minibatch_is_masked(self):
        masked, references = WORKER.episode_context(
            self.labels, self.groups, [0, 3], 'rated-graph')
        self.assertEqual(masked.tolist(), [0, 0, 3, 0, 1, 5])
        self.assertEqual(references.tolist(), [False, False, True, False, True, True])

    def test_target_rows_must_address_fitting_rows(self):
        for rows in ([6], [-1]):
            with self.assertRaises(ValueError):
                WORKER.episode_context(self.labels, self.groups, rows, 'rated-graph')

    def test_unrated_control_zeroes_every_context_rating(self):
        rated, rated_references = WORKER.episode_context(
            self.labels, self.groups, [0], 'rated-graph')
        self.assertEqual(rated.tolist(), [0, 0, 3, 2, 1, 5])
        control, references = WORKER.episode_context(
            self.labels, self.groups, [0], 'unrated-graph')
        self.assertEqual(control.tolist(), [0] * len(self.labels))
        np.testing.assert_array_equal(references, rated_references)
        self.assertEqual(references.tolist(), [False, False, True, True, True, True])
        inference, inference_references = WORKER.episode_context(
            self.labels, self.groups, [], 'unrated-graph')
        self.assertEqual(inference.tolist(), [0] * len(self.labels))
        self.assertTrue(inference_references.all())

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            WORKER.episode_context(
                self.labels, self.groups, [0], 'label-smoothing-graph')


if __name__ == '__main__':
    unittest.main()
