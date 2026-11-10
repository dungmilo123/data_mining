"""Behaviour regressions for the autoregressive slate decoder worker.

The worker may only see fitting ratings, must build title-group episodes with
the canonical venue mix and lexicographic representatives, must teach grade
mass targets and STOP, and must decode ordered duplicate-free slates with no
fabricated gain/probability fields.  These tests exercise a schema-valid NPZ
fold, the pure validation/sampling/teacher helpers and a real (not mocked) tiny
CPU model when Torch is installed.  They never touch CUDA, the original CSV or
held-out truths.
"""
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from reading_priority.data import ROOT

SPEC = importlib.util.spec_from_file_location(
    'slate_worker', ROOT / 'runtimes/gpu/slate_worker.py')
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)

RELATIONS = list(WORKER._graph_worker().RELATIONS)
FIT = tuple(f'fit-{index:02d}' for index in range(12))
INNER = ('inner-0', 'inner-1')
OUTER = ('outer-0', 'outer-1')
TITLES = {pid: f'paper {pid}' for pid in FIT}
TITLES['fit-10'] = TITLES['fit-11'] = 'shared paper'
TITLES.update({'inner-0': 'inner zero', 'inner-1': 'inner one',
               'outer-0': 'outer zero', 'outer-1': 'outer one'})
VENUES = {
    'fit-00': 'cav', 'fit-01': 'cav', 'fit-02': 'cav',
    'fit-03': 'lics', 'fit-04': 'lics', 'fit-05': 'kr', 'fit-06': 'kr',
    'fit-07': 'lpnmr', 'fit-08': 'lpnmr', 'fit-09': 'iclp',
    'fit-10': 'iclp', 'fit-11': 'cav',
    'inner-0': 'cav', 'inner-1': 'lics', 'outer-0': 'kr', 'outer-1': 'iclp',
}
LABELS = {'fit-00': 5, 'fit-01': 5, 'fit-02': 4, 'fit-03': 3, 'fit-04': 2,
          'fit-05': 1, 'fit-06': 1, 'fit-07': 2, 'fit-08': 3, 'fit-09': 4,
          'fit-10': 5, 'fit-11': 1}
HYPER = {
    'epochs': 2, 'hidden': 8, 'dropout': 0.0, 'lr': 0.001,
    'weight_decay': 0.01, 'episodes': 2, 'warmup_epochs': 5,
    'rl_weight': 0.1, 'mode': 'self-critical', 'episode_sizes': [3, 4],
}


class Fixture:
    """One schema-valid synthetic fold NPZ plus request metadata."""

    def __init__(self, directory, dimension=6):
        self.root = Path(directory)
        self.dimension = dimension
        generator = np.random.default_rng(20261030)
        self.fit_x = generator.normal(
            size=(len(FIT), dimension)).astype(np.float32)
        self.inner_x = generator.normal(
            size=(len(INNER), dimension)).astype(np.float32)
        self.outer_x = generator.normal(
            size=(len(OUTER), dimension)).astype(np.float32)
        titles = sorted({TITLES[pid] for pid in FIT})
        codes = [titles.index(TITLES[pid]) for pid in FIT]
        self.fit_groups = np.asarray(codes, dtype=np.int64)
        entries = len(FIT) + len(INNER) + len(OUTER)
        zeros = np.zeros((entries, len(RELATIONS), 1), dtype=np.int64)
        weights = np.zeros((entries, len(RELATIONS), 1), dtype=np.float32)
        self.arrays = {
            'fit_x': self.fit_x, 'inner_x': self.inner_x,
            'outer_x': self.outer_x,
            'fit_neighbors': zeros[:len(FIT)],
            'inner_neighbors': zeros[len(FIT):len(FIT) + len(INNER)],
            'outer_neighbors': zeros[len(FIT) + len(INNER):],
            'fit_weights': weights[:len(FIT)],
            'inner_weights': weights[len(FIT):len(FIT) + len(INNER)],
            'outer_weights': weights[len(FIT) + len(INNER):],
            'fit_groups': self.fit_groups,
        }
        self.metadata = {'version': 1, 'relations': RELATIONS,
                         'neighbors': 1, 'fit': list(FIT),
                         'inner_evaluate': list(INNER),
                         'evaluate': list(OUTER)}

    def store(self, fold, *, arrays=None, metadata=None, name='fold.npz'):
        path = self.root / name
        payload = dict(self.arrays if arrays is None else arrays)
        payload['metadata'] = np.asarray(json.dumps(
            self.metadata if metadata is None else metadata))
        np.savez(path, **payload)
        updated = dict(fold)
        updated['arrays'] = str(path.resolve())
        updated['array_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        return updated

    def make_fold(self):
        return self.store({
            'seed': 42, 'digest': 'fixture-digest',
            'fit': list(FIT), 'inner_evaluate': list(INNER),
            'evaluate': list(OUTER), 'labels': dict(LABELS)})


def request(fold, *, hyper=None, folds=None, **overrides):
    merged = dict(HYPER)
    if hyper:
        merged.update(hyper)
    payload = {'seed': 20261030, 'source_sha256': 'synthetic-source',
               'memory_fraction': .6, 'groups': dict(TITLES),
               'venues': dict(VENUES), 'hyper': merged,
               'folds': folds if folds is not None else [fold]}
    payload.update(overrides)
    return payload


class FixtureCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory
        self.fixture = Fixture(directory.name)

    def fold(self, **kwargs):
        return self.fixture.make_fold(**kwargs)


class RequestTests(FixtureCase):

    def test_exact_request_keys_and_forbidden_labels(self):
        fold = self.fold()
        missing = request(fold)
        missing.pop('venues')
        with self.assertRaises(ValueError):
            WORKER.validate_request(missing)
        extra = request(fold)
        extra['metadata'] = []
        with self.assertRaises(ValueError):
            WORKER.validate_request(extra)
        labelled = request(fold)
        labelled['labels'] = {'inner-0': 5}
        with self.assertRaises(ValueError):
            WORKER.validate_request(labelled)
        WORKER.validate_request(request(fold, memory_fraction=.6))
        with self.assertRaises(ValueError):
            WORKER.validate_request(request(fold, memory_fraction=.61))

    def test_every_pool_id_needs_venue_metadata(self):
        fold = self.fold()
        venues = dict(VENUES)
        venues.pop('inner-0')
        with self.assertRaises(ValueError):
            WORKER.validate_request(request(fold, venues=venues))

    def test_held_out_labels_are_rejected(self):
        fold = self.fold()
        for held_out in ('inner-0', 'outer-0'):
            mutated = dict(fold)
            mutated['labels'] = dict(fold['labels'])
            mutated['labels'][held_out] = 5
            with self.assertRaises(ValueError):
                WORKER.validate_request(request(mutated))

    def test_fold_seeds_must_be_unique_and_epoch_override_bounded(self):
        fold = self.fold()
        with self.assertRaises(ValueError):
            WORKER.validate_request(
                request(fold, folds=[fold, dict(fold)]))
        altered = dict(fold, seed=43, labels=dict(fold['labels']))
        altered['labels'][FIT[0]] = 1 + (altered['labels'][FIT[0]] % 5)
        with self.assertRaises(ValueError):
            WORKER.validate_request(request(fold, folds=[fold, altered]))
        too_long = dict(fold)
        too_long['epochs'] = 3
        with self.assertRaises(ValueError):
            WORKER.validate_request(request(too_long))
        allowed = dict(fold)
        allowed['epochs'] = 1
        WORKER.validate_request(request(allowed))

    def test_hyper_is_exact_and_dimension_budgets_positive(self):
        for change in ({'epochs': 0}, {'hidden': 0}, {'dropout': 1.0},
                       {'lr': 0.0}, {'weight_decay': -0.1},
                       {'episodes': 0}, {'warmup_epochs': -1},
                       {'rl_weight': -0.1}, {'mode': 'supervised'},
                       {'episode_sizes': []}, {'episode_sizes': [3, 0]},
                       {'episode_sizes': [3, True]},
                       {'episode_sizes': '3,4'}):
            hyper = dict(HYPER)
            hyper.update(change)
            with self.assertRaises(ValueError):
                WORKER.validate_hyper(hyper)
        extra = dict(HYPER)
        extra['batch_size'] = 4
        with self.assertRaises(ValueError):
            WORKER.validate_hyper(extra)
        multi = dict(HYPER, episode_sizes=[2, 3, 4])
        self.assertEqual(WORKER.validate_hyper(multi)['episode_sizes'],
                         [2, 3, 4])
        # A one-epoch smoke with warmup 5 is valid and simply trains no RL.
        smoke = dict(HYPER, epochs=1, warmup_epochs=5)
        self.assertEqual(WORKER.validate_hyper(smoke)['epochs'], 1)

    def test_array_identity_and_group_partition_are_bound(self):
        fold = self.fold()
        stale = dict(fold)
        stale['array_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            WORKER._graph_worker().load_fold_arrays(stale, TITLES)
        metadata = dict(self.fixture.metadata)
        metadata['fit'] = list(reversed(FIT))
        reordered = self.fixture.store(fold, metadata=metadata, name='bad.npz')
        with self.assertRaises(ValueError):
            WORKER._graph_worker().load_fold_arrays(reordered, TITLES)
        arrays = dict(self.fixture.arrays)
        codes = arrays['fit_groups'].copy()
        codes[1] = codes[0]  # two distinct titles now claim one group
        arrays['fit_groups'] = codes
        merged = self.fixture.store(fold, arrays=arrays, name='groups.npz')
        with self.assertRaises(ValueError):
            WORKER._graph_worker().load_fold_arrays(merged, TITLES)


class SamplingTests(FixtureCase):
    def test_venue_quotas_match_the_fixed_protocol(self):
        self.assertEqual(WORKER.venue_quotas(298),
                         {'cav': 109, 'lics': 94, 'kr': 76, 'lpnmr': 19,
                          'iclp': 0})
        self.assertEqual(WORKER.venue_quotas(596),
                         {'cav': 218, 'lics': 188, 'kr': 152, 'lpnmr': 38,
                          'iclp': 0})
        small = WORKER.venue_quotas(3)
        self.assertEqual((small['cav'], small['lics'], small['kr'],
                          small['lpnmr'], small['iclp']), (1, 1, 1, 0, 0))
        mixed = WORKER.venue_quotas(10)
        self.assertEqual((mixed['cav'], mixed['lics'], mixed['kr'],
                          mixed['lpnmr'], mixed['iclp']), (4, 3, 2, 1, 0))
        self.assertEqual(sum(mixed.values()), 10)

    def test_group_pool_uses_lexicographic_representative(self):
        slots = WORKER.group_pool(FIT, TITLES, VENUES)
        self.assertEqual(len(slots), 11)
        shared = [slot for slot in slots if slot['title'] == 'shared paper']
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0]['representative'], 'fit-10')
        self.assertEqual(shared[0]['venue'], 'iclp')
        self.assertEqual(shared[0]['members'], ('fit-10', 'fit-11'))
        with self.assertRaises(ValueError):
            WORKER.group_pool(FIT, TITLES,
                              {**VENUES, 'fit-03': ''})

    def test_epoch_plan_sizes_mixes_and_determinism(self):
        hyper = dict(HYPER, episodes=4, episode_sizes=[3, 4])
        plan = WORKER.epoch_episodes(FIT, TITLES, VENUES, hyper, 1, 77)
        self.assertEqual(plan, WORKER.epoch_episodes(
            FIT, TITLES, VENUES, hyper, 1, 77))
        self.assertEqual([len(row) for row in plan], [3, 4, 3, 4])
        representatives = WORKER.QUERY.group_representatives(FIT, TITLES)
        for index, rows in enumerate(plan):
            ids = [FIT[row] for row in rows]
            self.assertEqual(len(set(rows)), len(rows))
            self.assertEqual(len({TITLES[pid] for pid in ids}), len(ids))
            for pid in ids:
                self.assertEqual(representatives[TITLES[pid]], pid)
            if index < 2:
                quotas = WORKER.venue_quotas(len(rows))
                counts = {}
                for pid in ids:
                    counts[VENUES[pid]] = counts.get(VENUES[pid], 0) + 1
                for venue, quota in quotas.items():
                    self.assertEqual(counts.get(venue, 0), quota)

    def test_full_fit_episodes_keep_iclp_eligible(self):
        hyper = dict(HYPER, episodes=3, episode_sizes=[3, 4, 11])
        plan = WORKER.epoch_episodes(FIT, TITLES, VENUES, hyper, 2, 5)
        full = [FIT[row] for row in plan[2]]
        self.assertEqual(len(full), 11)
        self.assertIn('iclp', {VENUES[pid] for pid in full})

    def test_short_or_missing_pools_fail_instead_of_shrinking(self):
        hyper = dict(HYPER, episodes=1, episode_sizes=[4, 4])
        subset = ['fit-00', 'fit-03', 'fit-05', 'fit-07']
        with self.assertRaises(ValueError):
            WORKER.epoch_episodes(subset, TITLES, VENUES, hyper, 1, 9)
        too_big = dict(HYPER, episodes=3, episode_sizes=[3, 4, 12])
        with self.assertRaises(ValueError):
            WORKER.epoch_episodes(FIT, TITLES, VENUES, too_big, 1, 9)
        with self.assertRaises(ValueError):
            WORKER.epoch_episodes(FIT, TITLES,
                                  {**VENUES, 'fit-00': ''}, hyper, 1, 9)


class TeacherTests(unittest.TestCase):
    def test_oracle_ties_use_grade_then_lexicographic_id(self):
        ids = ['p3', 'p1', 'p2', 'p0']
        labels = {'p0': 1, 'p1': 5, 'p2': 5, 'p3': 5}
        # Teacher order is p1, p2, p3 (lexicographic inside grade 5); the best
        # prefix selects all three, so positions map to episode rows 1, 2, 0.
        self.assertEqual(WORKER.teacher_plan(ids, labels), [1, 2, 0])

    def test_no_positive_episode_stops_immediately(self):
        ids = ['b', 'a', 'c']
        labels = {pid: 1 for pid in ids}
        self.assertEqual(WORKER.teacher_plan(ids, labels), [])

    def test_grade_mass_includes_every_unselected_peer(self):
        grades = np.asarray([5, 4, 5, 5, 1])
        selected = np.asarray([True, False, False, False, False])
        mask = WORKER.teacher_mass(selected, grades, 5)
        self.assertEqual(mask.tolist(), [False, False, True, True, False])
        self.assertEqual(WORKER.teacher_mass(selected, grades, 4).tolist(),
                         [False, True, False, False, False])
        with self.assertRaises(ValueError):
            WORKER.teacher_mass(selected, grades, 2)
        with self.assertRaises(ValueError):
            WORKER.teacher_mass(np.ones(5, dtype=bool), grades, 5)
        with self.assertRaises(ValueError):
            WORKER.teacher_mass(selected, grades[:3], 5)


def torch_module():
    try:
        import torch
    except ModuleNotFoundError:
        return None
    return torch


TORCH = torch_module()
NEEDS_TORCH = unittest.skipUnless(TORCH is not None, 'PyTorch is not installed')


def tiny_model(dropout=0.0):
    return WORKER.build_model(
        4, {'hidden': 4, 'dropout': dropout}, 'cpu')


def force_stop(model):
    model.key.weight.data.zero_()
    model.query.weight.data.zero_()
    model.query.bias.data.zero_()
    model.score.weight.data.fill_(1.0)
    model.score.bias.data.zero_()
    model.stop_key.data.fill_(1000.0)


def force_select_all(model):
    force_stop(model)
    model.stop_key.data.fill_(-1000.0)


@NEEDS_TORCH
class DecodeTests(unittest.TestCase):
    def test_empty_pool_stays_empty(self):
        model = tiny_model()
        self.assertEqual(WORKER.decode_pool(model, TORCH.zeros(0, 4), [], 'cpu'),
                         {'ids': [], 'slate': []})

    def test_learned_stop_can_end_the_trajectory(self):
        torch = TORCH
        model = tiny_model()
        force_stop(model)
        ids = ['d', 'b', 'a', 'c']
        encodings = torch.from_numpy(
            np.random.default_rng(3).normal(size=(4, 4)).astype(np.float32))
        self.assertEqual(WORKER.rollout_greedy(model, encodings, ids, 'cpu'), [])

    def test_greedy_never_repeats_and_breaks_ties_by_id(self):
        torch = TORCH
        model = tiny_model()
        force_select_all(model)
        ids = ['d', 'b', 'a', 'c']
        encodings = torch.from_numpy(
            np.random.default_rng(4).normal(size=(4, 4)).astype(np.float32))
        slate = WORKER.rollout_greedy(model, encodings, ids, 'cpu')
        self.assertEqual(slate, sorted(ids))
        self.assertEqual(len(set(slate)), 4)
        payload = WORKER.decode_pool(model, encodings, ids, 'cpu')
        self.assertEqual(payload, {'ids': ids, 'slate': sorted(ids)})

    def test_greedy_is_permutation_invariant(self):
        torch = TORCH
        model = tiny_model()
        ids = ['d', 'b', 'a', 'c']
        encodings = torch.from_numpy(
            np.random.default_rng(8).normal(size=(4, 4)).astype(np.float32))
        permutation = [2, 0, 3, 1]
        permuted_ids = [ids[index] for index in permutation]
        permuted = encodings[torch.tensor(permutation)]
        first = WORKER.rollout_greedy(model, encodings, ids, 'cpu')
        second = WORKER.rollout_greedy(model, permuted, permuted_ids, 'cpu')
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), len(first))

    def test_sampled_rollout_is_deterministic_and_finite(self):
        torch = TORCH
        model = tiny_model()
        force_select_all(model)
        ids = ['d', 'b', 'a', 'c']
        encodings = torch.from_numpy(
            np.random.default_rng(5).normal(size=(4, 4)).astype(np.float32))
        torch.manual_seed(11)
        first, log_probability = WORKER.rollout_sample(
            model, encodings, ids, 'cpu')
        torch.manual_seed(11)
        second, second_log = WORKER.rollout_sample(
            model, encodings, ids, 'cpu')
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), len(first))
        self.assertTrue(set(first) <= set(ids))
        self.assertTrue(bool(torch.isfinite(log_probability)))
        self.assertTrue(bool(torch.isfinite(second_log)))
        torch.manual_seed(2)
        empty, empty_log = WORKER.rollout_sample(
            model, encodings[:0], [], 'cpu')
        self.assertEqual(empty, [])
        self.assertTrue(bool(torch.isfinite(empty_log)))

    def test_teacher_stop_is_trained_for_an_empty_plan(self):
        torch = TORCH
        model = tiny_model()
        force_stop(model)
        ids = ['a', 'b', 'c']
        labels = {pid: 1 for pid in ids}
        encodings = torch.from_numpy(
            np.random.default_rng(6).normal(size=(3, 4)).astype(np.float32))
        loss, log = WORKER.teacher_loss(model, encodings, ids, labels)
        self.assertEqual(log, {'teacher_steps': 0})
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreaterEqual(float(loss), 0.0)

    def test_teacher_loss_follows_the_best_prefix_length(self):
        torch = TORCH
        model = tiny_model()
        ids = ['a', 'b', 'c']
        labels = {'a': 5, 'b': 5, 'c': 1}
        self.assertEqual(WORKER.teacher_plan(ids, labels), [0, 1])
        encodings = torch.from_numpy(
            np.random.default_rng(7).normal(size=(3, 4)).astype(np.float32))
        loss, log = WORKER.teacher_loss(model, encodings, ids, labels)
        self.assertEqual(log, {'teacher_steps': 2})
        self.assertTrue(bool(torch.isfinite(loss)))


    def test_continue_penalty_is_not_diluted_by_tied_candidate_count(self):
        model = tiny_model()
        force_stop(model)
        model.stop_key.data.fill_(0.25)
        penalties = []
        for count in (3, 30):
            ids = [str(index) for index in range(count)]
            loss, _ = WORKER.teacher_loss(
                model, TORCH.zeros(count, 4), ids, dict.fromkeys(ids, 5))
            # Every paper is worthwhile. Remove only the deterministic final
            # STOP step's zero loss to compare the per-continue-step penalty.
            penalties.append(float(loss.detach()) * (count + 1) / count)
        self.assertGreater(penalties[0], 0.0)
        self.assertAlmostEqual(penalties[0], penalties[1], places=5)

    def test_stop_probability_and_gradient_do_not_depend_on_pool_size(self):
        expected = 1 / (1 + math.exp(-1.0))
        for count in (3, 30):
            with self.subTest(count=count):
                logits = TORCH.cat([TORCH.zeros(count), TORCH.tensor([1.0])])
                logits.requires_grad_()
                log_probabilities = WORKER._policy_log_probs(logits)
                self.assertAlmostEqual(
                    float(log_probabilities[-1].exp().detach()), expected,
                    places=6)
                self.assertAlmostEqual(
                    float(log_probabilities.exp().sum().detach()), 1.0,
                    places=6)
                # A fitting teacher requiring continuation must exert the
                # same STOP gradient regardless of the number of grade ties.
                (-TORCH.logsumexp(log_probabilities[:-1], dim=0)).backward()
                self.assertAlmostEqual(float(logits.grad[-1]), expected,
                                       places=6)

    def test_exhausted_pool_leaves_only_a_finite_stop_action(self):
        logits = TORCH.tensor([float('-inf'), float('-inf'), 1.0],
                              requires_grad=True)
        log_probabilities = WORKER._policy_log_probs(logits)
        self.assertEqual(log_probabilities.exp().detach().tolist(),
                         [0.0, 0.0, 1.0])
        (-log_probabilities[-1]).backward()
        self.assertTrue(bool(TORCH.isfinite(logits.grad).all()))


@NEEDS_TORCH
class TrainingTests(FixtureCase):
    def test_one_epoch_self_critical_reports_real_slates_and_cache_contract(self):
        fold = self.fold()
        arrays = WORKER._graph_worker().load_fold_arrays(fold, TITLES)
        hyper = dict(HYPER, epochs=1, warmup_epochs=0, episodes=2,
                     episode_sizes=[3, 4], mode='self-critical')
        payload = request(fold, hyper=hyper)
        report = WORKER.train_fold(payload, fold, arrays, 'cpu')
        self.assertEqual(len(report), 1)
        row = report[0]
        self.assertEqual(row['epoch'], 1)
        self.assertTrue(np.isfinite(row['loss']))
        self.assertTrue(np.isfinite(row['teacher_loss']))
        self.assertIn('self_critical', row)
        self.assertEqual(row['self_critical']['episodes'], 2)
        self.assertTrue(0.0 <= row['self_critical']['sample_reward'] <= 1.0)
        self.assertTrue(np.isfinite(row['self_critical']['mean_advantage']))
        self.assertEqual(row['inner']['ids'], list(INNER))
        self.assertEqual(row['outer']['ids'], list(OUTER))
        for block in (row['inner'], row['outer']):
            self.assertEqual(set(block), {'ids', 'slate'})
            slate = block['slate']
            self.assertEqual(len(set(slate)), len(slate))
            self.assertTrue(set(slate) <= set(block['ids']))
        entry = {'seed': fold['seed'], 'digest': fold['digest'],
                 'source': payload['source_sha256'], 'epochs': report,
                 'wall_seconds': 0.1}
        self.assertIs(WORKER.QUERY.cached_result(
            entry, fold, payload['source_sha256'], 1), entry)

    def test_imitation_epoch_does_not_emit_self_critical_rewards(self):
        fold = self.fold()
        arrays = WORKER._graph_worker().load_fold_arrays(fold, TITLES)
        hyper = dict(HYPER, epochs=1, warmup_epochs=5, episodes=1,
                     episode_sizes=[3, 4], mode='imitation')
        report = WORKER.train_fold(request(fold, hyper=hyper), fold, arrays,
                                   'cpu')
        self.assertNotIn('self_critical', report[0])
        self.assertEqual(set(report[0]['inner']), {'ids', 'slate'})


class ReceiptTests(unittest.TestCase):
    def test_existing_receipts_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fold-42.json'
            path.write_text('{}', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                WORKER._refuse_existing(path)


if __name__ == '__main__':
    unittest.main()
