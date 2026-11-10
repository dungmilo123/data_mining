"""Behavioural tests for the pure slate contracts and honest dispatcher.

These cover exact canonical slate rewards, exhaustive small teacher optima,
title-group/venue episode sampling, stale array-bound fold caches, inner-only
epoch selection and the dispatcher's label boundaries.  They never import
torch, train, call the GPU worker or touch the network.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from reading_priority import metric  # noqa: E402
from reading_priority.goal import protocol, slate  # noqa: E402
import goal_slate  # noqa: E402


def ordered_subsets(ids):
    from itertools import combinations, permutations
    for count in range(len(ids) + 1):
        for subset in combinations(ids, count):
            for order in permutations(subset):
                yield list(order)


def episode_fixture(counts):
    ids, groups, venues = [], {}, {}
    for venue, count in counts.items():
        for index in range(count):
            identity = f'{venue}-{index:02d}'
            ids.append(identity)
            groups[identity] = f'{venue} title {index}'
            venues[identity] = venue
    return ids, groups, venues


def fold_fixture(seed=42, digest='1' * 64, array_sha256='b' * 64):
    return {
        'seed': seed,
        'digest': digest,
        'fit': ['f1', 'f2'],
        'inner_evaluate': ['i1', 'i2'],
        'evaluate': ['o1', 'o2'],
        'labels': {'f1': 5, 'f2': 1},
        'arrays': f'/tmp/slate-{seed}.npz',
        'array_sha256': array_sha256,
    }


def payload_fixture(fold, *, inner_slate=('i1',), outer_slate=('o1',),
                    epochs=2, source='source'):
    rows = [{
        'epoch': epoch,
        'inner': {'ids': list(fold['inner_evaluate']),
                  'slate': list(inner_slate)},
        'outer': {'ids': list(fold['evaluate']),
                  'slate': list(outer_slate)},
        'teacher_loss': 0.5,
    } for epoch in range(1, epochs + 1)]
    return {'seed': fold['seed'], 'digest': fold['digest'],
            'source': source, 'epochs': rows, 'wall_seconds': 1.25}


class SlatePriorityTests(unittest.TestCase):
    def test_empty_slate_zeroes_every_id(self):
        priorities = slate.slate_priorities(['a', 'b'], [])
        self.assertEqual(priorities, {'a': 0.0, 'b': 0.0})

    def test_rank_priorities_follow_order(self):
        priorities = slate.slate_priorities(['a', 'b', 'c'], ['c', 'a'])
        self.assertEqual(priorities, {'a': 1.0, 'b': 0.0, 'c': 2.0})

    def test_full_and_single_selection_have_no_fraction_policy(self):
        ids = ['a', 'b', 'c', 'd']
        single = slate.slate_priorities(ids, ['b'])
        self.assertEqual(sum(value > 0 for value in single.values()), 1)
        self.assertEqual(single['b'], 1.0)
        full = slate.slate_priorities(ids, ['a', 'b', 'c', 'd'])
        self.assertEqual(sorted(full.values()), [1.0, 2.0, 3.0, 4.0])

    def test_rejects_invalid_identity_lists(self):
        with self.assertRaises(ValueError):
            slate.slate_priorities(['a', 'a'], [])
        with self.assertRaises(ValueError):
            slate.slate_priorities(['a', ''], [])
        with self.assertRaises(ValueError):
            slate.slate_priorities(['a'], ['a', 'a'])
        with self.assertRaises(ValueError):
            slate.slate_priorities(['a'], ['b'])
        with self.assertRaises(ValueError):
            slate.slate_priorities([], [])
        with self.assertRaises(ValueError):
            slate.slate_priorities('ab', [])


class CanonicalRewardTests(unittest.TestCase):

    def test_empty_slate_scores_zero(self):
        evaluation = slate.canonical_evaluation(['a', 'b'], {'a': 5, 'b': 1}, [])
        self.assertEqual((evaluation.score, evaluation.q, evaluation.r),
                         (0.0, 0.0, 0.0))
        self.assertEqual(evaluation.n_selected, 0)
        self.assertEqual(evaluation.selection_fraction, 0.0)

    def test_coverage_denominator_keeps_unselected_worthwhile_rows(self):
        ids = ['a', 'b', 'c', 'd']
        labels = {'a': 5, 'b': 4, 'c': 1, 'd': 1}
        single = slate.canonical_evaluation(ids, labels, ['a'])
        self.assertAlmostEqual(single.q, 1.0)
        self.assertAlmostEqual(single.r, 0.5)
        self.assertAlmostEqual(single.score, 2 * 1.0 * 0.5 / 1.5)
        self.assertEqual(single.n_selected, 1)
        self.assertAlmostEqual(single.selection_fraction, 0.25)
        both = slate.canonical_evaluation(ids, labels, ['a', 'b'])
        self.assertAlmostEqual(both.r, 1.0)
        self.assertGreater(both.score, single.score)
        low = slate.canonical_evaluation(ids, labels, ['c'])
        self.assertEqual((low.q, low.score), (0.0, 0.0))

    def test_rank_order_matters(self):
        ids = ['a', 'b']
        labels = {'a': 3, 'b': 5}
        good = slate.canonical_reward(ids, labels, ['b', 'a'])
        bad = slate.canonical_reward(ids, labels, ['a', 'b'])
        self.assertGreater(good, bad)

    def test_requires_exact_label_coverage(self):
        with self.assertRaises(ValueError):
            slate.canonical_reward(['a', 'b'], {'a': 5}, [])
        with self.assertRaises(ValueError):
            slate.canonical_reward(['a'], {'a': 5, 'b': 1}, [])

    def test_rejects_invalid_grades(self):
        for grade in (0, 6, True, 3.0, '3', None):
            with self.assertRaises(ValueError):
                slate.canonical_reward(['a'], {'a': grade}, ['a'])

    def test_rejects_invalid_slate(self):
        labels = {'a': 5, 'b': 1}
        for bad in (['a', 'a'], ['c'], 'a', None):
            with self.assertRaises(ValueError):
                slate.canonical_reward(['a', 'b'], labels, bad)


class OracleIndicesTests(unittest.TestCase):
    def test_exhaustive_small_optimum(self):
        ids = ['d', 'b', 'a', 'c']
        labels = {'a': 5, 'b': 5, 'c': 3, 'd': 1}
        brute_best = None
        for order in ordered_subsets(ids):
            key = (slate.canonical_reward(ids, labels, order), -len(order))
            if brute_best is None or key > brute_best[0]:
                brute_best = (key, order)
        best_score, best_count = brute_best[0][0], len(brute_best[1])
        indices = slate.oracle_indices(ids, labels)
        self.assertEqual(len(indices), best_count)
        prefix = [ids[position] for position in indices]
        teacher_order = sorted(ids, key=lambda pid: (-labels[pid], pid))
        self.assertEqual(prefix, teacher_order[:best_count])
        self.assertAlmostEqual(slate.canonical_reward(ids, labels, prefix),
                               best_score)
        for count in range(len(teacher_order) + 1):
            score = slate.canonical_reward(ids, labels, teacher_order[:count])
            self.assertLessEqual(score, best_score + 1e-12)
            if abs(score - best_score) < 1e-12:
                self.assertGreaterEqual(count, best_count)

    def test_grade_ties_resolve_lexicographically(self):
        ids = ['b', 'a', 'c']
        labels = {'a': 4, 'b': 4, 'c': 1}
        self.assertEqual(slate.oracle_indices(ids, labels), [1, 0])
        self.assertGreater(slate.canonical_reward(ids, labels, ['a', 'b']),
                           slate.canonical_reward(ids, labels,
                                                  ['a', 'b', 'c']))

    def test_no_positive_grade_stops_empty(self):
        ids = ['a', 'b', 'c']
        labels = {'a': 1, 'b': 1, 'c': 1}
        self.assertEqual(slate.oracle_indices(ids, labels), [])

    def test_all_positive_grades_extend_coverage(self):
        ids = ['a', 'b']
        labels = {'a': 5, 'b': 2}
        self.assertEqual(slate.oracle_indices(ids, labels), [0, 1])

    def test_rejects_missing_labels(self):
        with self.assertRaises(ValueError):
            slate.oracle_indices(['a', 'b'], {'a': 5})
        with self.assertRaises(ValueError):
            slate.oracle_indices(['a'], {'a': 0})


class VenueQuotaTests(unittest.TestCase):
    def test_fixed_mix_is_reproduced_exactly(self):
        self.assertEqual(slate.venue_quotas(298), dict(protocol.QUOTAS))
        self.assertEqual(slate.venue_quotas(596),
                         {venue: 2 * count
                          for venue, count in protocol.QUOTAS.items()})

    def test_largest_remainder_small_sizes(self):
        self.assertEqual(slate.venue_quotas(10),
                         {'cav': 4, 'iclp': 0, 'kr': 2, 'lics': 3, 'lpnmr': 1})
        self.assertEqual(slate.venue_quotas(8),
                         {'cav': 3, 'iclp': 0, 'kr': 2, 'lics': 3, 'lpnmr': 0})

    def test_quotas_are_nonnegative_and_sum_to_size(self):
        for size in range(1, 41):
            quotas = slate.venue_quotas(size)
            self.assertEqual(sum(quotas.values()), size)
            self.assertTrue(all(count >= 0 for count in quotas.values()))
        with self.assertRaises(ValueError):
            slate.venue_quotas(0)
        with self.assertRaises(ValueError):
            slate.venue_quotas(True)


class EpisodeSamplingTests(unittest.TestCase):
    def test_mix_episodes_obey_scaled_venue_quotas(self):
        ids, groups, venues = episode_fixture(
            {'cav': 3, 'lics': 3, 'kr': 2, 'iclp': 2})
        plan = slate.sample_episodes(ids, groups, venues, episodes=4,
                                     sizes=(8,), seed=7)
        self.assertEqual([len(episode) for episode in plan], [8, 8, 8, 8])
        for episode in plan[:2]:
            counts = {}
            for identity in episode:
                counts[venues[identity]] = counts.get(venues[identity], 0) + 1
            self.assertEqual(counts, {'cav': 3, 'lics': 3, 'kr': 2})

    def test_uniform_episodes_can_cover_zero_quota_venues(self):
        ids, groups, venues = episode_fixture(
            {'cav': 3, 'lics': 3, 'kr': 2, 'iclp': 2})
        plan = slate.sample_episodes(ids, groups, venues, episodes=4,
                                     sizes=(8, 8, 8, 9), seed=11)
        self.assertEqual(len(plan[3]), 9)
        self.assertTrue(any(venues[identity] == 'iclp' for identity in plan[3]))

    def test_episodes_use_distinct_title_groups_and_deterministic_representatives(self):
        ids, groups, venues = episode_fixture({'cav': 3, 'lics': 3, 'kr': 2})
        ids.append('cav-extra')
        groups['cav-extra'] = groups['cav-00']
        venues['cav-extra'] = 'cav'
        representatives = slate.group_representatives(ids, groups)
        self.assertEqual(representatives[groups['cav-00']], 'cav-00')
        plan = slate.sample_episodes(ids, groups, venues, episodes=2,
                                     sizes=(8,), seed=3)
        for episode in plan:
            self.assertEqual(len(set(episode)), len(episode))
            self.assertEqual(len({groups[pid] for pid in episode}), len(episode))
            self.assertLessEqual(
                sum(1 for pid in episode if groups[pid] == groups['cav-00']), 1)

    def test_group_spanning_venues_uses_representative_metadata(self):
        ids = ['z-kr', 'a-cav']
        groups = {'z-kr': 'Shared Paper', 'a-cav': 'Shared Paper'}
        venues = {'z-kr': 'kr', 'a-cav': 'cav'}
        self.assertEqual(slate.group_representatives(ids, groups),
                         {'Shared Paper': 'a-cav'})
        self.assertEqual(
            slate.sample_episodes(ids, groups, venues, episodes=1,
                                  sizes=(1,), seed=0), [['a-cav']])

    def test_sampling_is_seeded_and_reproducible(self):
        ids, groups, venues = episode_fixture(
            {'cav': 4, 'lics': 4, 'kr': 3, 'lpnmr': 2, 'iclp': 2})
        first = slate.sample_episodes(ids, groups, venues, episodes=4,
                                      sizes=(10,), seed=100)
        second = slate.sample_episodes(ids, groups, venues, episodes=4,
                                       sizes=(10,), seed=100)
        other = slate.sample_episodes(ids, groups, venues, episodes=4,
                                      sizes=(10,), seed=101)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)

    def test_small_venue_pool_raises_instead_of_shrinking(self):
        ids, groups, venues = episode_fixture({'cav': 2, 'lics': 3, 'kr': 2})
        with self.assertRaisesRegex(ValueError, 'cav.*needs 3'):
            slate.sample_episodes(ids, groups, venues, episodes=2,
                                  sizes=(8,), seed=0)

    def test_small_uniform_pool_raises(self):
        ids, groups, venues = episode_fixture({'cav': 3, 'lics': 3, 'kr': 2})
        with self.assertRaisesRegex(ValueError, 'needs 9 distinct fitting'):
            slate.sample_episodes(ids, groups, venues, episodes=3,
                                  sizes=(8, 8, 9), seed=0)

    def test_rejects_missing_metadata_and_bad_sizes(self):
        ids, groups, venues = episode_fixture({'cav': 2})
        with self.assertRaises(ValueError):
            slate.sample_episodes(ids, {}, venues, sizes=(1,))
        with self.assertRaises(ValueError):
            slate.sample_episodes(ids, groups, {}, sizes=(1,))
        for sizes in ((), (0,), (1.5,), '1'):
            with self.assertRaises(ValueError):
                slate.sample_episodes(ids, groups, venues, sizes=sizes)
        with self.assertRaises(ValueError):
            slate.sample_episodes(ids, groups, venues, episodes=0, sizes=(1,))
        with self.assertRaises(ValueError):
            slate.sample_episodes(ids, groups, venues, sizes=(1,), seed=True)


class CachedResultTests(unittest.TestCase):

    def test_full_fit_empty_inner_pool_is_valid(self):
        fold = fold_fixture()
        fold['inner_evaluate'] = []
        payload = payload_fixture(fold, inner_slate=())
        self.assertIs(slate.cached_result(payload, fold, 'source', 2), payload)
        payload['epochs'][0]['inner']['slate'] = ['i1']
        with self.assertRaises(ValueError):
            slate.cached_result(payload, fold, 'source', 2)

    def test_identity_mismatches_are_stale(self):
        fold = fold_fixture()
        payload = payload_fixture(fold)
        self.assertIs(slate.cached_result(payload, fold, 'source', 2), payload)
        self.assertIsNone(slate.cached_result(payload, fold, 'other', 2))
        other_seed = fold_fixture(seed=43)
        self.assertIsNone(slate.cached_result(payload, other_seed, 'source', 2))
        self.assertIsNone(slate.cached_result(
            payload, dict(fold, digest='2' * 64), 'source', 2))

    def test_array_identity_change_is_stale(self):
        fold = fold_fixture(array_sha256='b' * 64, digest='1' * 64)
        payload = payload_fixture(fold)
        refreshed = dict(fold, array_sha256='c' * 64, digest='3' * 64)
        self.assertIsNotNone(slate.cached_result(payload, fold, 'source', 2))
        self.assertIsNone(slate.cached_result(payload, refreshed, 'source', 2))

    def test_epoch_budget_and_sequence_are_bound(self):
        fold = fold_fixture()
        payload = payload_fixture(fold, epochs=2)
        self.assertIsNone(slate.cached_result(payload, fold, 'source', 3))
        broken = json.loads(json.dumps(payload))
        broken['epochs'][1]['epoch'] = 4
        self.assertIsNone(slate.cached_result(broken, fold, 'source', 2))

    def test_pool_mismatch_is_stale(self):
        fold = fold_fixture()
        payload = payload_fixture(fold)
        payload['epochs'][0]['inner']['ids'] = ['i2', 'i1']
        self.assertIsNone(slate.cached_result(payload, fold, 'source', 2))

    def test_contract_violations_raise(self):
        fold = fold_fixture()
        cases = []
        bad = payload_fixture(fold)
        bad['epochs'][0]['outer']['slate'] = ['o1', 'o1']
        cases.append(bad)
        bad = payload_fixture(fold)
        bad['epochs'][0]['outer']['slate'] = ['o9']
        cases.append(bad)
        bad = payload_fixture(fold)
        bad['epochs'][0]['inner']['slate'] = 'i1'
        cases.append(bad)
        bad = payload_fixture(fold)
        bad['epochs'][0]['outer']['gain'] = [0.5, 0.5]
        cases.append(bad)
        bad = payload_fixture(fold)
        bad['epochs'][0]['auc'] = 0.9
        cases.append(bad)
        for payload in cases:
            with self.assertRaises(ValueError):
                slate.cached_result(payload, fold, 'source', 2)

    def test_load_cached_missing_and_stale(self):
        fold = fold_fixture()
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            self.assertIsNone(slate.load_cached(directory, fold, 'source', 2))
            path = directory / 'fold-42.json'
            path.write_text(json.dumps(payload_fixture(fold)), encoding='utf-8')
            self.assertIsNotNone(slate.load_cached(directory, fold, 'source', 2))
            self.assertIsNone(slate.load_cached(directory, fold, 'changed', 2))




class DispatcherTests(unittest.TestCase):
    def setUp(self):
        self.dataset = type('Dataset', (), {
            'labels': {'o1': 5, 'o2': 4, 'o3': 1, 'e1': 4, 'e2': 2,
                       'i1': 5, 'i2': 1}})()
        self.selected = [protocol.Split(42, ('o1', 'o2'), ('e1', 'e2'))]


    def test_cache_identity_is_deterministic_and_source_bound(self):
        arguments = dict(hyper={'epochs': 2}, neighbors=1, source='a' * 64,
                         index_fingerprint='b' * 64, manifest='c' * 64,
                         model_seed=20261030)
        first = goal_slate.cache_identity(**arguments)
        self.assertEqual(first, goal_slate.cache_identity(**arguments))
        self.assertEqual(len(first), 64)
        self.assertNotEqual(
            first, goal_slate.cache_identity(**dict(arguments, source='d' * 64)))
        self.assertNotEqual(
            first, goal_slate.cache_identity(
                **dict(arguments, hyper={'epochs': 3})))


    def test_full_folds_require_an_inner_choice(self):
        with self.assertRaises(ValueError):
            goal_slate.build_full_folds(
                None, self.dataset, self.selected, Path('/tmp/arrays'),
                1, {})

    def test_pending_folds_only_misses_unwritten_or_stale_seeds(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            first = fold_fixture(seed=42)
            second = fold_fixture(seed=43, digest='2' * 64)
            (directory / 'fold-42.json').write_text(
                json.dumps(payload_fixture(first)), encoding='utf-8')
            missing = goal_slate.pending_folds(
                directory, [first, second], 'source', {'epochs': 2})
            self.assertEqual([fold['seed'] for fold in missing], [43])

    def test_inner_choice_reads_only_inner_labels_and_prefers_earliest(self):
        rows = [
            {'epoch': 1,
             'inner': {'ids': ['i1', 'i2'], 'slate': ['i2']},
             'outer': {'ids': ['o1'], 'slate': ['o1']}},
            {'epoch': 2,
             'inner': {'ids': ['i1', 'i2'], 'slate': ['i2']},
             'outer': {'ids': ['o1'], 'slate': ['o1']}},
            {'epoch': 3,
             'inner': {'ids': ['i1', 'i2'], 'slate': ['i1']},
             'outer': {'ids': ['o1'], 'slate': ['o1']}},
        ]
        picks, details = goal_slate.choose_inner_epochs(
            {42: {'epochs': rows}},
            {'i1': 5, 'i2': 1})
        self.assertEqual(picks[42]['epoch'], 3)
        self.assertEqual(len(details['42']), 3)
        self.assertEqual(details['42'][0]['score'],
                         details['42'][1]['score'])
        earliest, _ = goal_slate.choose_inner_epochs(
            {43: {'epochs': rows[:2]}}, {'i1': 5, 'i2': 1})
        self.assertEqual(earliest[43]['epoch'], 1)
        with self.assertRaises(ValueError):
            goal_slate.choose_inner_epochs({42: {'epochs': []}}, {})

    def test_full_scoring_uses_real_slates_and_ranks(self):
        results = {42: {'epochs': [
            {'epoch': 1, 'inner': {'ids': [], 'slate': []},
             'outer': {'ids': ['e1', 'e2'], 'slate': ['e2', 'e1']}}]}}
        rows, priorities, slates = goal_slate.score_full(
            results, self.selected, self.dataset.labels)
        self.assertEqual(rows[0]['seed'], 42)
        self.assertEqual(set(rows[0]), {'seed', 'score', 'q', 'r', 'selected',
                                        'fraction'})
        self.assertEqual(priorities['42'], {'e1': 1.0, 'e2': 2.0})
        self.assertEqual(slates['42'], ['e2', 'e1'])
        expected = metric.evaluate(
            [('e1', 4), ('e2', 2)], [('e1', 1.0), ('e2', 2.0)])
        self.assertEqual(rows[0]['score'], expected.score)
        self.assertEqual(rows[0]['selected'], 2)
        self.assertAlmostEqual(rows[0]['fraction'], 1.0)

    def test_full_scoring_rejects_a_foreign_outer_pool(self):
        results = {42: {'epochs': [
            {'epoch': 1, 'inner': {'ids': [], 'slate': []},
             'outer': {'ids': ['o1', 'o2'], 'slate': []}}]}}
        with self.assertRaises(ValueError):
            goal_slate.score_full(results, self.selected, self.dataset.labels)

    def test_merge_choices_preserves_other_shards(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'nested' / 'inner-choices.json'
            goal_slate.merge_choices(path, {42: {'epoch': 3, 'inner_score': .5}})
            merged = goal_slate.merge_choices(
                path, {43: {'epoch': 1, 'inner_score': .25}})
            self.assertEqual(set(merged), {'42', '43'})
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')),
                             {'42': {'epoch': 3, 'inner_score': .5},
                              '43': {'epoch': 1, 'inner_score': .25}})
            goal_slate.merge_choices(path, {42: {'epoch': 3, 'inner_score': .5}})
            with self.assertRaises(ValueError):
                goal_slate.merge_choices(
                    path, {42: {'epoch': 4, 'inner_score': .5}})

    def test_summary_statistics_are_exact(self):
        rows = [{'score': .5, 'q': .4, 'r': .5, 'selected': 2, 'fraction': .5},
                {'score': 1.0, 'q': .6, 'r': 1.0, 'selected': 3, 'fraction': .75}]
        result = goal_slate.summary(rows, candidate='slate',
                                    evaluation_scope='pilot',
                                    protocol_digest='d' * 64)
        self.assertAlmostEqual(result['mean'], .75)
        self.assertAlmostEqual(result['sd'], math.sqrt(.125))
        self.assertAlmostEqual(result['q_mean'], .5)
        self.assertAlmostEqual(result['r_mean'], .75)
        self.assertAlmostEqual(result['selected_mean'], 2.5)
        self.assertEqual((result['candidate'], result['evaluation_scope']),
                         ('slate', 'pilot'))
        single = goal_slate.summary(rows[:1], candidate='slate',
                                    evaluation_scope='pilot',
                                    protocol_digest='d' * 64)
        self.assertEqual(single['sd'], 0.0)
        with self.assertRaises(ValueError):
            goal_slate.summary([], candidate='slate',
                               evaluation_scope='pilot',
                               protocol_digest='d' * 64)

    def test_parse_seeds_matches_fixed_protocol_only(self):
        self.assertEqual(goal_slate.parse_seeds('full'), tuple(protocol.SEEDS))
        self.assertEqual(goal_slate.parse_seeds('43,42'), (42, 43))
        for value in ('', '41', '42,62', 'a', '42,,43'):
            with self.assertRaises(ValueError):
                goal_slate.parse_seeds(value)

    def test_parse_episode_sizes(self):
        self.assertEqual(goal_slate.parse_episode_sizes('298,596'), (298, 596))
        self.assertEqual(goal_slate.parse_episode_sizes('8'), (8,))
        for value in ('', '0', '8,a', '8,0'):
            with self.assertRaises(ValueError):
                goal_slate.parse_episode_sizes(value)

    def test_refuses_existing_receipt(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'receipt.json'
            self.assertEqual(goal_slate.ensure_fresh_out(path), path)
            path.write_text('{}', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                goal_slate.ensure_fresh_out(path)


if __name__ == '__main__':
    unittest.main()
