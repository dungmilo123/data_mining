import unittest

from reading_priority.data import Paper
from reading_priority.splits import Infeasible, SearchExhausted
from reading_priority.validation_reliability.partitions import assign_with_merges, matching_band, weighted_assign
from reading_priority.validation_reliability.config import defaults


class ReliabilityPartitionTests(unittest.TestCase):
    def test_full_298_geometry_and_all_twelve_nonzero_strata(self):
        from collections import Counter
        from reading_priority.validation_reliability.shift import year_bucket
        settings = defaults()['partitions']
        papers = []
        targets = {}
        for venue, counts in settings['year_targets'].items():
            for bucket, target in enumerate(counts):
                targets[(venue, bucket)] = target
                for index in range(target + 4):
                    identity = f'{venue}-{bucket}-{index}'
                    papers.append(Paper(identity, f'Unique {identity}', venue,
                                        [2017, 2020, 2024][bucket], '', ''))
        train, validation, _ = weighted_assign(papers, targets, {p.id: 1. for p in papers}, 20261101)
        selected = [p for p in papers if p.id in validation]
        self.assertEqual(len(validation), 298)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(len(train) + len(validation), len(papers))
        achieved = Counter((p.venue, year_bucket(p.year)) for p in selected)
        for stratum, target in targets.items():
            self.assertEqual(achieved[stratum], target)

    def test_joint_venue_year_group_exact_counts_and_reordered_replay(self):
        papers = [Paper('a', 'Joint title', 'cav', 2018, '', ''),
                  Paper('b', 'Joint title!', 'kr', 2020, '', ''),
                  Paper('c', 'Singleton one', 'cav', 2018, '', ''),
                  Paper('d', 'Singleton two', 'kr', 2020, '', '')]
        targets = {('cav', 0): 1, ('kr', 1): 1}
        weights = {p.id: 1.0 for p in papers}
        left = weighted_assign(papers, targets, weights, 20261101)
        right = weighted_assign(papers[::-1], targets, weights, 20261101)
        self.assertEqual(left, right)
        self.assertEqual(len(left[1]), 2)
        self.assertEqual(('a' in left[1]), ('b' in left[1]))

    def test_proven_infeasibility_is_distinct_from_search_exhaustion(self):
        papers = [Paper('a', 'Same title', 'cav', 2018, '', ''),
                  Paper('b', 'Same title!', 'cav', 2018, '', '')]
        weights = {'a': 1., 'b': 1.}
        with self.assertRaises(Infeasible):
            weighted_assign(papers, {('cav', 0): 1}, weights, 1)
        with self.assertRaises(SearchExhausted):
            weighted_assign(papers, {('cav', 0): 2}, weights, 1, search_budget=1)

    def test_predeclared_merge_can_recover_year_capacity_not_venue_capacity(self):
        papers = [Paper('a', 'First paper', 'cav', 2020, '', '')]
        settings = {'year_targets': {'cav': [1, 0, 0]}, 'search_budget': 100}
        train, validation, proof = assign_with_merges(papers, settings, {'a': 1.}, 12)
        self.assertEqual(validation, ['a'])
        self.assertEqual(proof['merge_level'], 1)
        settings['year_targets'] = {'kr': [1, 0, 0]}
        with self.assertRaisesRegex(Infeasible, 'without relaxing'):
            assign_with_merges(papers, settings, {'a': 1.}, 12)

    def test_search_exhaustion_does_not_trigger_merge_or_seed_retry(self):
        papers = [Paper('a', 'Same', 'cav', 2018, '', ''), Paper('b', 'Same!', 'cav', 2018, '', '')]
        with self.assertRaises(SearchExhausted):
            assign_with_merges(papers, {'year_targets': {'cav': [2, 0, 0]}, 'search_budget': 1},
                               {'a': 1., 'b': 1.}, 20261101)

    def test_matching_bands_exact_boundaries(self):
        self.assertEqual([matching_band(x) for x in (.59, .60, .6999, .70)],
                         ['strong', 'moderate', 'moderate', 'limited'])


if __name__ == '__main__':
    unittest.main()
