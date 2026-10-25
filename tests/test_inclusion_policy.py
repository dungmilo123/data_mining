import unittest

from reading_priority.inclusion_head.config import InclusionError
from reading_priority.inclusion_head.policy import apply, count


class InclusionPolicyTests(unittest.TestCase):
    def test_exact_ceiling_counts(self):
        self.assertEqual(count([str(index) for index in range(298)]), 209)
        self.assertEqual(count([str(index) for index in range(596)]), 418)
        self.assertEqual(count([]), 0)

    def test_mask_blend_order_and_string_tie_break(self):
        ids = ('999', '1000', '3', '4')
        gain = {'999': 1.0, '1000': 1.0, '3': 0.0, '4': 0.0}
        probability = {'999': 0.0, '1000': 1.0, '3': 1.0, '4': 0.0}
        result = apply(ids, gain, probability)
        self.assertEqual(result['n_selected'], 3)
        # Selection uses the blend; 1000 and 999 tie on gain and break lexically.
        self.assertEqual(result['selected_ids'], ['1000', '999', '3'])
        self.assertEqual(result['priority'], {'999': 2, '1000': 3, '3': 1, '4': 0})
        self.assertEqual(len({value for value in result['priority'].values() if value > 0}), 3)

    def test_monotone_probability_transform_can_change_the_mask(self):
        competitors = tuple(f'p{index}' for index in range(6))
        ids = ('a', 'b', 'c') + competitors
        gain = {'a': 0.5, 'b': 0.465, 'c': 0.0,
                **{identity: 0.6 for identity in competitors}}
        raw = {'a': 0.5, 'b': 0.6, 'c': 0.1,
               **{identity: 0.6 for identity in competitors}}
        calibrated = {identity: value ** 2 for identity, value in raw.items()}
        first = apply(ids, gain, raw)
        second = apply(ids, gain, calibrated)
        self.assertNotEqual(first['selected_ids'], second['selected_ids'])
        self.assertEqual(first['n_selected'], second['n_selected'])

    def test_invalid_probability_and_ids(self):
        with self.assertRaises(InclusionError):
            apply(['a', 'a'], [0.5, 0.5], [0.5, 0.5])
        with self.assertRaises(InclusionError):
            apply(['a', 'b'], [0.5, 0.5], [0.5, 1.1])
        with self.assertRaises(InclusionError):
            apply(['a', 'b'], [0.5, 0.5], [0.5, float('nan')])
        with self.assertRaises(InclusionError):
            apply(['a', 'b'], [0.5], [0.5, 0.5])


if __name__ == '__main__':
    unittest.main()
