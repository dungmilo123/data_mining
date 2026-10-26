from copy import deepcopy
import unittest

from reading_priority.representation_inclusion.references import (
    ReferenceError, replay_unit, verify_references)


class RepresentationReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.accepted, cls.units, cls.receipt = verify_references()

    def test_complete_read_only_bridge(self):
        self.assertTrue(self.receipt['passed'])
        self.assertEqual(len(self.receipt['units']), 40)
        self.assertEqual(len(self.receipt['bge']['ids']), 2196)
        self.assertTrue(all(u['n_selected'] == 209 for u in self.receipt['units']))
        self.assertEqual(self.receipt['submission_replay']['csv_sha256'],
                         '85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec')
        self.assertEqual(self.receipt['model_fits'], 0)
        self.assertEqual(self.receipt['encodes'], 0)

    def test_outer_selection_mutation_fails(self):
        from reading_priority.inclusion_head.io import read_json
        from reading_priority.inclusion_head.replay import INCUMBENT_RUN
        row = read_json(INCUMBENT_RUN / 'development/results.json')[
            'candidates']['semantic-krr-bge'][0]
        changed = deepcopy(row)
        changed['selection']['selected_ids'].reverse()
        with self.assertRaisesRegex(ReferenceError, 'outer'):
            replay_unit(self.units[row['outer_id']], changed)


if __name__ == '__main__':
    unittest.main()
