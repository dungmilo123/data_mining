"""Author overlap must not identify different people by their shared first name."""
import unittest

import numpy as np

from reading_priority.goal import runner


class PersonKernelTests(unittest.TestCase):
    def test_full_name_identity_and_unseen_person_boundaries(self):
        bundle = runner.Bundle(
            ids=['a', 'b', 'c', 'd'], labels={}, titles={}, venue={}, year={},
            authors={'a': 'John Smith', 'b': 'John Lee', 'c': 'John Chan',
                     'd': ' JOHN    SMITH '}, train_ids=['a', 'b'])
        fit, held_out = runner._sim(runner.Block('author-person'), bundle,
                                    ['a', 'b'], ['c', 'd'])
        np.testing.assert_array_equal(fit, np.eye(2))
        np.testing.assert_array_equal(held_out, [[0., 0.], [1., 0.]])


if __name__ == '__main__':
    unittest.main()
