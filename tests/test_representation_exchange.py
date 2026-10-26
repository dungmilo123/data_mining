from copy import deepcopy
import unittest

from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.exchange import (
    request, runtime_receipt, validate_request, validate_result)
from reading_priority.representation_inclusion.protocol import seal
from reading_priority.splits import fingerprint


class ExchangeTests(unittest.TestCase):
    def manifest(self):
        return request('probe', 'B', [], phase='development', population_identity='none',
                       plan_identity='test', dependencies={'lock': 'pinned'})

    def test_result_integrity_includes_request_inputs_runtime_and_dependencies(self):
        original = self.manifest()
        result = seal({'passed': True, 'candidate': 'B',
                       'request_identity': original['identity'], 'ids': [],
                       'input_sha256': fingerprint([]),
                       'dependencies': original['dependencies'], 'runtime': runtime_receipt()})
        self.assertEqual(validate_result(result, original), result)
        for key, value in [('request_identity', 'wrong'), ('candidate', 'C'),
                           ('dependencies', {'lock': 'changed'}), ('ids', ['changed'])]:
            changed = {k: v for k, v in result.items() if k != 'identity'}
            changed[key] = value
            with self.assertRaises(RepresentationError):
                validate_result(seal(changed), original)

    def test_request_seal_rejects_mutation_and_metadata(self):
        original = self.manifest()
        changed = deepcopy(original)
        changed['registry']['adapter']['revision'] = 'main'
        with self.assertRaises(RepresentationError):
            validate_request(changed)
        changed = {k: v for k, v in original.items() if k != 'identity'}
        changed['labels'] = [1]
        with self.assertRaises(RepresentationError):
            validate_request(seal(changed))


if __name__ == '__main__':
    unittest.main()
