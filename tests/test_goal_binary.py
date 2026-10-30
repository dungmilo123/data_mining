"""Leakage and selection boundaries for the binary-inclusion challenger."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from reading_priority.goal import binary_encoder, finetune, policy, protocol


class BinaryEncoderLeakageTests(unittest.TestCase):
    def test_held_out_label_changes_cannot_change_fold_training_identity(self):
        dataset = protocol.load_training()
        split = protocol.ensure_splits(dataset)[0]
        spec = binary_encoder.BinaryEncoder('leakage-check', epochs=1)
        texts = finetune.training_texts(dataset, 'title')
        original = binary_encoder.build_folds(spec, dataset, (split,), texts)[0]
        held_out = set(original.inner_evaluate) | set(original.evaluate)
        changed = dict(dataset.labels)
        for pid in held_out:
            changed[pid] = 1 + changed[pid] % 5
        altered = binary_encoder.build_folds(
            spec, replace(dataset, labels=changed), (split,), texts)[0]
        self.assertEqual(original.digest, altered.digest)
        request = binary_encoder._request_fold(altered)
        self.assertFalse(held_out & set(request['labels']))
        self.assertEqual(set(request['labels']), set(original.fit))
        # A real fit-target change must invalidate this training identity.
        changed[original.fit[0]] = 1 + changed[original.fit[0]] % 5
        altered_fit = binary_encoder.build_folds(
            spec, replace(dataset, labels=changed), (split,), texts)[0]
        self.assertNotEqual(original.digest, altered_fit.digest)

    def test_epoch_choice_ignores_outer_oracle_preferences(self):
        fold = SimpleNamespace(seed=42)
        inner_ids = ['a', 'b', 'c', 'd']
        outer_ids = ['e', 'f']
        def predictions(ids, values):
            return {'ids': ids, 'gain': values, 'prob': values}
        entry = {'epochs': [
            {'epoch': 1,
             'inner': predictions(inner_ids, [1.0, .9, .1, .0]),
             'outer': predictions(outer_ids, [1.0, .0])},
            {'epoch': 2,
             'inner': predictions(inner_ids, [.0, .1, .9, 1.0]),
             'outer': predictions(outer_ids, [.0, 1.0])}]}
        chosen = policy.Policy(fraction=.5)
        truth = {'a': 5, 'b': 5, 'c': 1, 'd': 1, 'e': 5, 'f': 1}
        first, _ = binary_encoder._summarize([fold], [entry], truth, chosen)
        truth.update(e=1, f=5)
        second, _ = binary_encoder._summarize([fold], [entry], truth, chosen)
        self.assertEqual(first['rows'][0]['epoch'], 1)
        self.assertEqual(second['rows'][0]['epoch'], 1)
        self.assertGreater(first['mean'], second['mean'])


if __name__ == '__main__':
    unittest.main()
