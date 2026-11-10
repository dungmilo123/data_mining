"""Goal protocol and policy invariants."""
import tempfile
import unittest
from pathlib import Path

from reading_priority.goal import policy, protocol


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = protocol.load_training()
        cls.splits = protocol.build_splits(cls.dataset, seeds=(42, 43))

    def test_quotas_groups_and_coverage(self):
        report = protocol.verify_splits(self.dataset, self.splits)
        self.assertEqual([entry['size'] for entry in report], [298, 298])
        for entry in report:
            self.assertEqual(entry['quotas'], {'cav': 109, 'lics': 94, 'kr': 76, 'lpnmr': 19})

    def test_disjoint_and_complete(self):
        all_ids = {p.id for p in self.dataset.papers}
        for split in self.splits:
            self.assertEqual(len(split.fit), len(all_ids) - 298)
            self.assertEqual(set(split.fit) | set(split.evaluate), all_ids)
            self.assertFalse(set(split.fit) & set(split.evaluate))

    def test_groups_are_not_split(self):
        from reading_priority import splits as split_module
        groups = split_module.title_groups(self.dataset.papers)
        owner = {p.id: key for key, group in groups.items() for p in group}
        for split in self.splits:
            self.assertFalse({owner[i] for i in split.evaluate} & {owner[i] for i in split.fit})

    def test_manifest_roundtrip_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'splits.json'
            protocol.save_manifest(self.splits, path)
            loaded = protocol.load_manifest(self.dataset, path)
            self.assertEqual(protocol.manifest_digest(loaded), protocol.manifest_digest(self.splits))
            payload = path.read_text(encoding='utf-8')
            path.write_text(payload.replace('"seed": 42', '"seed": 99', 1), encoding='utf-8')
            with self.assertRaises(ValueError):
                protocol.load_manifest(self.dataset, path)

    def test_deterministic_rebuild(self):
        again = protocol.build_splits(self.dataset, seeds=(42, 43))
        self.assertEqual(protocol.manifest_digest(again), protocol.manifest_digest(self.splits))

    def test_shift_splits_match_test_venue_year_mix(self):
        quotas = protocol.shift_quotas()
        self.assertEqual(sum(quotas.values()), 298)
        for venue, total in protocol.QUOTAS.items():
            self.assertEqual(sum(n for cell, n in quotas.items()
                                 if cell.split('|')[0] == venue), total)
        built = protocol.build_splits(self.dataset, seeds=(100,), protocol_name='shift')
        protocol.verify_splits(self.dataset, built, 'shift')  # raises on cell mismatch
        with self.assertRaises(ValueError):
            protocol.verify_splits(self.dataset, self.splits, 'shift')


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.ids = [str(i) for i in range(10)]
        self.gain = {i: (int(i) % 5) / 4 for i in self.ids}
        self.prob = {i: (int(i) % 3) / 2 for i in self.ids}

    def test_selection_count_and_unique_positives(self):
        chosen = policy.Policy(blend=0.75, fraction=0.70)
        priorities = policy.apply(self.ids, self.gain, self.prob, chosen)
        stats = policy.validate(priorities)
        self.assertEqual(stats['selected'], 7)
        self.assertEqual(stats['rows'], 10)
        self.assertEqual(set(priorities), set(self.ids))

    def test_order_by_gain_descending(self):
        chosen = policy.Policy(blend=1.0, fraction=1.0)
        priorities = policy.apply(self.ids, self.gain, self.prob, chosen)
        by_priority = sorted(priorities, key=lambda i: -priorities[i])
        gains = [self.gain[i] for i in by_priority]
        self.assertEqual(gains, sorted(gains, reverse=True))
        self.assertEqual(priorities[by_priority[0]], float(len(self.ids)))

    def test_blend_changes_mask(self):
        strict = policy.apply(self.ids, self.gain, self.prob, policy.Policy(blend=1.0, fraction=0.5))
        probable = policy.apply(self.ids, self.gain, self.prob, policy.Policy(blend=0.0, fraction=0.5))
        self.assertNotEqual(strict, probable)

    def test_invalid_policy_rejected(self):
        with self.assertRaises(ValueError):
            policy.Policy(blend=1.5)
        with self.assertRaises(ValueError):
            policy.Policy(fraction=0.0)
        with self.assertRaises(ValueError):
            policy.Policy(order='prob')


if __name__ == '__main__':
    unittest.main()
