import copy
import json
import unittest
from reading_priority.data import Dataset, INPUTS, ROOT, Paper, load_papers, sha256
from reading_priority.baselines import (POLICIES, descriptive, evaluate_partition, fit_venue,
                                       predict, run_baselines)
from reading_priority.splits import generate_manifest


class BaselineTests(unittest.TestCase):
    def fixture(self):
        ps = tuple(Paper(i, i, v, 2020, '', '') for i, v in [('001', 'kr'), ('1', 'kr'),
                    ('999', 'cav'), ('1000', 'cav'), ('u', 'unseen')])
        return ps

    def test_lexical_random_order_and_replay(self):
        ps = self.fixture()
        self.assertEqual([i for i, p in predict(ps, 'recommend-all')], ['001', '1', '1000', '999', 'u'])
        for policy in ['recommend-all', 'random']:
            result = predict(ps, policy, seed=12)
            self.assertEqual(result, predict(ps[::-1], policy, seed=12))
            self.assertEqual({p for i, p in result}, set(range(1, len(ps)+1)))
        self.assertNotEqual(predict(ps, 'random', 1), predict(ps, 'random', 2))
        with self.assertRaises(ValueError):
            predict(ps, 'oracle')

    def test_train_means_ties_and_fallback(self):
        ps = self.fixture()
        stats = fit_venue(ps[:4], {'001': 5, '1': 3, '999': 1, '1000': 3})
        self.assertEqual(stats.means, {'kr': 4, 'cav': 2})
        self.assertEqual(stats.global_mean, 3)
        result = predict(ps, 'venue-mean', stats=stats)
        self.assertEqual([i for i, p in result], ['001', '1', 'u', '1000', '999'])
        self.assertEqual(result, predict(ps[::-1], 'venue-mean', stats=stats))
        with self.assertRaisesRegex(ValueError, 'training label subset'):
            fit_venue(ps[:2], {'001': 5, '1': 3, 'heldout': 5})

    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT/'experiments/foundation.json').read_text())
        cls.data = load_papers(INPUTS['train.csv'], True)
        cls.manifest = generate_manifest(cls.data.papers, cls.config,
                                        {k: sha256(v) for k, v in INPUTS.items()},
                                        sha256(ROOT/'experiments/foundation.json'))

    def test_label_boundary_final_and_validation(self):
        part = self.manifest['partitions'][1]
        first = evaluate_partition(part, self.data, 200000)
        altered = Dataset(self.data.papers, dict(self.data.labels))
        for identity in part['validation_ids']:
            altered.labels[identity] = 6-altered.labels[identity]
        second = evaluate_partition(part, altered, 200000)
        self.assertEqual(first['venue_statistics'], second['venue_statistics'])
        for a, b in zip(first['policies'], second['policies']):
            self.assertEqual(a['priorities'], b['priorities'])
        altered = Dataset(self.data.papers, dict(self.data.labels))
        final = self.manifest['partitions'][0]
        for identity in final['validation_ids']:
            altered.labels[identity] = None  # proves these labels are never accessed
        original = run_baselines(self.data, self.manifest, self.config)
        self.assertEqual(original, run_baselines(altered, self.manifest, self.config))
        for split in original['per_split']:
            for policy in split['policies']:
                ids = {e['id'] for e in policy['false_inclusion_examples']}
                self.assertFalse(ids & set(final['validation_ids']))
        with self.assertRaisesRegex(ValueError, 'reserved-final'):
            evaluate_partition(final, self.data, 200000)
        with self.assertRaisesRegex(ValueError, 'forbidden'):
            run_baselines(self.data, {'partitions': [final]}, self.config)
        broken = copy.deepcopy(self.manifest)
        broken['partitions'][1]['train_ids'].append(final['validation_ids'][0])
        with self.assertRaisesRegex(ValueError, 'reserved-final'):
            run_baselines(self.data, broken, self.config)

    def test_shared_partitions_reports_and_determinism(self):
        result = run_baselines(self.data, self.manifest, self.config)
        self.assertEqual(result, run_baselines(self.data, self.manifest, self.config))
        self.assertEqual(len(result['per_split']), 10)
        self.assertEqual(len(result['overlaps']), 45)
        self.assertEqual(result['overlaps'], self.manifest['overlaps'])
        for s in result['per_split']:
            self.assertEqual(s['n_training'], 1898)
            self.assertEqual(s['n_validation'], 298)
            ids = []
            for p in s['policies']:
                ids.append({i for i, priority in p['priorities']})
                self.assertEqual(p['metrics']['r'], 1)
                self.assertEqual(p['metrics']['n_selected'], 298)
                self.assertEqual(p['metrics']['selection_fraction'], 1)
                self.assertEqual(p['n_false_exclusions'], 0)
                self.assertEqual(p['false_exclusion_examples'], [])
                self.assertTrue(p['false_inclusion_examples'])
                self.assertTrue(all(e['label'] == 1 for e in p['false_inclusion_examples']))
            self.assertEqual(ids[0], ids[1])
            self.assertEqual(ids[0], ids[2])
        self.assertEqual(descriptive([1, 2, 3]), {'mean': 2, 'sample_sd': 1.0, 'min': 1, 'max': 3})
        for role, policies in result['summaries'].items():
            for policy, fields in policies.items():
                values = [next(p['metrics']['q'] for p in s['policies'] if p['policy'] == policy)
                          for s in result['per_split'] if s['role'] == role]
                self.assertEqual(fields['q'], descriptive(values))
                differences = result['paired_differences_vs_recommend_all'][role][policy]['per_split']
                for delta in differences:
                    split = next(s for s in result['per_split'] if s['split_id'] == delta['split_id'])
                    metrics = next(p['metrics'] for p in split['policies'] if p['policy'] == policy)
                    for field in ['q', 'r', 'score', 'n_selected', 'selection_fraction', 'n_worthwhile_recovered']:
                        self.assertEqual(delta[field], metrics[field]-split['policies'][0]['metrics'][field])

    def test_unseen_fallback_is_recorded(self):
        ps = self.fixture()
        data = Dataset(ps, {p.id: 3 for p in ps})
        part = {'id': 'example', 'role': 'development-general', 'seed': 0,
                'train_ids': ['001', '1'], 'validation_ids': ['u']}
        report = evaluate_partition(part, data, 1)
        self.assertEqual(report['unseen_venue_fallback_ids'], ['u'])
