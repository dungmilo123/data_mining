import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reading_priority.classical import (ClassicalError, DevelopmentLabels,
                                        FinalLabelAccessError, Context,
                                        PredictionCache, _expected_fits_simple,
                                        _tune_family, check_manifest,
                                        inner_seed, load_context, load_inner_manifest,
                                        load_config, prepare_protocol, random_seed,
                                        validate_classical_config,
                                        validate_inner_manifest,
                                        validate_manifest_partitions)
from reading_priority.models import Prediction
from reading_priority.selection import apply_policy
from reading_priority.splits import SearchExhausted, generate_manifest, replay_manifest, title_groups
from reading_priority.data import ROOT, load_papers, sha256, INPUTS


class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/classical.json')

    def test_15_families_and_fixed_grids(self):
        self.assertEqual(len(('binary-logistic', 'gain-ridge', 'multiclass-logistic'))
                         * len(('word', 'char', 'word-char', 'metadata', 'char-metadata')), 15)
        self.assertEqual(self.config['grids']['logistic_c'], [0.1, 1, 10])
        self.assertEqual(self.config['grids']['ridge_alpha'], [1, 10, 100])
        self.assertEqual(len(self.config['grids']['keep_fractions']), 11)
        self.assertEqual(len(self.config['grids']['blend_alphas']), 5)
        self.assertEqual(len(self.config['grids']['thresholds']), 21)
        self.assertEqual(self.config['outer_order'][:5],
                         [f'development-matched-{i}' for i in range(5)])
        self.assertEqual(self.config['outer_order'][5:],
                         [f'development-general-{i}' for i in range(100, 105)])
        self.assertEqual(inner_seed(self.config, 0, 0), 300000)
        self.assertEqual(inner_seed(self.config, 9, 2), 300902)
        self.assertEqual(random_seed(self.config, 0, 0), 400000)
        self.assertEqual(random_seed(self.config, 9, 9), 400909)

    def test_unsupported_and_invalid_config_rejected(self):
        def broken(mutator):
            value = copy.deepcopy(self.config)
            mutator(value)
            with self.assertRaises(ClassicalError):
                validate_classical_config(value)
        broken(lambda c: c['features'].__setitem__('extra', c['features']['word']))
        broken(lambda c: c['features']['char'].__setitem__('ngram_range', [2, 4]))
        broken(lambda c: c['models']['binary-logistic'].__setitem__('task', 'clustering'))
        broken(lambda c: c['policies']['top-blend'].append('binary-logistic'))
        broken(lambda c: c['grids'].__setitem__('logistic_c', [1, 10]))
        broken(lambda c: c['grids']['keep_fractions'].__setitem__(0, '0.499'))
        broken(lambda c: c['inner'].__setitem__('seed_base', 300001))
        broken(lambda c: c['random'].__setitem__('count', 9))
        broken(lambda c: c['threads'].__setitem__('numeric', True))
        broken(lambda c: c['tie'].__setitem__('absolute_tolerance', 1e-10))
        broken(lambda c: c['outer_order'].append('development-general-105'))
        broken(lambda c: c['estimators']['logistic'].__setitem__('l1_ratio', 0.5))
        broken(lambda c: c['estimators']['ridge'].__setitem__('solver', 'svd'))

    def test_expected_fit_counts(self):
        counts = _expected_fits_simple(self.config)
        self.assertEqual(counts['model_inner'], 1350)
        self.assertEqual(counts['model_outer'], 150)
        self.assertEqual(counts['model_inner'] + counts['model_outer'], 1500)
        self.assertEqual(counts['feature_inner'], 450)
        self.assertEqual(counts['feature_outer'], 150)
        self.assertEqual(counts['ablation_model'], 60)
        self.assertEqual(counts['ablation_feature'], 60)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/classical.json')
        cls.context = load_context('experiments/classical.json')
        cls.inner = prepare_protocol(cls.context)

    def test_30_shared_partitions_with_exact_sizes(self):
        self.assertEqual(len(self.inner['partitions']), 30)
        self.assertTrue(self.inner['checks']['full_complements'])
        self.assertTrue(self.inner['checks']['groups_intact'])
        self.assertTrue(self.inner['checks']['zero_final_overlap'])
        self.assertTrue(self.inner['checks']['zero_parent_outer_report_overlap'])
        self.assertEqual(self.inner['checks']['validation_sizes'], [298])
        self.assertEqual(self.inner['checks']['training_sizes'], [1600])
        for partition in self.inner['partitions']:
            self.assertEqual(partition['n_validation'], 298)
            self.assertEqual(partition['n_training'], 1600)
            self.assertTrue(set(partition['train_ids']) | set(partition['validation_ids']))
            self.assertFalse(set(partition['train_ids']) & set(partition['validation_ids']))
            self.assertFalse(set(partition['validation_ids']) & set(self.context.reserved))
            outer = next(item for item in self.context.manifest['partitions']
                         if item['id'] == partition['parent_outer_id'])
            self.assertFalse(set(partition['validation_ids'])
                             & set(outer['validation_ids']))
            if partition['parent_role'] == 'development-matched':
                self.assertEqual(partition['quotas'],
                                 self.config['inner']['quotas']['development-matched'])
                self.assertEqual(partition['retained_iclp_training_rows'], 456)
            else:
                self.assertIsNone(partition['quotas'])

    def test_metadata_permutation_replays_identically(self):
        permuted = tuple(reversed(self.context.papers))
        context = load_context('experiments/classical.json', papers_override=permuted,
                               labels_override=load_papers(INPUTS['train.csv'], True).labels)
        self.assertEqual(prepare_protocol(context), self.inner)

    def test_inner_manifest_load_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'inner.json'
            path.write_text(json.dumps(self.inner))
            document, checksum = load_inner_manifest(path, self.context)
            self.assertEqual(document, self.inner)
            self.assertEqual(checksum, sha256(path))
            tampered = copy.deepcopy(self.inner)
            tampered['partitions'][0]['validation_ids'] = list(
                reversed(tampered['partitions'][0]['validation_ids']))
            path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ClassicalError, 'replay'):
                load_inner_manifest(path, self.context)

    def test_manifest_role_and_overlap_rejection(self):
        manifest = copy.deepcopy(self.context.manifest)
        original = copy.deepcopy(manifest)
        reserved = next(item for item in manifest['partitions']
                        if item['role'] == 'reserved-final')
        development = next(item for item in manifest['partitions']
                           if item['role'] != 'reserved-final')
        development['validation_ids'][0] = reserved['validation_ids'][0]
        with self.assertRaises(ClassicalError):
            validate_manifest_partitions(manifest, self.context.papers,
                                         self.context.foundation_config,
                                         self.config)
        self.assertEqual(original, self.context.manifest)
        unknown = copy.deepcopy(self.context.manifest)
        unknown['partitions'][1]['role'] = 'unknown-role'
        with self.assertRaises(ClassicalError):
            check_manifest(unknown, self.context.foundation_config, self.config)

    def test_reserved_title_group_overlap_is_rejected(self):
        reserved = next(iter(self.context.reserved))
        reserved_title = next(paper.title for paper in self.context.papers
                              if paper.id == reserved)
        development = next(item for item in self.context.manifest['partitions']
                           if item['role'] != 'reserved-final')
        target = next(identity for identity in development['validation_ids']
                      if identity not in self.context.reserved)
        from dataclasses import replace
        modified = tuple(replace(paper, title=reserved_title) if paper.id == target else paper
                         for paper in self.context.papers)
        with self.assertRaisesRegex(ClassicalError, 'title group'):
            validate_manifest_partitions(self.context.manifest, modified,
                                         self.context.foundation_config, self.config)

    def test_changed_source_and_configuration_fingerprints_reject_replay(self):
        config = copy.deepcopy(self.context.foundation_config)
        config['quotas']['cav'] = 108
        config['quotas']['lics'] = 95
        with self.assertRaisesRegex(ValueError, 'replay'):
            replay_manifest(self.context.manifest, self.context.papers, config,
                            {name: sha256(path) for name, path in INPUTS.items()},
                            self.context.foundation_config_checksum)

    def test_search_exhaustion_is_not_silently_recovered(self):
        with patch('reading_priority.classical.assign',
                   side_effect=SearchExhausted('search_exhausted: budget=1')):
            with self.assertRaisesRegex(ClassicalError, 'search_exhausted'):
                prepare_protocol(self.context)

    def test_final_label_guard(self):
        class Raising(dict):
            def __getitem__(self, identity):
                if identity in reserved:
                    raise AssertionError('reserved label was read')
                return super().__getitem__(identity)

        reserved = set(list(self.context.reserved)[:3])
        labels = load_papers(INPUTS['train.csv'], True).labels
        guard = DevelopmentLabels.from_mapping(Raising(labels), reserved)
        for identity in reserved:
            with self.assertRaises(FinalLabelAccessError):
                guard.labels_for([identity])
        identity = next(iter(guard._labels))
        self.assertIn(identity, guard)
        self.assertEqual(guard.labels_for([identity]), {identity: labels[identity]})


class TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config('experiments/classical.json')

    def entries(self, ids, values, label_guard):
        entries = []
        for index in range(3):
            fits = {}
            for hyperparameter in self.config['grids']['logistic_c']:
                key = f'{hyperparameter:g}'
                p_positive = {identity: values[identity] for identity in ids}
                expected_gain = {identity: values[identity] for identity in ids}
                prediction = Prediction(ids=tuple(ids), p_positive=tuple(p_positive[i] for i in ids),
                                        expected_gain=tuple(expected_gain[i] for i in ids),
                                        class_probabilities=None, info={})
                fits[key] = prediction.payload()
            entries.append({'index': index, 'seed': index, 'train_ids': list(ids),
                            'validation_ids': list(ids), 'fits': fits})
        return entries

    def test_tie_prefers_all_and_policy_change_does_not_fit(self):
        ids = [str(index) for index in range(5)]
        labels = {identity: 1 for identity in ids}
        guard = DevelopmentLabels(labels, frozenset())
        entries = self.entries(ids, {identity: 0.5 for identity in ids}, guard)
        with patch('reading_priority.models.fit_predict',
                   side_effect=AssertionError('tuning must not fit')):
            surface, chosen, policy_rows = _tune_family(
                self.config, 'multiclass-logistic', entries, guard)
        self.assertEqual(chosen['policy_family'], 'all')
        self.assertEqual(set(policy_rows), {'all', 'top-gain', 'top-probability',
                                            'top-blend', 'probability-threshold'})
        self.assertIn('0.1', surface)

    def test_canonical_score_chooses_policy(self):
        ids = [str(index) for index in range(10)]
        labels = {identity: (5 if int(identity) < 4 else 1) for identity in ids}
        values = {identity: (0.9 if int(identity) < 4 else 0.1) for identity in ids}
        guard = DevelopmentLabels(labels, frozenset())
        entries = self.entries(ids, values, guard)
        surface, chosen, policy_rows = _tune_family(
            self.config, 'multiclass-logistic', entries, guard)
        self.assertNotEqual(chosen['policy_family'], 'all')
        self.assertIn(chosen['policy_family'], policy_rows)
        self.assertGreater(chosen['mean_score'], 0)

    def test_auxiliary_metrics_do_not_choose(self):
        from reading_priority.classical import _choose
        candidate_a = {'policy_family': 'top-gain', 'mean_score': 0.40,
                       'mean_selection_fraction': 0.7, 'config_id': 'a',
                       'auc': 0.99, 'mae': 0.01}
        candidate_b = {'policy_family': 'top-gain', 'mean_score': 0.50,
                       'mean_selection_fraction': 0.7, 'config_id': 'b',
                       'auc': 0.50, 'mae': 0.30}
        self.assertEqual(_choose([candidate_a, candidate_b], 1e-12)['config_id'], 'b')


class CacheTests(unittest.TestCase):
    def test_cache_fingerprint_is_strict(self):
        config, _ = load_config('experiments/classical.json')
        with tempfile.TemporaryDirectory() as tmp:
            cache = PredictionCache(Path(tmp), config, 'a' * 64, 'b' * 64, 'c' * 64,
                                    {'train': 'd' * 64}, 'e' * 64, 'f' * 64)
            path = Path(tmp) / 'doc.json.gz'
            document = {'schema_version': config['output_schema']['prediction_cache_version'],
                        'key': 'expected', 'value': 1}
            cache.save(path, document)
            self.assertEqual(cache.load(path, 'expected')['value'], 1)
            with self.assertRaisesRegex(ClassicalError, 'fingerprint mismatch'):
                cache.load(path, 'different')


class SyntheticNestedRunTests(unittest.TestCase):
    def test_bounded_nested_run_and_cache_replay(self):
        from reading_priority.classical import Context, run_nested
        from reading_priority.data import Paper
        from reading_priority.splits import NORMALIZATION

        config, _ = load_config('experiments/classical.json')
        config = copy.deepcopy(config)
        config['outer_order'] = ['development-general-synthetic']
        config['inner'] = {'count': 2, 'size': 5, 'seed_base': 300000, 'seed_step': 100,
                           'quotas': {'development-matched': None,
                                      'development-general': None}}
        papers = tuple(Paper(str(index), f'Learning paper alpha beta number {index}',
                             ['kr', 'cav', 'lics'][index % 3], 2000 + index, '', '')
                       for index in range(20))
        labels = {paper.id: 1 + (index % 5) for index, paper in enumerate(papers)}
        train_ids = [paper.id for paper in papers[:15]]
        validation_ids = [paper.id for paper in papers[15:]]
        outer = {'id': 'development-general-synthetic', 'role': 'development-general',
                 'seed': 100, 'train_ids': train_ids, 'validation_ids': validation_ids}
        metrics = {'q': 0.4, 'r': 0.8, 'score': 0.5, 'n_selected': 5,
                   'selection_fraction': 1.0, 'n_worthwhile_recovered': 4}
        context = Context(
            config=config, config_checksum='a' * 64,
            foundation_config={}, foundation_config_checksum='b' * 64,
            manifest={'partitions': [outer]}, manifest_checksum='c' * 64,
            baselines={'results': {'per_split': [{
                'split_id': 'development-general-synthetic',
                'policies': [{'policy': 'venue-mean', 'metrics': metrics}]}]}},
            baselines_checksum='d' * 64, papers=papers,
            guard=DevelopmentLabels(labels, frozenset()), reserved=frozenset())
        document = prepare_protocol(context)
        with tempfile.TemporaryDirectory() as tmp:
            first = run_nested(context, document, cache_directory=Path(tmp),
                               resume=False, progress=None)
            second = run_nested(context, document, cache_directory=Path(tmp),
                                resume=True, progress=None)
            self.assertEqual(len(first['families']), 15)
            self.assertEqual(first['checks']['family_outer_evaluations'], 15)
            self.assertEqual(first['fits']['actual']['model_inner'], 90)
            self.assertEqual(first['fits']['actual']['model_outer'], 15)
            self.assertEqual(first['fits']['actual']['ablation_model'], 6)
            self.assertEqual(second['fits']['actual']['model_inner'], 0)
            self.assertEqual(second['fits']['actual']['ablation_model'], 0)
            def without_fits(value):
                value = copy.deepcopy(value)
                value.pop('provenance', None)
                value.pop('runtime', None)
                value.pop('prediction_cache', None)
                value.pop('fits', None)
                for family in value['families']:
                    for row in family['outer_results']:
                        row.pop('fits', None)
                for ablation in value['ablations']:
                    ablation.pop('fits', None)
                return value
            self.assertEqual(without_fits(first), without_fits(second))


if __name__ == '__main__':
    unittest.main()
