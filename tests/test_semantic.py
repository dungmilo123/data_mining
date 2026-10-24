from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from reading_priority.data import ROOT
from reading_priority.semantic import (HEADS, REPRESENTATIONS, SemanticError,
                                       check_reference, control_cells, families,
                                       freeze_classical, load_classical_references,
                                       load_config, load_protocol, protocol_defaults, read_json,
                                       validate_protocol, validate_semantic_config)


class SemanticConfigTests(unittest.TestCase):
    def setUp(self):
        self.config, self.checksum = load_config(ROOT / 'experiments/semantic.json')

    def test_exact_matrix_and_budgets(self):
        self.assertEqual(self.config, protocol_defaults())
        self.assertEqual(set(families(self.config)),
                         {f'{h}/{r}' for h in HEADS for r in REPRESENTATIONS})
        self.assertEqual(len(families(self.config)), 15)
        self.assertEqual(len(set(control_cells(self.config))), 50)
        grids = self.config['grids']
        candidates = (len(grids['ridge']['alpha'])
                      + len(grids['kernel-ridge']['alpha']) * len(grids['kernel-ridge']['gamma'])
                      + len(grids['svr']['C']) * len(grids['svr']['gamma']))
        self.assertEqual(candidates, 11)
        self.assertEqual(5 * 30 * candidates + 150 + 200 + 50, 2050)
        self.assertEqual(self.config['policies']['blend_alphas'], [0.25, 0.5, 0.75])
        self.assertEqual(len(self.config['policies']['keep_fractions']), 11)

    def test_closed_scientific_settings(self):
        mutations = [
            ('version', 2), ('representations', ['mpnet']), ('heads', ['ridge']),
            ('numeric_tolerance', float('nan')), ('authors', True),
        ]
        for key, value in mutations:
            with self.subTest(key=key):
                bad = deepcopy(self.config)
                bad[key] = value
                with self.assertRaises(SemanticError):
                    validate_semantic_config(bad)
        # Exercise every leaf, including booleans masquerading as numeric values.
        def visit(node, path=()):
            if isinstance(node, dict):
                for key, value in node.items():
                    yield from visit(value, path + (key,))
            else:
                yield path, node
        for path, value in visit(self.config):
            if path[0] == 'references' and path[-1] == 'path':
                continue
            with self.subTest(path=path):
                bad = deepcopy(self.config)
                parent = bad
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = not value if isinstance(value, bool) else {'unsupported': True}
                with self.assertRaises(SemanticError):
                    validate_semantic_config(bad)

    def test_reference_location_can_change_identity_cannot(self):
        config = deepcopy(self.config)
        config['references']['classical_config']['path'] = '/tmp/restored/classical.json'
        validate_semantic_config(config)
        config['references']['classical_config']['sha256'] = '0' * 64
        with self.assertRaises(SemanticError):
            validate_semantic_config(config)

    def test_malformed_duplicate_missing_and_nonobject_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            for text in ('{', 'null', '[]', '{"version":1,"version":1}', '{}'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(SemanticError):
                    load_config(path)
            with self.assertRaises(SemanticError):
                load_config(Path(tmp) / 'absent.json')


class SemanticProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, _ = load_config(ROOT / 'experiments/semantic.json')
        cls.context = load_protocol(cls.config)

    def test_saved_protocol_exact_memberships_and_retained_iclp(self):
        from reading_priority.data import sha256
        before = {key: sha256(ROOT / value['path'])
                  for key, value in self.config['references'].items()}
        checks = validate_protocol(self.context, self.config)
        self.assertEqual(checks['outer_count'], 10)
        self.assertEqual(checks['inner_count'], 30)
        self.assertEqual(checks['development_size'], 2196)
        self.assertTrue(all(n > 0 for n in checks['retained_iclp_training_rows'].values()))
        again = load_protocol(self.config)
        self.assertEqual(again.manifest, self.context.manifest)
        self.assertEqual(again.inner, self.context.inner)
        self.assertEqual(before, {key: sha256(ROOT / value['path'])
                                  for key, value in self.config['references'].items()})

    def test_drift_missing_reference_and_unknown_role_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'drift.json'
            path.write_text('{}')
            reference = dict(self.config['references']['inner_manifest'], path=str(path))
            with self.assertRaisesRegex(SemanticError, 'checksum drift'):
                check_reference(reference, 'inner')
            reference['path'] = str(path.parent / 'missing.json')
            with self.assertRaisesRegex(SemanticError, 'missing frozen'):
                check_reference(reference, 'inner')
        manifest = deepcopy(self.context.manifest)
        manifest['partitions'][1]['role'] = 'unknown-role'
        with self.assertRaises(SemanticError):
            validate_protocol(replace(self.context, manifest=manifest), self.config)
        inner = deepcopy(self.context.inner)
        inner['partitions'][0]['train_ids'][0] = next(iter(self.context.reserved))
        with self.assertRaises(SemanticError):
            validate_protocol(replace(self.context, inner=inner), self.config)

    def test_saved_comparator_and_procedure_replay_all_ten_splits(self):
        evidence = load_classical_references(self.config, self.context)
        for key in ('comparator', 'classical_nested_winner'):
            self.assertEqual(len(evidence[key]['outer_results']), 10)
        self.assertEqual(round(evidence['comparator']['means']['development-matched']['score'], 6),
                         0.586131)
        self.assertEqual(round(evidence['classical_nested_winner']['means']['development-matched']['score'], 6),
                         0.575704)
        self.assertIn('selection bias', evidence['comparator']['qualification'])

    def test_corrupt_comparator_membership_priority_choice_and_metric_fail(self):
        results = read_json(ROOT / self.config['references']['classical_results']['path'])
        recommendation = read_json(ROOT / self.config['references']['classical_recommendation']['path'])
        original = next(f for f in results['families'] if f['family_id'] == 'multiclass-logistic/char')
        for mutation in ('ids', 'priority', 'choice', 'metric'):
            bad = dict(results)
            family = deepcopy(original)
            bad['families'] = [family if f is original else f for f in results['families']]
            row = family['outer_results'][0]
            if mutation == 'ids':
                row['predictions']['ids'].reverse()
            elif mutation == 'priority':
                row['primary_priorities'][0][1] += 1
            elif mutation == 'choice':
                row['chosen_policy_id'] = 'all'
            else:
                row['primary_metrics']['score'] += 0.01
            with self.subTest(mutation=mutation), self.assertRaises(SemanticError):
                freeze_classical(bad, recommendation, self.context)

    def test_all_saved_classical_policy_rows_replay_after_semantic_extension(self):
        from reading_priority.metric import evaluate
        from reading_priority.selection import apply_policy
        results = read_json(ROOT / self.config['references']['classical_results']['path'])
        rows, policy_rows = 0, 0
        for family in results['families']:
            for row in family['outer_results']:
                ids = tuple(row['predictions']['ids'])
                utilities = {key: dict(zip(ids, row['predictions'][key]))
                             for key in ('expected_gain', 'p_positive')
                             if row['predictions'][key] is not None}
                truth = self.context.guard.labels_for(ids)
                primary = apply_policy(ids, utilities, family['model_id'],
                                       row['chosen_policy_family'], **row['chosen_params'])
                self.assertEqual([list(p) for p in sorted(primary.priority.items())], row['primary_priorities'])
                self.assertEqual(evaluate(truth.items(), primary.priority.items()).__dict__, row['primary_metrics'])
                for name, policy in row['policy_results'].items():
                    replay = apply_policy(ids, utilities, family['model_id'], name, **policy['params'])
                    self.assertEqual(replay.config_id, policy['config_id'])
                    self.assertEqual(evaluate(truth.items(), replay.priority.items()).__dict__, policy['metrics'])
                    self.assertIsNone(replay.blend_gain_transform)
                    policy_rows += 1
                rows += 1
        self.assertEqual(rows, 150)
        self.assertEqual(policy_rows, 500)


class SemanticInnerTests(unittest.TestCase):
    def test_shared_inner_fits_full_surfaces_and_canonical_choices(self):
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.semantic import fit_inner, tune_inner
        context, store, parts, outer = nested_fixture()
        config = protocol_defaults()
        entries, counts = fit_inner(context, parts, store, config)
        self.assertEqual(counts, {'lexical': 3, 'inclusion': 15, 'gain': 165})
        for part, entry in zip(parts, entries):
            self.assertEqual(entry['train_ids'], part['train_ids'])
            self.assertEqual(entry['validation_ids'], part['validation_ids'])
        # Outer reporting labels cannot be consulted during inner decisions.
        permitted = set(outer['train_ids'])
        from unittest.mock import patch
        original = context.guard.labels_for
        def inner_only(ids):
            self.assertTrue(set(ids) <= permitted)
            return original(ids)
        with patch.object(type(context.guard), 'labels_for', side_effect=inner_only):
            decisions, winner = tune_inner(context, parts, entries, config)
        self.assertEqual(set(decisions), set(families(config)))
        self.assertIn(winner, decisions)
        for family, decision in decisions.items():
            count = 3 if family.startswith('ridge/') else 4
            self.assertEqual(len(decision['surface']), count * 56)
            best = max(row['mean_score'] for row in decision['surface'])
            self.assertLessEqual(abs(decision['choice']['mean_score'] - best), 1e-12)
            self.assertEqual(set(decision['policies']), {'all', 'top-gain', 'top-probability', 'top-blend'})

    def test_deterministic_tie_rule_prefers_all_then_fraction_then_full_id(self):
        from reading_priority.semantic import choose_inner
        rows = [
            {'mean_score': 0.5, 'policy_family': 'top-gain', 'mean_selection_fraction': 0.9, 'config_id': 'b'},
            {'mean_score': 0.5, 'policy_family': 'top-gain', 'mean_selection_fraction': 0.9, 'config_id': 'a'},
        ]
        self.assertEqual(choose_inner(rows)['config_id'], 'a')
        rows.append({'mean_score': 0.5-1e-13, 'policy_family': 'all',
                     'mean_selection_fraction': 1.0, 'config_id': 'z'})
        self.assertEqual(choose_inner(rows)['config_id'], 'z')

    def test_outer_label_perturbation_preserves_frozen_choices_predictions_masks_priorities(self):
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.classical import DevelopmentLabels
        from reading_priority.semantic import run_outer
        context, store, parts, outer = nested_fixture()
        config = protocol_defaults()
        from unittest.mock import patch
        frozen = []
        original = context.guard.labels_for
        def guarded(ids):
            if set(ids) & set(outer['validation_ids']):
                self.assertTrue(frozen, 'outer labels requested before freezing choices')
            return original(ids)
        with patch.object(type(context.guard), 'labels_for', side_effect=guarded):
            first = run_outer(context, outer, parts, store, config, on_choices=frozen.append)
        modified = deepcopy(context)
        labels = dict(context.guard._labels)
        for identity in outer['validation_ids']:
            labels[identity] = 1
        modified.guard = DevelopmentLabels.from_mapping(labels, context.reserved)
        second = run_outer(modified, outer, parts, store, config)
        self.assertEqual(first['frozen_choices_fingerprint'], second['frozen_choices_fingerprint'])
        self.assertEqual(first['fits']['outer'], {'lexical': 1, 'inclusion': 5, 'gain': 15})
        for family, left in first['families'].items():
            right = second['families'][family]
            for field in ('choice', 'predictions', 'primary_priorities', 'selected_ids', 'tuning'):
                self.assertEqual(left[field], right[field])
            self.assertEqual(right['primary_metrics']['score'], 0)
        self.assertTrue(any(row['primary_metrics']['score'] > 0 for row in first['families'].values()))

    def test_reserved_label_mapping_raises_but_permitted_full_outer_run_completes(self):
        from collections.abc import Mapping
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.classical import DevelopmentLabels
        from reading_priority.semantic import run_outer
        context, store, parts, outer = nested_fixture()
        original = dict(context.guard._labels)
        reserved = next(iter(context.reserved))
        class RaisingMapping(Mapping):
            def __iter__(self):
                return iter([*original, reserved])
            def __len__(self):
                return len(original) + 1
            def __getitem__(self, key):
                if key == reserved:
                    raise AssertionError('reserved label read')
                return original[key]
        context.guard = DevelopmentLabels.from_mapping(RaisingMapping(), context.reserved)
        result = run_outer(context, outer, parts, store, protocol_defaults())
        self.assertEqual(len(result['families']), 15)

    def test_protected_ids_and_title_groups_fail_before_analytical_access(self):
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.semantic import development_records, fit_boundary
        from unittest.mock import patch
        context, store, parts, outer = nested_fixture()
        with patch.object(type(context.guard), 'labels_for', side_effect=AssertionError('label access')):
            for ids in (['p16'], ['test-id']):
                with self.assertRaises(SemanticError):
                    development_records(context, ids)
            bad = deepcopy(outer)
            bad['validation_ids'] = ['p16']
            with self.assertRaises(SemanticError):
                fit_boundary(context, bad, store, protocol_defaults(), {'ridge': ({'alpha': 1},)})
            context.papers[0].title = context.papers[-1].title
            with self.assertRaisesRegex(SemanticError, 'title group'):
                development_records(context, ['p00'])

    def test_fixed_controls_only_change_representation_and_reuse_identical_fits(self):
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.semantic import run_outer
        from reading_priority.splits import fingerprint
        context, store, parts, outer = nested_fixture()
        config = protocol_defaults()
        result = run_outer(context, outer, parts, store, config, controls=True)
        self.assertEqual(len(result['controls']), 5)
        self.assertEqual(len(result['families']), 15)
        self.assertIn(result['nested_winner']['family_id'], result['families'])
        extra = 0
        for representation, row in result['controls'].items():
            self.assertEqual(row['choice']['parameters'], {'alpha': 10})
            self.assertEqual(row['choice']['params'], {'fraction': '0.70'})
            self.assertEqual(row['predictions']['info']['inclusion']['hyperparameter'], 1)
            self.assertEqual(row['primary_metrics']['n_selected'], 3)
            self.assertEqual(row['policy_results']['all']['metrics']['n_selected'], 4)
            self.assertFalse(row['in_candidate_search'])
            self.assertEqual(row['reuse_identity']['prediction_fingerprint'], fingerprint(row['predictions']))
            parent = result['families'][f'ridge/{representation}']
            if parent['choice']['parameters'] == {'alpha': 10}:
                self.assertEqual(parent['predictions'], row['predictions'])
            else:
                extra += 1
        self.assertEqual(result['fits']['outer'], {'lexical': 1, 'inclusion': 5, 'gain': 15+extra})


class SupervisedCacheTests(unittest.TestCase):
    def test_exact_vector_content_invalidation_propagates_to_prediction_caches(self):
        import numpy as np
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.embeddings import EmbeddingStore
        from reading_priority.semantic import SupervisedCache, fit_boundary, prediction_identity
        from unittest.mock import patch
        context, store, _, outer = nested_fixture()
        papers = tuple(p for p in context.papers if p.id not in context.reserved)
        matrices = {name: store.lookup(name, papers) for name in ('mpnet', 'bge')}
        matrices['mpnet'][0, 1] += np.float32(1e-7)
        changed = EmbeddingStore(store.pool, matrices, store.pool.ids, store.pool.fingerprints,
                                 store.payload_identity['material_sha256'])
        self.assertNotEqual(changed.identity, store.identity)
        config = protocol_defaults()
        references = {'original_protocol_hashes': {'fixture': True}}
        original_key = prediction_identity(config, 'fixture', references, store)
        changed_key = prediction_identity(config, 'fixture', references, changed)
        for key in set(original_key) - {'embedding_identity', 'embedding_payload'}:
            self.assertEqual(original_key[key], changed_key[key])
        self.assertNotEqual(original_key['embedding_identity'], changed_key['embedding_identity'])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'cache'
            cache = SupervisedCache(directory, original_key)
            first, _ = fit_boundary(context, outer, store, config, {'ridge': ({'alpha': 1},)}, cache)
            saved = {p: p.read_bytes() for p in directory.glob('*.json')}
            with self.assertRaisesRegex(SemanticError, 'root identity drift'):
                SupervisedCache(directory, changed_key)
            with patch('reading_priority.semantic_models.fit_gain', side_effect=AssertionError('fit')), \
                 patch('reading_priority.semantic_models.fit_inclusion', side_effect=AssertionError('fit')):
                with self.assertRaisesRegex(SemanticError, 'different embedding identity'):
                    fit_boundary(context, outer, changed, config, {'ridge': ({'alpha': 1},)}, cache)
                replay, counts = fit_boundary(context, outer, store, config, {'ridge': ({'alpha': 1},)}, cache)
            self.assertEqual(replay, first)
            self.assertEqual(counts, {'lexical': 0, 'gain': 0, 'inclusion': 0})
            self.assertEqual(saved, {p: p.read_bytes() for p in directory.glob('*.json')})
            broken_chain = {**changed_key, 'embedding_identity': original_key['embedding_identity']}
            with self.assertRaisesRegex(SemanticError, 'dependency checksum'):
                SupervisedCache(Path(tmp) / 'invalid-chain', broken_chain)

    def test_zero_fit_exact_replay_and_fresh_fit_repeatability(self):
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.semantic import SupervisedCache, run_outer
        from unittest.mock import patch
        context, store, parts, outer = nested_fixture()
        config = protocol_defaults()
        with tempfile.TemporaryDirectory() as tmp:
            identity = {'embedding_identity': store.identity, 'config': config, 'fixture': 'v1'}
            cache = SupervisedCache(Path(tmp) / 'cache', identity)
            first = run_outer(context, outer, parts, store, config, cache=cache)
            self.assertEqual(cache.saved, 200)
            with patch('reading_priority.semantic_models.fit_gain', side_effect=AssertionError('gain fit')), \
                 patch('reading_priority.semantic_models.fit_inclusion', side_effect=AssertionError('classifier fit')), \
                 patch('reading_priority.semantic_features.SemanticFeatures', side_effect=AssertionError('lexical fit')):
                second = run_outer(context, outer, parts, store, config, cache=cache)
            self.assertEqual(second['fits'], {'inner': {'lexical': 0, 'inclusion': 0, 'gain': 0},
                                              'outer': {'lexical': 0, 'inclusion': 0, 'gain': 0}})
            self.assertEqual(first['families'], second['families'])
            self.assertEqual(first['nested_winner'], second['nested_winner'])
            fresh = run_outer(context, outer, parts, store, config,
                              cache=SupervisedCache(Path(tmp) / 'fresh', identity))
            self.assertEqual(first['families'], fresh['families'])
            for field in ('software', 'source', 'config', 'protocol', 'reference'):
                with self.subTest(field=field), self.assertRaises(SemanticError):
                    SupervisedCache(Path(tmp) / 'cache', {**identity, field: 'changed'})

    def test_partial_units_changed_training_labels_and_missing_units(self):
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.semantic import SupervisedCache, fit_boundary
        context, store, parts, outer = nested_fixture()
        config = protocol_defaults()
        with tempfile.TemporaryDirectory() as tmp:
            cache = SupervisedCache(Path(tmp), {'embedding_identity': store.identity})
            parameters = {'ridge': ({'alpha': 1},)}
            first, _ = fit_boundary(context, outer, store, config, parameters, cache)
            unit = next(Path(tmp).glob('*__ridge__*.json'))
            saved = unit.read_bytes()
            unit.write_text('{}')
            with self.assertRaises(SemanticError):
                fit_boundary(context, outer, store, config, parameters, cache)
            unit.write_bytes(saved)
            unit.unlink()
            resumed, counts = fit_boundary(context, outer, store, config, parameters, cache)
            self.assertEqual(counts, {'lexical': 1, 'inclusion': 0, 'gain': 1})
            self.assertEqual(resumed, first)
            context.guard._labels[outer['train_ids'][0]] = 5
            with self.assertRaises(SemanticError):
                fit_boundary(context, outer, store, config, parameters, cache)

    def test_explicit_fresh_mode_rejects_existing_cache_before_work(self):
        from tests.semantic_fixtures import nested_fixture
        from reading_priority.semantic import run_semantic
        context, store, parts, outer = nested_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(SemanticError, 'new cache destination'):
                run_semantic(context, store, {}, protocol_defaults(), 'fixture', tmp, fresh=True)


if __name__ == '__main__':
    unittest.main()
