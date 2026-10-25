"""Independent boundary checks for the closed Change 08 contract."""
from copy import deepcopy
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reading_priority.data import ROOT
from reading_priority.selection_optimization.cli import HANDLERS, parser
from reading_priority.selection_optimization.config import (
    FRACTIONS, REFERENCE_ID, STAGES, SelectionError, load_config,
    policy_registry, protocol_defaults, validate_config)
from reading_priority.selection_optimization.io import (
    ORIGINAL_CONFIGS, inventory, publish, verify_inventory)
from reading_priority.selection_optimization.references import (
    check_hash, prepare, verify_incumbent, verify_model)
from reading_priority.selection_optimization.replay import exact_saved_replay
from reading_priority.selection_optimization.imports import (
    ReadOnlyComponents, import_outer, original_components, validate_component)


class ClosedProtocolTests(unittest.TestCase):
    def test_declared_config_and_unique_registry(self):
        config, _ = load_config(ROOT / 'experiments/selection.json')
        self.assertEqual(config, protocol_defaults())
        rows = policy_registry()
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({row['id'] for row in rows}), 48)
        self.assertEqual(sum('F' in row['analysis_families'] for row in rows), 9)
        self.assertEqual(sum('S' in row['analysis_families'] for row in rows), 45)
        self.assertEqual(sum('A' in row['analysis_families'] for row in rows), 3)
        self.assertEqual(sum(row['id'] == REFERENCE_ID for row in rows), 1)
        self.assertEqual(FRACTIONS, tuple(f'{i / 100:.2f}' for i in range(58, 75, 2)))

    def test_model_grid_stage_and_rule_expansion_rejected(self):
        changes = [('model', 'gain', 'alpha', 10),
                   ('model', 'inclusion', 'C', 2),
                   ('qualification', 'promotion', 'matched_mean_delta_min', 0.001)]
        for *keys, value in changes:
            config = protocol_defaults()
            target = config
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            with self.subTest(keys=keys), self.assertRaises(SelectionError):
                validate_config(config)
        for field, value in [('fractions', ['0.55']), ('models', ['svr']),
                             ('stages', [*STAGES, 'evaluate-final'])]:
            config = protocol_defaults()
            config[field] = value
            with self.subTest(field=field), self.assertRaises(SelectionError):
                validate_config(config)
        config = deepcopy(protocol_defaults())
        config['population']['max_development_head_fits'] = True
        with self.assertRaises(SelectionError):
            validate_config(config)

    def test_dispatch_contract_and_forbidden_cli_requests(self):
        self.assertEqual(tuple(HANDLERS), STAGES)
        for stage in STAGES:
            argv = [stage, '--run', 'artifacts/change08/test']
            if stage == 'reproduce':
                argv += ['--workdir', '/tmp/opencode/change08-test']
            self.assertEqual(parser().parse_args(argv).stage, stage)
        for argv in [['evaluate-final', '--run', 'x'], ['unknown'],
                     ['predict', '--run', 'x', '--model', 'svr'],
                     ['compare', '--run', 'x', '--final'],
                     ['tune', '--run', 'x', '--fraction', '.55']]:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser().parse_args(argv)

    def test_preparation_documentation_matches_contract(self):
        text = (ROOT / 'experiments/change08.md').read_text()
        config = protocol_defaults()
        for value in [*config['fractions'], *config['multipliers'], *STAGES]:
            self.assertIn(value, text)
        self.assertIn('**48 unique eligible functions**', text)
        self.assertIn('**45 fixed**', text)
        self.assertIn('**3 adaptive**', text)
        for value in ('+0.003', '1e-12', '4/5', '-0.005', '-0.003',
                      '0.03', '0.02', '3/5', '0.98', '0.001'):
            self.assertIn(value, text)
        self.assertIn('zero new final evaluations', text)
        self.assertIn('**planned**', text)


class ReferenceTests(unittest.TestCase):
    def test_tampered_reference_fails_without_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.json'
            path.write_text('{}\n')
            with patch('reading_priority.finalization.adapters.fit_semantic',
                       side_effect=AssertionError('unexpected fit')):
                with self.assertRaisesRegex(SelectionError, 'checksum'):
                    check_hash(path, '0' * 64)

    def test_estimator_and_candidate_drift(self):
        from reading_priority.finalization.config import CANDIDATES
        semantic = json.loads((ROOT / 'experiments/semantic.json').read_text())
        candidate = next(c for c in CANDIDATES if c['id'] == 'semantic-krr-bge')
        verify_model(semantic, candidate)
        for field, value in [('C', 10), ('tol', 1e-5), ('solver', 'lbfgs')]:
            changed = deepcopy(semantic)
            changed['estimators']['inclusion'][field] = value
            with self.subTest(field=field), self.assertRaises(SelectionError):
                verify_model(changed, candidate)
        changed = deepcopy(candidate)
        changed['gain_parameters']['gamma'] = .5
        with self.assertRaises(SelectionError):
            verify_model(semantic, changed)

    def test_split_drift_blocks_reference_chain(self):
        from reading_priority.finalization.config import protocol_defaults as final_defaults
        changed = final_defaults()
        changed['references']['foundation_manifest']['sha256'] = '0' * 64
        with patch('reading_priority.selection_optimization.references.load_final_config',
                   return_value=(changed, 'unused')):
            with self.assertRaisesRegex(ValueError, 'checksum drift'):
                verify_incumbent(protocol_defaults())

    def test_accepted_reference_chain_without_fitting(self):
        with patch('reading_priority.finalization.adapters.fit_semantic',
                   side_effect=AssertionError('prepare must never fit')):
            accepted, _, document = verify_incumbent(protocol_defaults())
        self.assertEqual(len(document['fold_selected_differences']), 10)
        self.assertEqual(document['audit'], {'status': 'passed', 'passed': True,
                                           'new_final_evaluations': 0})
        self.assertEqual(len(accepted['context'].reserved), 298)


class IncumbentReplayTests(unittest.TestCase):
    def test_deployment_scope_crossover_fails_before_label_lookup(self):
        from reading_priority.selection_optimization.deployment import incumbent_fit
        with patch('reading_priority.selection_optimization.deployment.load_train_labels',
                   side_effect=AssertionError('forbidden deployment truth lookup')):
            for scope in ('tune', 'predict', 'compare', 'evaluate-final'):
                with self.subTest(scope=scope), self.assertRaisesRegex(SelectionError, 'scope'):
                    incumbent_fit(protocol_defaults(), 'unused', Path('unused'), scope=scope)

    def test_invalid_source_correction_and_receipt_cannot_authorize_fit(self):
        # Original validators remain authoritative; this bridge cannot swallow
        # their rejection or rewrite an authorization to admit changed source.
        for message in ('production source drift', 'source correction is missing',
                        'final receipt checksum drift'):
            with patch('reading_priority.selection_optimization.references.load_verified_references',
                       return_value={'semantic_config': json.loads(
                           (ROOT / 'experiments/semantic.json').read_text())}), \
                 patch('reading_priority.selection_optimization.references.verify_decision',
                       side_effect=ValueError(message)), \
                 patch('reading_priority.finalization.adapters.fit_semantic',
                       side_effect=AssertionError('must not fit')):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    verify_incumbent(protocol_defaults())

    def test_saved_utilities_exactly_reproduce_accepted_csv(self):
        run = ROOT / 'artifacts/change07/main-v3/submission'
        predictions = json.loads((run / 'predictions.json').read_text())
        candidate = json.loads((run / 'configuration.json').read_text())['candidate']
        payload, proof = exact_saved_replay(predictions, candidate,
                                           (run / 'submission.csv').read_bytes())
        self.assertTrue(proof['passed'])
        self.assertEqual(len(proof['selected_ids']), 418)
        self.assertEqual(payload.count(b'\n'), 597)
        self.assertNotIn(b'\r', payload)
        self.assertTrue(payload.endswith(b'\n'))

    def test_changed_priority_or_csv_byte_blocks_replay(self):
        run = ROOT / 'artifacts/change07/main-v3/submission'
        predictions = json.loads((run / 'predictions.json').read_text())
        candidate = json.loads((run / 'configuration.json').read_text())['candidate']
        csv_bytes = (run / 'submission.csv').read_bytes()
        changed = deepcopy(predictions)
        changed['priority'][0][1] += 1
        for values, payload in [(changed, csv_bytes), (predictions, csv_bytes + b'\n')]:
            with self.assertRaisesRegex(SelectionError, 'discrepancy'):
                exact_saved_replay(values, candidate, payload)


class UtilityImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.accepted, _, _ = verify_incumbent(protocol_defaults())
        cls.context = cls.accepted['context']
        cls.reader = original_components(cls.accepted)
        cls.partition = cls.context.inner['partitions'][0]
        cls.labels = cls.context.guard.labels_for(cls.partition['train_ids'])

    def test_original_component_import_is_read_only_and_provenance_bound(self):
        gain, receipt = self.reader.import_component(
            self.partition, self.labels, 'kernel-ridge', {'alpha': 1, 'gamma': 2},
            self.accepted['semantic_config'])
        self.assertEqual(len(gain.ids), 298)
        self.assertEqual(receipt['original_provenance'], self.reader.identity)
        self.assertEqual(receipt['source'], 'Change03-schema2')
        self.assertEqual(self.reader.saved, 0)
        with self.assertRaisesRegex(SelectionError, 'read-only'):
            self.reader.save()

    def test_wrong_root_labels_order_settings_and_payload_rejected(self):
        from dataclasses import replace
        gain, _ = self.reader.import_component(
            self.partition, self.labels, 'kernel-ridge', {'alpha': 1, 'gamma': 2},
            self.accepted['semantic_config'])
        changed_labels = dict(self.labels)
        first = next(iter(changed_labels))
        changed_labels[first] = 1 if changed_labels[first] != 1 else 2
        changed_order = deepcopy(self.partition)
        changed_order['validation_ids'] = changed_order['validation_ids'][::-1]
        changed_info = deepcopy(gain.info)
        changed_info['parameters']['alpha'] = 10
        for prediction, partition, labels in [
            (gain, self.partition, changed_labels),
            (gain, changed_order, self.labels),
            (replace(gain, info=changed_info), self.partition, self.labels)]:
            with self.assertRaises(SelectionError):
                validate_component(prediction, partition, labels, 'kernel-ridge',
                                   self.accepted['semantic_config'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'identity.json').write_text('{}')
            with self.assertRaisesRegex(SelectionError, 'root identity'):
                ReadOnlyComponents(root, self.reader.identity)
            (root / 'identity.json').write_text(json.dumps(self.reader.identity))
            reader = ReadOnlyComponents(root, self.reader.identity)
            path, material = reader._unit(self.partition, 'bge', 'kernel-ridge',
                                           {'alpha': 1, 'gamma': 2}, self.labels)
            path.write_text(json.dumps({'schema_version': 2, 'material': material,
                                        'prediction': gain.payload(), 'payload_sha256': 'bad'}))
            with self.assertRaisesRegex(ValueError, 'incompatible/partial'):
                reader.load(self.partition, 'bge', 'kernel-ridge',
                            {'alpha': 1, 'gamma': 2}, self.labels)

    def test_change07_outer_import_matches_fixed_training_boundary(self):
        partitions = [p for p in self.context.manifest['partitions']
                      if p['role'] != 'reserved-final']
        for partition in partitions:
            labels = self.context.guard.labels_for(partition['train_ids'])
            bundle, receipt = import_outer(self.accepted, partition, labels)
            self.assertEqual(bundle.ids, tuple(partition['validation_ids']))
            self.assertEqual(receipt['source'], 'Change07-fixed-outer')

    def test_missing_fit_uses_only_requested_bge_heads_and_keeps_iclp(self):
        from reading_priority.selection_optimization.predictions import fit_missing
        from reading_priority.semantic_models import fit_gain, fit_inclusion
        with patch('reading_priority.selection_optimization.predictions.fit_gain', wraps=fit_gain) as gain, \
             patch('reading_priority.selection_optimization.predictions.fit_inclusion', wraps=fit_inclusion) as inclusion:
            values = fit_missing(self.context, self.partition, self.accepted['embedding_store'],
                                 self.accepted['semantic_config'], {'kernel-ridge', 'inclusion'})
        self.assertEqual(gain.call_count, 1)
        self.assertEqual(inclusion.call_count, 1)
        self.assertEqual(gain.call_args.kwargs['parameters'], {'alpha': 1, 'gamma': 2})
        self.assertEqual(gain.call_args.kwargs['representation'], 'bge')
        self.assertEqual(inclusion.call_args.kwargs['representation'], 'bge')
        records = {p.id: p for p in self.context.papers}
        self.assertTrue(any(records[i].venue == 'iclp' for i in self.partition['train_ids']))
        self.assertEqual(set(values), {'kernel-ridge', 'inclusion'})
        with self.assertRaises(SelectionError):
            fit_missing(self.context, self.partition, self.accepted['embedding_store'],
                        self.accepted['semantic_config'], {'svr'})

    def test_own_outer_label_perturbation_leaves_fits_choices_and_priorities_invariant(self):
        from dataclasses import replace
        from reading_priority.classical import DevelopmentLabels, FinalLabelAccessError
        from reading_priority.selection_optimization.predictions import fit_missing, utility_material
        from reading_priority.selection_optimization.policies import apply
        from reading_priority.selection_optimization.tuning import choose
        from reading_priority.semantic_models import bundle_predictions
        outer = next(p for p in self.context.manifest['partitions']
                     if p['id'] == self.partition['parent_outer_id'])
        labels = self.context.guard.labels_for(self.context.guard._labels)
        for identity in outer['validation_ids']:
            labels[identity] = 1 if labels[identity] != 1 else 5
        changed = replace(self.context, guard=DevelopmentLabels.from_mapping(labels, self.context.reserved))
        results = []
        for context in (self.context, changed):
            values = fit_missing(context, outer, self.accepted['embedding_store'],
                                 self.accepted['semantic_config'], {'kernel-ridge', 'inclusion'})
            bundle = bundle_predictions(values['kernel-ridge'], values['inclusion'])
            results.append((bundle, apply(bundle, REFERENCE_ID)))
            with self.assertRaises(FinalLabelAccessError):
                context.guard.labels_for([next(iter(context.reserved))])
        self.assertEqual(results[0], results[1])
        for part in self.context.inner['partitions']:
            if part['parent_outer_id'] != outer['id']:
                continue
            self.assertEqual(self.context.guard.labels_for(part['validation_ids']),
                             changed.guard.labels_for(part['validation_ids']))
            self.assertEqual(utility_material(part, self.context.guard.labels_for(part['train_ids']),
                                               self.accepted['embedding_store']),
                             utility_material(part, changed.guard.labels_for(part['train_ids']),
                                               self.accepted['embedding_store']))

    def test_layered_identities_and_partial_cache_rejection(self):
        from types import SimpleNamespace
        from reading_priority.selection_optimization.predictions import cached_unit, utility_material
        from reading_priority.embeddings import vector_payload_sha256
        from reading_priority.splits import fingerprint
        import numpy as np
        vectors = np.array([[0.1, 0.2]], dtype=np.float32)
        payload = {'sha256': vector_payload_sha256(vectors, ['id'])}
        store = SimpleNamespace(identity=fingerprint(payload), payload_identity=payload)
        original = utility_material(self.partition, self.labels, store)
        vectors[0, 0] += 1e-7
        new_payload = {'sha256': vector_payload_sha256(vectors, ['id'])}
        changed_store = SimpleNamespace(identity=fingerprint(new_payload), payload_identity=new_payload)
        self.assertNotEqual(original, utility_material(self.partition, self.labels, changed_store))
        changed_labels = dict(self.labels)
        changed_labels[next(iter(changed_labels))] = 0
        self.assertNotEqual(original, utility_material(self.partition, changed_labels, store))
        changed_ids = deepcopy(self.partition)
        changed_ids['train_ids'] = changed_ids['train_ids'][::-1]
        self.assertNotEqual(original, utility_material(changed_ids, self.labels, store))
        self.assertEqual(original, utility_material(self.partition, self.labels, store))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unit.json'
            self.assertIsNone(cached_unit(path, original))
            for payload in ('{', '{}', json.dumps({'material': original})):
                path.write_text(payload)
                with self.assertRaises(SelectionError):
                    cached_unit(path, original)

    def test_policy_identity_and_unchanged_component_resume(self):
        from reading_priority.selection_optimization.predictions import (
            cached_unit, policy_result_identity, utility_material)
        from reading_priority.semantic_models import bundle_predictions
        from reading_priority.splits import fingerprint
        material = utility_material(self.partition, self.labels, self.accepted['embedding_store'])
        gain, gain_receipt = self.reader.import_component(
            self.partition, self.labels, 'kernel-ridge', {'alpha': 1, 'gamma': 2},
            self.accepted['semantic_config'])
        inclusion, inclusion_receipt = self.reader.import_component(
            self.partition, self.labels, 'inclusion',
            self.accepted['semantic_config']['estimators']['inclusion'],
            self.accepted['semantic_config'])
        bundle = bundle_predictions(gain, inclusion)
        policies = policy_registry()
        self.assertNotEqual(policy_result_identity(bundle, policies[0], 'protocol'),
                            policy_result_identity(bundle, policies[1], 'protocol'))
        imports = [gain_receipt, inclusion_receipt]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'completed.json'
            path.write_text(json.dumps({'material': material, 'material_sha256': fingerprint(material),
                                        'prediction': bundle.payload(), 'payload_sha256': fingerprint(bundle.payload()),
                                        'imports': imports, 'import_sha256': fingerprint(imports)}))
            before = path.read_bytes()
            # A later interrupted unit never damages this committed component.
            (path.parent / 'interrupted.tmp').write_bytes(b'partial')
            with patch('reading_priority.selection_optimization.predictions.fit_gain',
                       side_effect=AssertionError('resume must not fit')):
                for _ in range(2):
                    self.assertEqual(cached_unit(path, material), bundle)
            self.assertEqual(path.read_bytes(), before)


class PreservationTests(unittest.TestCase):
    def test_prepared_namespace_refuses_repreparation_before_any_write(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            seal = run / 'protocol.json'
            seal.write_bytes(b'sealed evidence')
            with patch('reading_priority.selection_optimization.references.inventory',
                       side_effect=AssertionError('should refuse before traversal')):
                with self.assertRaisesRegex(SelectionError, 'new empty run'):
                    prepare(protocol_defaults(), 'unused', run)
            self.assertEqual(seal.read_bytes(), b'sealed evidence')

    def test_immutable_publication_and_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / 'artifacts/change07/submission.csv'
            old.parent.mkdir(parents=True)
            old.write_bytes(b'old bytes\n')
            run = root / 'artifacts/change08/run-1'
            run.mkdir(parents=True)
            output = run / 'new.csv'
            publish(output, b'new bytes\n', run, root=root)
            with self.assertRaises(SelectionError):
                publish(output, b'replacement', run, root=root)
            self.assertEqual(output.read_bytes(), b'new bytes\n')
            for name, maker in [('symlink', lambda p: p.symlink_to(old)),
                                ('hardlink', lambda p: os.link(old, p))]:
                alias = run / name
                maker(alias)
                with self.subTest(name=name), self.assertRaises(SelectionError):
                    publish(alias, b'damage', run, root=root)
            (run / 'parent-alias').symlink_to(old.parent, target_is_directory=True)
            with self.assertRaises(SelectionError):
                publish(run / 'parent-alias/unknown.csv', b'damage', run, root=root)
            with self.assertRaises(SelectionError):
                publish(old, b'damage', old.parent, root=root)
            self.assertEqual(old.read_bytes(), b'old bytes\n')

    def test_inventory_includes_all_seven_changes_and_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['datasets', 'experiments',
                         *(f'artifacts/change{i:02d}' for i in range(1, 8))]:
                (root / name).mkdir(parents=True)
            for name in ORIGINAL_CONFIGS:
                (root / f'experiments/{name}.json').write_text('{}')
            journal = root / 'artifacts/change07/final-consumption.json'
            journal.write_text('{"consumed":true}')
            (root / 'datasets/Test.csv').write_bytes(b'RTF original')
            before = inventory(root)
            self.assertIn('artifacts/change07/final-consumption.json', before['files'])
            self.assertIn('datasets/Test.csv', before['files'])
            self.assertEqual(verify_inventory(before, root), before)
            journal.write_text('{"consumed":false}')
            with self.assertRaisesRegex(SelectionError, 'protected evidence changed'):
                verify_inventory(before, root)


if __name__ == '__main__':
    unittest.main()
