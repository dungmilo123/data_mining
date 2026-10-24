import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from reading_priority.data import INPUTS, Paper
from reading_priority.finalization.adapters import CandidateOutput
from reading_priority.finalization.config import load_config
from reading_priority.finalization.populations import PhasePopulation
import reading_priority.finalization.confirmation as confirmation


def _decision():
    return {
        'configuration_checksum': 'config',
        'decision': {
            'primary': 'classical-char', 'fallback': 'historical-bge',
            'configuration_checksum': 'config',
            'primary_tuple': {'id': 'classical-char'},
            'fallback_tuple': {'id': 'historical-bge'},
            'audit_thresholds': {
                'classical-char': {'score_degradation_floor': -1.0,
                                   'recall_floor': -1.0,
                                   'high_value_rate_ceiling': 1.0},
                'historical-bge': {'score_degradation_floor': -1.0,
                                   'recall_floor': -1.0,
                                   'high_value_rate_ceiling': 1.0},
            },
        },
        'seal': {'decision_sha256': 'decision-sha',
                 'scientific_payload_fingerprint': 'scientific-fingerprint'},
    }


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.journal = root / 'journal.json'
        self.lock = root / 'journal.lock'
        patcher = mock.patch.multiple(confirmation, JOURNAL_PATH=self.journal,
                                      LOCK_PATH=self.lock)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.directory.cleanup)
        self.key = {'dataset_sha256': 'd', 'split_sha256': 's',
                    'reserved_sha256': 'r'}

    def test_reservation_consumption_and_reuse(self):
        event = confirmation.begin_event(self.key, _decision(), _decision()['seal'],
                                         Path(self.directory.name) / 'run')
        self.assertEqual(event['state'], 'reserved')
        self.assertIsNone(confirmation.journal_state(self.key)['receipt_sha256']
                          if 'receipt_sha256' in confirmation.journal_state(self.key)
                          else None)
        self.assertFalse(event['reused'])
        confirmation.mark_consuming(self.key, 'predictions-sha',
                                    Path(self.directory.name) / 'run')
        with self.assertRaises(confirmation.FinalizationError):
            confirmation.mark_consuming(self.key, 'predictions-sha',
                                        Path(self.directory.name) / 'run')
        with self.assertRaises(confirmation.FinalizationError):
            confirmation.begin_event(self.key, _decision(), _decision()['seal'],
                                     Path(self.directory.name) / 'other')
        receipt = Path(self.directory.name) / 'receipt.json'
        receipt.write_text('{}', encoding='utf-8')
        confirmation.complete_event(self.key, 'receipt-sha',
                                    Path(self.directory.name) / 'run',
                                    receipt_path=receipt)
        self.assertEqual(confirmation.journal_state(self.key)['state'], 'completed')
        again = confirmation.begin_event(self.key, _decision(), _decision()['seal'],
                                         Path(self.directory.name) / 'new-run')
        self.assertTrue(again['reused'])
        self.assertEqual(again['state'], 'completed')

    def test_changed_decision_cannot_reset_consumption(self):
        confirmation.begin_event(self.key, _decision(), _decision()['seal'],
                                 Path(self.directory.name) / 'run')
        changed = _decision()
        changed['decision']['primary'] = 'historical-full'
        with self.assertRaises(confirmation.FinalizationError):
            confirmation.begin_event(self.key, changed, changed['seal'],
                                     Path(self.directory.name) / 'run')

    def test_truth_gate_requires_consuming_state(self):
        ids = ['0']
        with self.assertRaises(confirmation.FinalizationError):
            confirmation.final_truth(INPUTS['train.csv'], ids, self.key)
        confirmation.begin_event(self.key, _decision(), _decision()['seal'],
                                 Path(self.directory.name) / 'run')
        with self.assertRaises(confirmation.FinalizationError):
            confirmation.final_truth(INPUTS['train.csv'], ids, self.key)
        confirmation.mark_consuming(self.key, 'sha',
                                    Path(self.directory.name) / 'run')
        truth = confirmation.final_truth(INPUTS['train.csv'], ids, self.key)
        self.assertEqual(set(truth), {'0'})


class AuditTests(unittest.TestCase):
    def _output(self, ids, priority):
        return CandidateOutput('classical-char', 'confirmation', tuple(ids), tuple(ids),
                               {}, {'priority': [[identity, value]
                                                 for identity, value in priority.items()],
                                    'selected_ids': list(ids),
                                    'config_id': 'x', 'params': {},
                                    'policy_family': 'x', 'selection_fraction': 1.0,
                                    'order_field': 'x', 'n_selected': len(ids)})

    def _decision(self):
        return _decision()['decision']

    def test_material_flags_and_empty_stratum(self):
        decision = self._decision()
        decision['audit_thresholds']['classical-char'] = {
            'score_degradation_floor': 0.55, 'recall_floor': 0.7,
            'high_value_rate_ceiling': 0.1}
        truth = {'a': 5, 'b': 4, 'c': 2, 'd': 1}
        output = self._output(list(truth), {'a': 4, 'b': 3, 'c': 2, 'd': 1})
        passing = confirmation._audit_candidate(
            {}, decision, 'classical-char', output, truth,
            {'q': 0.5, 'r': 0.8, 'score': 0.6, 'n_selected': 4,
             'selection_fraction': 1.0, 'n_worthwhile_recovered': 3,
             'score_below': False})
        self.assertTrue(passing['passed'])
        failing = confirmation._audit_candidate(
            {}, decision, 'classical-char', output, truth,
            {'q': 0.2, 'r': 0.3, 'score': 0.1, 'n_selected': 4,
             'selection_fraction': 1.0, 'n_worthwhile_recovered': 1})
        kinds = {flag['kind'] for flag in failing['material_flags']}
        self.assertEqual(kinds, {'degradation', 'recall'})
        empty = confirmation._audit_candidate(
            {}, decision, 'classical-char', self._output(['a', 'b'], {'a': 1, 'b': 0}),
            {'a': 1, 'b': 1},
            {'q': 0.0, 'r': 0.0, 'score': 0.0, 'n_selected': 1,
             'selection_fraction': 0.5, 'n_worthwhile_recovered': 0})
        self.assertFalse(empty['high_value']['applicable'])
        high = confirmation._audit_candidate(
            {}, {'audit_thresholds': {'classical-char': {
                'score_degradation_floor': -1.0, 'recall_floor': -1.0,
                'high_value_rate_ceiling': 0.1}}}, 'classical-char',
            self._output(['a', 'b'], {'a': 1, 'b': 0}), {'a': 1, 'b': 5},
            {'q': 0.5, 'r': 0.5, 'score': 0.5, 'n_selected': 1,
             'selection_fraction': 0.5, 'n_worthwhile_recovered': 1})
        self.assertTrue(high['high_value']['flag'])

    def test_truth_perturbation_does_not_change_priorities(self):
        truth = {'a': 5, 'b': 1}
        output = self._output(['a', 'b'], {'a': 2, 'b': 1})
        before = dict(output.selection['priority'])
        confirmation._audit_candidate(
            {}, {'audit_thresholds': {'classical-char': {
                'score_degradation_floor': -1.0, 'recall_floor': -1.0,
                'high_value_rate_ceiling': 1.0}}}, 'classical-char', output,
            truth, {'q': 0.5, 'r': 0.5, 'score': 0.5, 'n_selected': 2,
                    'selection_fraction': 1.0, 'n_worthwhile_recovered': 1})
        self.assertEqual(dict(output.selection['priority']), before)


class EvaluateFinalFlowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.run = self.root / 'run'
        self.run.mkdir()
        self.journal = self.root / 'journal.json'
        self.lock = self.root / 'journal.lock'
        patcher = mock.patch.multiple(confirmation, JOURNAL_PATH=self.journal,
                                      LOCK_PATH=self.lock)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.directory.cleanup)
        self.config, self.checksum = load_config('experiments/finalization.json')
        self.config = json.loads(json.dumps(self.config))
        for item in self.config['candidates']:
            if item['id'] == 'historical-bge':
                item['required_encoders'] = []
        (self.run / 'references.json').write_text(json.dumps({
            'configuration_checksum': self.checksum,
            'configuration': self.config}), encoding='utf-8')

    def test_encoder_required_path_uses_loaded_store(self):
        for item in self.config['candidates']:
            if item['id'] == 'historical-bge':
                item['required_encoders'] = ['bge']
        (self.run / 'references.json').write_text(json.dumps({
            'configuration_checksum': self.checksum,
            'configuration': self.config}), encoding='utf-8')
        papers = tuple(Paper(str(index), f'Synthetic {index}', 'cav', 2020, '', '')
                       for index in range(30))
        labels = {paper.id: 2 + index % 3 for index, paper in enumerate(papers)}
        population = PhasePopulation('confirmation',
                                     tuple(paper.id for paper in papers[:20]),
                                     tuple(paper.id for paper in papers[20:]),
                                     frozenset(), frozenset(), labels)
        store = mock.Mock()
        store.identity = 'fake-vector-identity'
        store.has_encoder.return_value = True

        def fake_fit(candidate, inputs, *args, **kwargs):
            self.assertIs(inputs.vector_store, store)
            ids = tuple(paper.id for paper in inputs.predict_papers)
            priority = {identity: len(ids) - index
                        for index, identity in enumerate(ids)}
            return CandidateOutput(candidate['id'], 'confirmation',
                                   tuple(paper.id for paper in inputs.fit_papers),
                                   ids, {},
                                   {'priority': [[identity, priority[identity]]
                                                 for identity in ids],
                                    'selected_ids': list(ids), 'config_id': 'x',
                                    'params': {}, 'policy_family': 'x',
                                    'selection_fraction': 1.0,
                                    'order_field': 'x', 'n_selected': len(ids)})

        vector_document = {'identity': 'fake-vector-identity',
                           'payload_identity': {'format': 'fake'},
                           'encoders': ['bge'], 'phase': 'confirmation',
                           'population': 'fake-population'}
        with mock.patch('reading_priority.finalization.decision.verify_decision',
                        return_value=_decision()), \
                mock.patch.object(confirmation, 'load_verified_references',
                                  return_value={'context': __import__('types').SimpleNamespace(
                                                    manifest={}),
                                                'semantic_config': {},
                                                'semantic_config_checksum': '',
                                                'embedding_models': {},
                                                'historical': {'config': {}}}), \
                mock.patch.object(confirmation, 'confirmation_population',
                                  return_value=population), \
                mock.patch.object(confirmation, 'load_train_labels',
                                  return_value=(papers, labels)), \
                mock.patch.object(confirmation, 'phase_material',
                                  return_value={}), \
                mock.patch.object(confirmation, 'ensure_finalization_vectors',
                                  return_value=(store, vector_document, {})), \
                mock.patch.object(confirmation, 'fit_candidate', side_effect=fake_fit), \
                mock.patch.object(confirmation, 'final_truth',
                                  side_effect=lambda path, ids, key: {
                                      identity: labels[identity] for identity in ids}):
            result = confirmation.evaluate_final(self.config, self.checksum, self.run)
            self.assertEqual(result['state'], 'completed')
            sealed = json.loads((self.run / 'final/predictions.json').read_text())
            self.assertEqual(sealed['vectors']['identity'], 'fake-vector-identity')

    def test_end_to_end_receipt_and_reuse_without_new_truth(self):
        papers = tuple(Paper(str(index), f'Synthetic {index}', 'cav', 2020, '', '')
                       for index in range(30))
        labels = {paper.id: 2 + index % 3 for index, paper in enumerate(papers)}
        population = PhasePopulation('confirmation',
                                     tuple(paper.id for paper in papers[:20]),
                                     tuple(paper.id for paper in papers[20:]),
                                     frozenset(), frozenset(), labels)
        truth_calls = []

        def fake_truth(path, ids, key):
            truth_calls.append(tuple(ids))
            return {identity: labels[identity] for identity in ids}

        def fake_fit(candidate, inputs, *args, **kwargs):
            ids = tuple(paper.id for paper in inputs.predict_papers)
            priority = {identity: len(ids) - index
                        for index, identity in enumerate(ids)}
            return CandidateOutput(candidate['id'], 'confirmation',
                                   tuple(paper.id for paper in inputs.fit_papers),
                                   ids, {},
                                   {'priority': [[identity, priority[identity]]
                                                 for identity in ids],
                                    'selected_ids': list(ids), 'config_id': 'x',
                                    'params': {}, 'policy_family': 'x',
                                    'selection_fraction': 1.0,
                                    'order_field': 'x', 'n_selected': len(ids)})

        with mock.patch('reading_priority.finalization.decision.verify_decision',
                        return_value=_decision()), \
                mock.patch.object(confirmation, 'load_verified_references',
                                  return_value={'context': __import__('types').SimpleNamespace(manifest={}),
                                                'semantic_config': {},
                                                'semantic_config_checksum': '',
                                                'embedding_models': {},
                                                'historical': {'config': {}}}), \
                mock.patch.object(confirmation, 'confirmation_population',
                                  return_value=population), \
                mock.patch.object(confirmation, 'load_train_labels',
                                  return_value=(papers, labels)), \
                mock.patch.object(confirmation, 'fit_candidate', side_effect=fake_fit), \
                mock.patch.object(confirmation, 'final_truth', side_effect=fake_truth):
            result = confirmation.evaluate_final(self.config, self.checksum, self.run)
            self.assertEqual(result['state'], 'completed')
            self.assertTrue((self.run / 'final/receipt.json').is_file())
            self.assertEqual(len(truth_calls), 1)
            sealed = json.loads((self.run / 'final/predictions.json').read_text())
            self.assertTrue(sealed['sealed'])
            self.assertFalse(sealed['truth_accessed'])
            again = confirmation.evaluate_final(self.config, self.checksum, self.run)
            self.assertTrue(again['reused'])
            self.assertEqual(len(truth_calls), 1)
