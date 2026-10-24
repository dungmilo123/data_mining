import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.finalization.config import FinalizationError, load_config
from reading_priority.finalization.decision import build_decision, verify_decision
from reading_priority.finalization.io import scientific_payload, write_json
from reading_priority.splits import fingerprint


def _summary(value):
    return {metric: {'n': 5, 'mean': value, 'sample_sd': 0.01, 'min': value - 0.01,
                     'max': value + 0.01}
            for metric in ('q', 'r', 'score', 'n_selected', 'selection_fraction',
                           'n_worthwhile_recovered')}


def _comparison(scores):
    candidates = {}
    for candidate_id, score in scores.items():
        item = {'frozen': {}, 'original': {}, 'diagnostics': {}}
        for geometry in ('development-matched', 'development-general'):
            item['frozen'][geometry] = _summary(score if geometry.endswith('matched')
                                                else score + 0.05)
            item['original'][geometry] = _summary(score)
        item['diagnostics']['development-matched'] = {
            'rating45_false_exclusion_rate': {'mean': 0.07},
        }
        candidates[candidate_id] = item
    paired = {}
    names = list(scores)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            paired[f'{left}-minus-{right}'] = {
                geometry: {'sample_sd': 0.008}
                for geometry in ('development-matched', 'development-general')}
    return {'complete': True, 'candidates': candidates, 'paired': paired}


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.checksum = load_config('experiments/finalization.json')

    def _references(self):
        return {'configuration_checksum': self.checksum,
                'preservation': {'schema_version': 1, 'files': {}},
                'reference_files': {}, 'accepted_identities': {}}

    def test_rubric_primary_and_distinct_fallback(self):
        comparison = _comparison({'classical-char': 0.5893,
                                  'semantic-krr-bge': 0.5953,
                                  'historical-bge': 0.5998,
                                  'historical-full': 0.6006})
        decision = build_decision(self.config, comparison, self._references(),
                                  {'passed': True})
        self.assertEqual(decision['leader'], 'historical-full')
        self.assertEqual(decision['primary'], 'semantic-krr-bge')
        self.assertEqual(decision['fallback'], 'classical-char')
        self.assertNotIn('public', decision)
        self.assertFalse(decision['rationale']['public_score_used'])
        self.assertGreater(decision['audit_thresholds']['semantic-krr-bge'][
            'score_degradation_floor'], 0)
        self.assertNotEqual(decision['primary'], decision['fallback'])

    def test_leader_tie_is_lexical(self):
        comparison = _comparison({'classical-char': 0.60,
                                  'semantic-krr-bge': 0.60,
                                  'historical-bge': 0.58,
                                  'historical-full': 0.58})
        decision = build_decision(self.config, comparison, self._references(),
                                  {'passed': True})
        self.assertEqual(decision['leader'], 'classical-char')

    def test_incomplete_candidate_and_missing_fallback_stop(self):
        comparison = _comparison({'classical-char': 0.60,
                                  'semantic-krr-bge': 0.60,
                                  'historical-bge': 0.58,
                                  'historical-full': 0.58})
        comparison['candidates']['historical-full']['frozen'][
            'development-matched']['q']['n'] = 4
        with self.assertRaises(FinalizationError):
            build_decision(self.config, comparison, self._references(),
                           {'passed': True})

    def test_null_high_value_diagnostic(self):
        comparison = _comparison({'classical-char': 0.59,
                                  'semantic-krr-bge': 0.60,
                                  'historical-bge': 0.58,
                                  'historical-full': 0.61})
        comparison['candidates']['semantic-krr-bge']['diagnostics'][
            'development-matched']['rating45_false_exclusion_rate']['mean'] = None
        decision = build_decision(self.config, comparison, self._references(),
                                  {'passed': True})
        self.assertTrue(decision['checks']['semantic-krr-bge'][
            'high_value_rate_omitted'])
        comparison['candidates']['historical-full']['diagnostics'][
            'development-matched']['rating45_false_exclusion_rate']['mean'] = None
        with self.assertRaises(FinalizationError):
            build_decision(self.config, comparison, self._references(),
                           {'passed': True})

    def test_seal_detects_mutation_and_missing_fallback(self):
        comparison = _comparison({'classical-char': 0.5893,
                                  'semantic-krr-bge': 0.5953,
                                  'historical-bge': 0.5998,
                                  'historical-full': 0.6006})
        references = self._references()
        pre_final = {'passed': True}
        decision = build_decision(self.config, comparison, references, pre_final)
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            write_json(run / 'comparison.json', comparison)
            write_json(run / 'references.json', references)
            write_json(run / 'pre-final-checks.json', pre_final)
            document = {'configuration_checksum': self.checksum,
                        'decision': decision, 'generated_utc': 'now'}
            write_json(run / 'decision.json', document)
            seal = {'configuration_checksum': self.checksum,
                    'decision_sha256': __import__('hashlib').sha256(
                        (run / 'decision.json').read_bytes()).hexdigest(),
                    'scientific_payload_fingerprint': fingerprint(
                        scientific_payload(document, ('generated_utc',)))}
            write_json(run / 'decision-seal.json', seal)
            self.assertEqual(verify_decision(self.config, run)['document'], document)
            document['decision']['primary'] = 'historical-full'
            write_json(run / 'decision.json', document)
            with self.assertRaises(FinalizationError):
                verify_decision(self.config, run)
