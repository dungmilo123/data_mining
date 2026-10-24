import json
from pathlib import Path
import tempfile
import unittest

from reading_priority.data import sha256
from reading_priority.abstract_enrichment.acceptance import (
    REQUIRED_PROOFS, _check_proofs, verify_acceptance)
from reading_priority.abstract_enrichment.config import load_config
from reading_priority.abstract_enrichment.io import read_json, write_json
from reading_priority.abstract_enrichment.reporting import (
    analyze, build_report)
from tests.abstract_fixtures import (
    prepared_references, response_unit, fake_work)


class ProofTests(unittest.TestCase):
    def test_missing_and_failed_proofs_are_incomplete(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            result = _check_proofs(run)
            self.assertFalse(result['passed'])
            self.assertEqual(set(result['missing']), set(REQUIRED_PROOFS))
            evidence = {'schema_version': 1, 'checks': {}, 'commands': []}
            for name in REQUIRED_PROOFS:
                proof = run / f'{name}.json'
                write_json(proof, {'passed': True})
                evidence['checks'][name] = {
                    'passed': name != 'zero_network_replay',
                    'path': str(proof), 'sha256': sha256(proof)}
            write_json(run / 'execution-evidence.json', evidence)
            result = _check_proofs(run)
            self.assertFalse(result['passed'])
            self.assertEqual(result['failed'], ['zero_network_replay'])

    def test_complete_hashed_proofs_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            evidence = {'schema_version': 1, 'checks': {}, 'commands': []}
            for name in REQUIRED_PROOFS:
                proof = run / f'{name}.json'
                write_json(proof, {'passed': True})
                evidence['checks'][name] = {
                    'passed': True, 'path': str(proof), 'sha256': sha256(proof)}
            write_json(run / 'execution-evidence.json', evidence)
            self.assertTrue(_check_proofs(run)['passed'])


class AcceptanceTests(unittest.TestCase):
    def test_scientific_collect_recommendation_can_pass_engineering_acceptance(self):
        from reading_priority.abstract_enrichment.cache import build_snapshot
        config, checksum = load_config('experiments/abstracts.json')
        references = prepared_references()
        paper = next(item for item in references['manifest']['papers']
                     if item['id'] == '1000')
        key, unit = response_unit(config, references, '1000', 0,
                                  work=fake_work(paper))
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            snapshot = run / 'snapshot/index.json'
            build_snapshot(config, references, {key: unit}, [],
                           snapshot.parent)
            write_json(run / 'references.json', references)
            quality = analyze(config, snapshot)
            report = build_report(config, snapshot, quality)
            self.assertEqual(report['recommendation'], 'collect-more-data')
            write_json(run / 'quality.json', quality)
            report_path = run / 'feasibility.json'
            write_json(report_path, report)
            evidence = {'schema_version': 1, 'checks': {}, 'commands': []}
            for name in REQUIRED_PROOFS:
                proof = run / 'proofs' / f'{name}.json'
                proof.parent.mkdir(parents=True, exist_ok=True)
                write_json(proof, {'passed': True})
                evidence['checks'][name] = {
                    'passed': True, 'path': str(proof),
                    'sha256': sha256(proof)}
            write_json(run / 'execution-evidence.json', evidence)
            out = run / 'acceptance.json'
            document = verify_acceptance(config, checksum, snapshot,
                                        report_path, out)
            self.assertTrue(document['complete'], document['failures'])
            self.assertEqual(document['recommendation'], 'collect-more-data')
            self.assertFalse(document['phase4_authorized'])
            self.assertEqual(document['final_performance'], 'unmeasured')
            self.assertEqual(document['private_performance'], 'unknown')

    def test_missing_proofs_block_acceptance(self):
        from reading_priority.abstract_enrichment.cache import build_snapshot
        config, checksum = load_config('experiments/abstracts.json')
        references = prepared_references()
        paper = next(item for item in references['manifest']['papers']
                     if item['id'] == '1000')
        key, unit = response_unit(config, references, '1000', 0,
                                  work=fake_work(paper))
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            snapshot = run / 'snapshot/index.json'
            build_snapshot(config, references, {key: unit}, [],
                           snapshot.parent)
            write_json(run / 'references.json', references)
            quality = analyze(config, snapshot)
            report = build_report(config, snapshot, quality)
            write_json(run / 'quality.json', quality)
            report_path = run / 'feasibility.json'
            write_json(report_path, report)
            out = run / 'acceptance.json'
            document = verify_acceptance(config, checksum, snapshot,
                                        report_path, out)
            self.assertFalse(document['complete'])
            self.assertEqual(set(document['missing_proofs']),
                             set(REQUIRED_PROOFS))


if __name__ == '__main__':
    unittest.main()
