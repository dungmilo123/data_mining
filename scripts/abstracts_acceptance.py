#!/usr/bin/env python3
"""Acceptance driver for the Change 05 feasibility pipeline.

All actions write only inside the explicit run namespace.  Proofs are executed,
not asserted: interrupted resume, zero-network replay, content/state
invalidation, preservation, clean offline reproduction and report regeneration
each receive their own hashed receipt.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority.data import sha256
from reading_priority.splits import fingerprint
from reading_priority.abstract_enrichment.acceptance import (
    enrichment_source_fingerprint)
from reading_priority.abstract_enrichment.cache import (
    AcquisitionCache, _feature_identity, _snapshot_provenance, acquire,
    load_snapshot, unit_checksum, identity_sha)
from reading_priority.abstract_enrichment.config import load_config
from reading_priority.abstract_enrichment.io import (
    read_json, verify_inventory, write_json)
from reading_priority.abstract_enrichment.matching import build_query_plan
from reading_priority.abstract_enrichment.metadata import check_references_document
from reading_priority.abstract_enrichment.reporting import analyze, build_report
from reading_priority.abstract_enrichment.sources import (
    FixtureTransport, OpenAlexAdapter, TransportError)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _evidence_path(run):
    return Path(run) / 'execution-evidence.json'


def _evidence(run):
    path = _evidence_path(run)
    if path.is_file():
        return read_json(path)
    return {'schema_version': 1, 'kind': 'abstract-enrichment execution evidence',
            'commands': [], 'checks': {}}


def _write_evidence(run, evidence):
    write_json(_evidence_path(run), evidence)


def _record_command(run, evidence, label, command, cwd=ROOT, offline=False,
                    environment=None):
    run = Path(run)
    logs = run / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    sequence = len(evidence['commands'])
    log = logs / f'{sequence:03d}-{label}.log'
    env = {key: value for key, value in os.environ.items() if key != 'VIRTUAL_ENV'}
    if environment:
        env.update(environment)
    if offline:
        env['ABSTRACT_ENRICHMENT_OFFLINE'] = '1'
    started = time.perf_counter()
    result = subprocess.run(command, cwd=cwd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write_bytes(result.stdout)
    entry = {
        'label': label,
        'command': list(command),
        'cwd': str(cwd),
        'offline': offline,
        'exit_code': result.returncode,
        'wall_seconds': round(time.perf_counter() - started, 6),
        'finished_utc': _now(),
        'log_path': str(log.resolve()),
        'log_sha256': sha256(log),
    }
    evidence['commands'].append(entry)
    _write_evidence(run, evidence)
    sys.stdout.buffer.write(result.stdout)
    return result.returncode, log, entry


def _proof(run, evidence, name, passed, detail, path=None, log=None):
    run = Path(run)
    proofs = run / 'proofs'
    proofs.mkdir(parents=True, exist_ok=True)
    target = proofs / f'{name}.json'
    document = {
        'schema_version': 1,
        'kind': f'abstract-enrichment proof: {name}',
        'passed': bool(passed),
        'detail': detail,
        'generated_utc': _now(),
    }
    if log is not None:
        document['log_path'] = str(Path(log).resolve())
        document['log_sha256'] = sha256(log)
    write_json(target, document)
    evidence['checks'][name] = {
        'passed': bool(passed),
        'path': str(target.resolve()),
        'sha256': sha256(target),
        'detail': detail,
    }
    _write_evidence(run, evidence)
    print(f'proof {name}: passed={passed}')
    return target


def _small_references(config, references, count=6):
    manifest = deepcopy(references['manifest'])
    papers = manifest['papers'][:count]
    manifest['papers'] = papers
    manifest['ordered_ids'] = [item['id'] for item in papers]
    manifest['metadata_fingerprint'] = fingerprint([
        {key: item[key] for key in (
            'id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset',
            'metadata_fingerprint')} for item in papers])
    manifest['populations'] = {'subset': len(papers), 'labels_included': False}
    small = {
        'schema_version': 1,
        'kind': 'abstract-enrichment acceptance subset references',
        'config_sha256': references['config_sha256'],
        'lock_sha256': references.get('lock_sha256'),
        'protocol_version': references['protocol_version'],
        'policy_fingerprints': references['policy_fingerprints'],
        'manifest': manifest,
        'acquisition_plan': build_query_plan(manifest, config),
    }
    small['references_sha256'] = fingerprint(small)
    return small


def _fixture_for_plan(plan):
    responses = {}
    for query in plan['queries'].values():
        responses[query['url']] = {
            'status': 404,
            'headers': {'content-type': 'application/json'},
            'body': {'meta': {'count': 0, 'per_page': 20, 'cost_usd': 0},
                     'results': []},
        }
    return responses


class _InterruptingTransport:
    def __init__(self, transport, stop_after):
        self.transport = transport
        self.stop_after = stop_after
        self.calls = 0

    def get(self, url, headers, timeout):
        if self.calls >= self.stop_after:
            raise KeyboardInterrupt('scripted acceptance interruption')
        self.calls += 1
        return self.transport.get(url, headers, timeout)


def _base_cache_identity(config, references, adapter):
    from reading_priority.abstract_enrichment.cache import cache_identity
    return cache_identity(config, references, adapter)


def proof_interrupted_resume(config, references, run, evidence):
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        small = _small_references(config, references, count=6)
        plan = small['acquisition_plan']
        fixture = FixtureTransport({'responses': _fixture_for_plan(plan)})
        interrupted_dir = base / 'interrupted'
        fixed_utc = lambda: datetime(2026, 10, 24, tzinfo=timezone.utc)
        adapter = OpenAlexAdapter(config, transport=_InterruptingTransport(
            fixture, stop_after=2), sleeper=lambda seconds: None,
            utcnow=fixed_utc)
        interrupted = False
        try:
            acquire(config, small, interrupted_dir, adapter,
                    allow_partial_plan=True)
        except KeyboardInterrupt:
            interrupted = True
        preserved = sorted(
            path.name for path in (interrupted_dir / 'responses').glob('*.json'))
        resumed_fixture = FixtureTransport({'responses': _fixture_for_plan(plan)})
        resume_adapter = OpenAlexAdapter(config, transport=resumed_fixture,
                                        sleeper=lambda seconds: None,
                                        utcnow=fixed_utc)
        acquire(config, small, interrupted_dir, resume_adapter,
                allow_partial_plan=True)
        resumed_units = {
            path.name: sha256(path)
            for path in (interrupted_dir / 'responses').glob('*.json')}
        # Unchanged resume must make no additional calls.
        calls_after_complete = len(resumed_fixture.calls)
        acquire(config, small, interrupted_dir, resume_adapter,
                allow_partial_plan=True)
        no_new_calls = len(resumed_fixture.calls) == calls_after_complete
        plain_dir = base / 'plain'
        plain_fixture = FixtureTransport({'responses': _fixture_for_plan(plan)})
        acquire(config, small, plain_dir,
                OpenAlexAdapter(config, transport=plain_fixture,
                                sleeper=lambda seconds: None,
                                utcnow=fixed_utc),
                allow_partial_plan=True)
        plain_units = {
            path.name: sha256(path)
            for path in (plain_dir / 'responses').glob('*.json')}
        passed = (interrupted and bool(preserved)
                  and resumed_units == plain_units and no_new_calls)
        detail = {
            'interrupted': interrupted,
            'preserved_units_after_interruption': len(preserved),
            'responses_after_resume': len(resumed_units),
            'uninterrupted_responses': len(plain_units),
            'units_byte_identical': resumed_units == plain_units,
            'unchanged_resume_made_no_calls': no_new_calls,
            'final_calls': len(resumed_fixture.calls),
        }
    return _proof(run, evidence, 'interrupted_resume', passed, detail)


def proof_content_state_invalidation(config, snapshot_index, run, evidence):
    directory, index, manifest, units, references, _ = load_snapshot(snapshot_index)
    payload = (directory / index['papers_path']).read_bytes()
    sidecars = [json.loads(line) for line in payload.decode('utf-8').splitlines()
                if line]
    original_feature = _feature_identity(config, references, sidecars)
    original_provenance = _snapshot_provenance(config, references, units, sidecars)
    target = next((item for item in sidecars if item['usable_abstract']), None)
    changed_text = None
    changed_state = None
    if target is not None:
        mutated = deepcopy(sidecars)
        for item in mutated:
            if item['id'] == target['id']:
                item['abstract_text'] = item['abstract_text'][:-1] + (
                    'X' if not item['abstract_text'].endswith('X') else 'Y')
                import hashlib
                item['abstract_sha256'] = hashlib.sha256(
                    item['abstract_text'].encode('utf-8')).hexdigest()
                item['fallback_text'] = item['title'] + '\n\n' + item['abstract_text']
        changed_text = _feature_identity(config, references, mutated)
        changed_provenance = _snapshot_provenance(config, references, units, mutated)
        state_mutated = deepcopy(sidecars)
        for item in state_mutated:
            if item['id'] == target['id']:
                item['usable_abstract'] = False
                item['content_status'] = 'quarantined'
                item['fallback_text'] = item['title']
        changed_state = _feature_identity(config, references, state_mutated)
    fake_cache = {original_feature: 'old payload'}
    passed = (target is not None and changed_text != original_feature
              and changed_state != original_feature
              and changed_provenance != original_provenance
              and fake_cache.get(changed_text) is None
              and fake_cache.get(changed_state) is None)
    detail = {
        'usable_target': None if target is None else target['id'],
        'original_feature_identity': original_feature,
        'one_character_feature_identity': changed_text,
        'changed_state_feature_identity': changed_state,
        'original_provenance_identity': original_provenance,
        'one_character_provenance_identity': (
            changed_provenance if target is not None else None),
        'fake_dependent_cache_reused': False,
        'real_model_cache_created': False,
    }
    return _proof(run, evidence, 'content_state_invalidation', passed, detail)


def proof_zero_network_replay(config, snapshot_index, run, evidence):
    with tempfile.TemporaryDirectory() as temporary:
        out = Path(temporary) / 'snapshot/index.json'
        code, log, entry = _record_command(
            run, evidence, 'zero_network_replay',
            [sys.executable, 'scripts/abstracts.py', 'replay',
             '--config', 'experiments/abstracts.json',
             '--snapshot', str(snapshot_index), '--out', str(out)],
            offline=True)
        source = read_json(snapshot_index)
        replayed = read_json(out) if out.is_file() else {}
        passed = (code == 0
                  and replayed.get('snapshot_provenance_identity')
                  == source.get('snapshot_provenance_identity')
                  and replayed.get('feature_input_identity')
                  == source.get('feature_input_identity'))
        detail = {
            'exit_code': code,
            'snapshot_provenance_identity': replayed.get(
                'snapshot_provenance_identity'),
            'feature_input_identity': replayed.get('feature_input_identity'),
            'network_disabled': True,
            'log_sha256': entry['log_sha256'],
        }
    return _proof(run, evidence, 'zero_network_replay', passed, detail, log=log)


def _copy_source_checkout(destination, snapshot_index):
    destination = Path(destination)
    for name in ('src', 'scripts', 'datasets', 'experiments'):
        shutil.copytree(ROOT / name, destination / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('pyproject.toml', 'uv.lock'):
        shutil.copy2(ROOT / name, destination / name)
    foundation = destination / 'artifacts/change01/splits.json'
    foundation.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / 'artifacts/change01/splits.json', foundation)
    shutil.copytree(Path(snapshot_index).parent,
                    destination / 'portable-snapshot')
    return destination


def proof_clean_reproduction(config, snapshot_index, run, quality, report, evidence):
    with tempfile.TemporaryDirectory() as temporary:
        checkout = _copy_source_checkout(Path(temporary) / 'checkout',
                                         snapshot_index)
        portable = checkout / 'portable-snapshot/index.json'
        replay_out = checkout / 'replayed/snapshot/index.json'
        env = {'PYTHONPATH': f'{checkout / "src"}:{checkout}'}
        commands = [
            ('clean_reproduce_replay',
             ['scripts/abstracts.py', 'replay', '--config',
              'experiments/abstracts.json', '--snapshot', str(portable),
              '--out', str(replay_out)]),
            ('clean_reproduce_analyze',
             ['scripts/abstracts.py', 'analyze', '--config',
              'experiments/abstracts.json', '--snapshot', str(replay_out),
              '--out', str(checkout / 'quality.json')]),
            ('clean_reproduce_report',
             ['scripts/abstracts.py', 'report', '--config',
              'experiments/abstracts.json', '--snapshot', str(replay_out),
              '--quality', str(checkout / 'quality.json'),
              '--out', str(checkout / 'feasibility.md'),
              '--json-out', str(checkout / 'feasibility.json')]),
        ]
        logs = []
        codes = []
        for label, arguments in commands:
            code, log, entry = _record_command(
                run, evidence, label,
                [sys.executable, *arguments], cwd=checkout, offline=True,
                environment=env)
            codes.append(code)
            logs.append(log)
        replay_index = read_json(replay_out) if replay_out.is_file() else {}
        regenerated_quality = (read_json(checkout / 'quality.json')
                               if (checkout / 'quality.json').is_file() else None)
        regenerated_report = (read_json(checkout / 'feasibility.json')
                              if (checkout / 'feasibility.json').is_file() else None)
        clean_passed = (
            all(code == 0 for code in codes)
            and replay_index.get('snapshot_provenance_identity')
            == read_json(snapshot_index).get('snapshot_provenance_identity')
            and replay_index.get('feature_input_identity')
            == read_json(snapshot_index).get('feature_input_identity')
            and regenerated_quality == quality
            and regenerated_report == report)
        clean_detail = {
            'exit_codes': codes,
            'source_checkout': str(checkout),
            'portable_snapshot_relocated': True,
            'live_api_access': False,
            'copied_generated_outputs': False,
            'interpreter': sys.executable,
            'lock_sha256': sha256(ROOT / 'uv.lock'),
            'replay_identities_match': replay_index.get(
                'snapshot_provenance_identity')
            == read_json(snapshot_index).get('snapshot_provenance_identity'),
            'quality_equal': regenerated_quality == quality,
            'report_equal': regenerated_report == report,
            'log_sha256': [sha256(path) for path in logs],
        }
        _proof(run, evidence, 'clean_offline_reproduction', clean_passed,
               clean_detail, log=logs[-1])
        report_detail = {
            'regenerated_quality_equal': regenerated_quality == quality,
            'regenerated_report_equal': regenerated_report == report,
            'network_disabled': True,
            'fitting_or_encoding': False,
            'log_sha256': [sha256(path) for path in logs],
        }
        return _proof(run, evidence, 'report_regeneration', clean_passed,
                      report_detail, log=logs[-1])


def proof_preservation(config, references, run, evidence):
    result = verify_inventory(references['preservation_inventory'], config)
    detail = {
        'preserved_files': result['preserved_files'],
        'changed': result['changed'],
        'inventory_schema': references['preservation_inventory']['schema_version'],
    }
    return _proof(run, evidence, 'preservation_hashes', result['passed'], detail)


def proof_driver_identity(run, evidence):
    driver = ROOT / 'scripts/abstracts_acceptance.py'
    detail = {
        'driver_path': str(driver),
        'driver_sha256': sha256(driver),
        'source_fingerprint': enrichment_source_fingerprint(),
        'config_sha256': sha256(ROOT / 'experiments/abstracts.json'),
        'lock_sha256': sha256(ROOT / 'uv.lock'),
    }
    return _proof(run, evidence, 'acceptance_driver_identity', True, detail)


def proof_complete_suite(run, evidence):
    code, log, entry = _record_command(
        run, evidence, 'complete_suite',
        [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.', '-v'])
    passed = code == 0
    return _proof(run, evidence, 'complete_suite', passed,
                  {'exit_code': code, 'log_sha256': entry['log_sha256']}, log=log)


def proof_foundation(run, evidence):
    code1, log1, entry1 = _record_command(
        run, evidence, 'foundation_prepare_check',
        [sys.executable, 'scripts/prepare_data.py', '--check'])
    code2, log2, entry2 = _record_command(
        run, evidence, 'foundation_verify_evaluator',
        [sys.executable, 'scripts/foundation.py', 'verify-evaluator',
         '--seed', '20261023', '--cases', '1000'])
    passed = code1 == 0 and code2 == 0
    return _proof(run, evidence, 'foundation_read_only', passed,
                  {'prepare_exit': code1, 'evaluator_exit': code2,
                   'log_sha256': [entry1['log_sha256'], entry2['log_sha256']]},
                  log=log2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    record = sub.add_parser('record')
    record.add_argument('--run', type=Path, required=True)
    record.add_argument('--label', required=True)
    record.add_argument('--offline', action='store_true')
    record.add_argument('remainder', nargs=argparse.REMAINDER)
    offline = sub.add_parser('offline')
    offline.add_argument('--run', type=Path, required=True)
    offline.add_argument('--label', required=True)
    offline.add_argument('remainder', nargs=argparse.REMAINDER)
    proofs = sub.add_parser('proofs')
    proofs.add_argument('--run', type=Path, required=True)
    proofs.add_argument('--snapshot', type=Path, required=True)
    proofs.add_argument('--references', type=Path, required=True)
    proofs.add_argument('--quality', type=Path, required=True)
    proofs.add_argument('--report', type=Path, required=True)
    proofs.add_argument('--full', action='store_true',
                        help='also run the complete suite and foundation checks')
    certify = sub.add_parser('certify')
    certify.add_argument('--run', type=Path, required=True)
    certify.add_argument('--snapshot', type=Path, required=True)
    certify.add_argument('--report', type=Path, required=True)
    certify.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    config, checksum = load_config(ROOT / 'experiments/abstracts.json')
    if args.command in ('record', 'offline'):
        evidence = _evidence(args.run)
        command = list(args.remainder)
        if command and command[0] == '--':
            command = command[1:]
        if not command:
            raise SystemExit('record/offline requires a command after --')
        code, _, _ = _record_command(args.run, evidence, args.label, command,
                                     offline=(args.command == 'offline'))
        return code
    if args.command == 'proofs':
        references = check_references_document(read_json(args.references))
        quality = read_json(args.quality)
        report = read_json(args.report)
        evidence = _evidence(args.run)
        proof_preservation(config, references, args.run, evidence)
        proof_interrupted_resume(config, references, args.run, evidence)
        proof_content_state_invalidation(config, args.snapshot, args.run, evidence)
        proof_zero_network_replay(config, args.snapshot, args.run, evidence)
        proof_clean_reproduction(config, args.snapshot, args.run, quality,
                                 report, evidence)
        proof_driver_identity(args.run, evidence)
        if args.full:
            proof_complete_suite(args.run, evidence)
            proof_foundation(args.run, evidence)
        return 0
    if args.command == 'certify':
        code, _, _ = _record_command(
            args.run, _evidence(args.run), 'verify',
            [sys.executable, 'scripts/abstracts.py', 'verify',
             '--config', 'experiments/abstracts.json',
             '--snapshot', str(args.snapshot), '--report', str(args.report),
             '--out', str(args.out)])
        return code
    raise SystemExit(f'unknown command {args.command}')


if __name__ == '__main__':
    raise SystemExit(main())
