"""Audited policy-only publication and independent on-disk CSV validation."""
from __future__ import annotations

import csv
from fractions import Fraction
import hashlib
import io
import math
import os
from pathlib import Path
import subprocess
import sys

from ..data import INPUTS, ROOT, load_papers, sha256
from ..finalization.submission import render_csv
from ..splits import fingerprint
from .config import CSV_SHA256, REFERENCE_ID, SelectionError
from .io import publish, read_json, source_identity, verify_inventory, write_json
from .policies import apply, policy
from .recommendation import recommend
from .references import verify_incumbent
from .replay import require_replay, saved_bundle


def generation_authorization(config, checksum, run):
    run = Path(run)
    protocol, replay = require_replay(config, checksum, run)
    if not (run / 'recommendation.json').is_file():
        raise SelectionError('full-data generation requires an already sealed policy recommendation')
    decision = recommend(config, checksum, run)  # Recompute from saved evidence only.
    _, _, accepted = verify_incumbent(config)
    if len(decision['candidates']) > 2:
        raise SelectionError('too many policy challengers')
    seen = set()
    for candidate in decision['candidates']:
        f = candidate['family']
        if (candidate['classification'] not in ('promotion', 'exploratory')
                or candidate['classification'] != decision['qualifications'][f]['classification']
                or candidate['policy_id'] in seen):
            raise SelectionError('candidate lacks distinct sealed qualification')
        policy(candidate['policy_id'])
        seen.add(candidate['policy_id'])
    return protocol, decision, accepted


def independent_csv_validation(path, definition, bundle, test_ids, *, expected_sha256=None):
    """Derive expected count/mask/order independently of the publication function."""
    payload = Path(path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    checks = {'csv_hash': expected_sha256 is None or digest == expected_sha256}
    try:
        rows = list(csv.reader(io.StringIO(payload.decode('utf-8'), newline='')))
        checks['columns'] = bool(rows) and rows[0] == ['id', 'priority']
        data = rows[1:]
        checks['row_widths'] = all(len(row) == 2 for row in data)
        if not checks['columns'] or not checks['row_widths']:
            raise ValueError('malformed columns/rows')
        ids = [row[0] for row in data]
        values = {row[0]: float(row[1]) for row in data}
        checks.update({'row_count': len(ids) == len(test_ids),
                       'unique_ids': len(set(ids)) == len(ids),
                       'test_ids': set(ids) == set(test_ids) == set(bundle.ids),
                       'lexical_rows': ids == sorted(ids),
                       'finite_nonnegative': all(math.isfinite(v) and v >= 0 for v in values.values())})
        if not all(checks.values()):
            return {'passed': False, 'checks': checks, 'csv_sha256': digest}
        gains, probabilities = bundle.utilities()['expected_gain'], bundle.utilities()['p_positive']
        n = len(ids)
        if definition['kind'] == 'fixed':
            fraction = Fraction(definition['fraction'])
            k = -(-(fraction.numerator * n) // fraction.denominator)
        else:
            k = min(n, max(0, math.ceil(float(definition['multiplier']) * math.fsum(probabilities[i] for i in sorted(ids)))))
        if definition['score'] == 'raw-gain':
            scores = gains
        elif definition['score'] == 'inclusion':
            scores = probabilities
        else:
            a = float(definition['gain_weight'])
            scores = {i: a * min(1., max(0., gains[i])) + (1 - a) * probabilities[i] for i in ids}
        mask = set(sorted(ids, key=lambda i: (-scores[i], i))[:k])
        order = sorted(mask, key=lambda i: (-gains[i], i))
        positive = [i for i in ids if values[i] > 0]
        checks.update({'selected_count': len(positive) == k,
                       'mask': set(positive) == mask,
                       'order': sorted(positive, key=lambda i: (-values[i], i)) == order,
                       'unique_positive': len({values[i] for i in positive}) == len(positive)})
        expected = {i: 0 for i in ids}
        expected.update({i: k - rank for rank, i in enumerate(order)})
        checks['integer_priorities'] = values == expected
        canonical = ('id,priority\n' + ''.join(f'{i},{expected[i]}\n' for i in sorted(ids))).encode()
        checks['canonical_bytes'] = payload == canonical
        return {'passed': all(checks.values()), 'checks': checks, 'csv_sha256': digest,
                'rows': len(ids), 'selected': k, 'selected_ids': order,
                'policy_identity': fingerprint(definition)}
    except (ValueError, UnicodeError, csv.Error) as exc:
        return {'passed': False, 'checks': checks, 'csv_sha256': digest, 'error': str(exc)}


def generate(config, checksum, run, *, fresh_vectors=False):
    run = Path(run)
    protocol, decision, references = generation_authorization(config, checksum, run)
    if (run / 'submission-manifest.json').exists():
        return validate_submissions(config, checksum, run)
    argv = [sys.executable, '-m', 'reading_priority.selection_optimization.deployment',
            '--scope', 'clean-generation' if fresh_vectors else 'generation',
            '--config', str(ROOT / 'experiments/selection.json'),
            '--run', str(run.resolve())]
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))
    result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    write_json(run / 'generation/command.json', {'argv': argv, 'cwd': str(ROOT),
               'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
               'source': source_identity(), 'new_final_evaluations': 0}, run)
    if result.returncode != 0:
        raise SelectionError(f'fresh generation fit failed: {result.stderr}')
    predictions = read_json(run / 'generation/predictions.json')
    bundle = saved_bundle(predictions)
    test_ids = tuple(p.id for p in load_papers(INPUTS['test_formatted.csv']).papers)
    proposed = [{'family': 'incumbent', 'policy_id': REFERENCE_ID, 'classification': 'incumbent'},
                *decision['candidates']]
    seen, entries, omitted = set(), [], []
    for candidate in proposed:
        selection = apply(bundle, candidate['policy_id'])
        signature = tuple(selection['selected_ids'])
        if signature in seen:
            omitted.append({**candidate, 'reason': 'duplicate test mask/order'})
            continue
        seen.add(signature)
        version = 'incumbent-v1' if candidate['family'] == 'incumbent' else (
            f"{candidate['family'].lower()}-{selection['policy_identity'][:12]}-v1")
        directory = run / 'submissions' / version
        payload = render_csv(references['incumbent_candidate'], selection['priority'], test_ids)
        if candidate['family'] == 'incumbent' and hashlib.sha256(payload).hexdigest() != CSV_SHA256:
            raise SelectionError('generation changed incumbent bytes')
        publish(directory / 'submission.csv', payload, run)
        validation = independent_csv_validation(directory / 'submission.csv', selection['policy'], bundle, test_ids)
        if not validation['passed']:
            raise SelectionError('generated CSV fails independent validation')
        write_json(directory / 'validation.json', validation, run)
        entry = {**candidate, 'version': version, 'csv_path': f'submissions/{version}/submission.csv',
                 'csv_sha256': validation['csv_sha256'], 'policy': selection['policy'],
                 'retained_count': validation['selected'],
                 'validation_path': f'submissions/{version}/validation.json',
                 'validation_sha256': sha256(directory / 'validation.json'),
                 'utility_identity': fingerprint(bundle.payload()),
                 'model': config['model'], 'vector_identity': predictions['vector_identity'],
                 'vector_payload_identity': predictions['vector_payload_identity'],
                 'input_checksums': references['input_checksums'], 'source': source_identity(),
                 'config_sha256': checksum, 'protocol_identity': protocol['identity'],
                 'generation_command': argv, 'decision_identity': decision['identity'],
                 'comparison_identity': decision['comparison_identity'],
                 'inner_choices_identity': decision['choices_identity'],
                 'audit_receipt_sha256': references['files']['final/receipt.json']['sha256'],
                 'incumbent_replay_sha256': sha256(run / 'incumbent-replay.json'),
                 'qualification': decision['qualifications'].get(candidate['family'], 'original audited incumbent'),
                 'evidence': 'incumbent replay' if candidate['family'] == 'incumbent' else
                             f"nested:{candidate['family']} and descriptive deployment:{candidate['family']}",
                 'predictor_audit_passed': True,
                 'new_policy_final_validated': False, 'private_performance': 'unknown'}
        write_json(directory / 'provenance.json', entry, run)
        entries.append(entry)
    verify_inventory(read_json(run / 'preservation.json'))
    manifest = {'entries': entries, 'omitted': omitted, 'protocol_identity': protocol['identity'],
                'recommendation_identity': decision['identity'],
                'generation_predictions_sha256': sha256(run / 'generation/predictions.json'),
                'fresh_head_fits': 2, 'new_final_evaluations': 0,
                'recommended_policy': decision['recommended_policy']}
    manifest['identity'] = fingerprint(manifest)
    write_json(run / 'submission-manifest.json', manifest, run)
    return manifest


def validate_submissions(config, checksum, run):
    run = Path(run)
    protocol, decision, _ = generation_authorization(config, checksum, run)
    manifest = read_json(run / 'submission-manifest.json')
    content = {k: v for k, v in manifest.items() if k != 'identity'}
    if (manifest.get('identity') != fingerprint(content)
            or manifest['protocol_identity'] != protocol['identity']
            or manifest['recommendation_identity'] != decision['identity']
            or manifest['generation_predictions_sha256'] != sha256(run / 'generation/predictions.json')):
        raise SelectionError('stale submission manifest/prediction/decision identity')
    bundle = saved_bundle(read_json(run / 'generation/predictions.json'))
    test_ids = tuple(p.id for p in load_papers(INPUTS['test_formatted.csv']).papers)
    allowed = {REFERENCE_ID, *(c['policy_id'] for c in decision['candidates'])}
    if not 1 <= len(manifest['entries']) <= 3:
        raise SelectionError('invalid published candidate count')
    if sum(e['policy_id'] == REFERENCE_ID for e in manifest['entries']) != 1:
        raise SelectionError('manifest must retain exactly one incumbent')
    seen = set()
    for entry in manifest['entries']:
        if entry['policy_id'] not in allowed or entry['policy'] != policy(entry['policy_id']):
            raise SelectionError('manifest candidate is not a qualified sealed policy')
        expected = next((c for c in decision['candidates'] if c['policy_id'] == entry['policy_id']),
                        {'family': 'incumbent', 'classification': 'incumbent'})
        if (entry['family'] != expected['family'] or entry['classification'] != expected['classification']
                or entry['model'] != config['model'] or entry['config_sha256'] != checksum
                or entry['source'] != source_identity()
                or entry['decision_identity'] != decision['identity']):
            raise SelectionError('manifest candidate evidence/model/source drift')
        expected_path = f'submissions/{entry["version"]}/submission.csv'
        if entry['csv_path'] != expected_path or Path(expected_path).is_absolute() or '..' in Path(expected_path).parts:
            raise SelectionError('invalid candidate path')
        validation = independent_csv_validation(run / expected_path, entry['policy'], bundle,
                                                 test_ids, expected_sha256=entry['csv_sha256'])
        if not validation['passed'] or validation['selected'] != entry['retained_count']:
            raise SelectionError('candidate on-disk CSV failed independent validation')
        if sha256(run / entry['validation_path']) != entry['validation_sha256']:
            raise SelectionError('candidate validation receipt hash drift')
        if read_json(run / entry['validation_path']) != validation:
            raise SelectionError('candidate validation evidence drift')
        if entry['utility_identity'] != fingerprint(bundle.payload()):
            raise SelectionError('candidate utility identity drift')
        if read_json((run / expected_path).parent / 'provenance.json') != entry:
            raise SelectionError('candidate provenance differs from manifest')
        signature = tuple(validation['selected_ids'])
        if signature in seen:
            raise SelectionError('duplicate published candidate mask/order')
        seen.add(signature)
    return {'passed': True, 'candidates': len(manifest['entries']), 'manifest_identity': manifest['identity']}
