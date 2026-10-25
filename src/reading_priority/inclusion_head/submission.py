"""Hard authorization gate and independent on-disk CSV validation."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path

from ..data import INPUTS, ROOT, load_papers, sha256
from ..finalization.submission import render_csv
from ..splits import fingerprint
from .config import CSV_SHA256, InclusionError, REGISTRY_BY_ID
from .io import publish, read_json, source_identity, verify_inventory, write_json
from .policy import apply
from .recommendation import recommend
from .references import verify_incumbent_bundle
from .replay import INCUMBENT_RUN, POLICY_CANDIDATE, require_replay


def generation_authorization(config, checksum, run):
    run = Path(run)
    protocol, replay = require_replay(config, checksum, run)
    if not (run / 'recommendation.json').is_file():
        raise InclusionError('generation requires an already sealed recommendation')
    decision = recommend(config, checksum, run)
    _, _, references = verify_incumbent_bundle(config)
    if decision['promotion_recommendation']:
        candidate = REGISTRY_BY_ID.get(decision['recommended_config'])
        if candidate is None or candidate['family'] == 'A':
            raise InclusionError('promotion recommendation is not a declared challenger')
        qualification = decision['qualifications'][candidate['family']]
        if qualification['classification'] != 'promotion':
            raise InclusionError('recommended challenger lacks sealed promotion evidence')
    if decision['deployment_status'] not in (
            'retained-incumbent', 'refused-no-authorization', 'authorized'):
        raise InclusionError('invalid authorization outcome')
    return protocol, decision, references


def independent_csv_validation(path, ids, gain, probability, *, expected_sha256=None):
    """Derive expected mask/order/count independently of the publication function."""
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
        file_ids = [row[0] for row in data]
        values = {row[0]: float(row[1]) for row in data}
        checks.update({
            'row_count': len(file_ids) == len(ids),
            'unique_ids': len(set(file_ids)) == len(file_ids),
            'test_ids': set(file_ids) == set(ids),
            'lexical_rows': file_ids == sorted(file_ids),
            'finite_nonnegative': all(math.isfinite(value) and value >= 0
                                      for value in values.values()),
        })
        if not all(checks.values()):
            return {'passed': False, 'checks': checks, 'csv_sha256': digest}
        result = apply(ids, gain, probability)
        expected = result['priority']
        positive = [identity for identity in ids if values[identity] > 0]
        checks.update({
            'selected_count': len(positive) == result['n_selected'],
            'mask': set(positive) == set(result['selected_ids']),
            'order': sorted(positive, key=lambda identity: (-values[identity], identity))
                     == result['selected_ids'],
            'unique_positive': len({values[identity] for identity in positive})
                               == len(positive),
            'integer_priorities': values == expected,
        })
        canonical = render_csv(POLICY_CANDIDATE, expected, ids)
        checks['canonical_bytes'] = payload == canonical
        return {'passed': all(checks.values()), 'checks': checks, 'csv_sha256': digest,
                'rows': len(file_ids), 'selected': result['n_selected'],
                'selected_ids': result['selected_ids'],
                'policy_identity': fingerprint(result['policy'])}
    except (ValueError, UnicodeError, csv.Error, KeyError) as exc:
        return {'passed': False, 'checks': checks, 'csv_sha256': digest, 'error': str(exc)}


def _refusal(config, checksum, run, protocol, decision, reason):
    run = Path(run)
    document = {
        'schema_version': 1, 'status': 'refused-no-publication', 'reason': reason,
        'authorization': config['authorization'],
        'protocol_identity': protocol['identity'],
        'recommendation_identity': decision['identity'],
        'promotion_recommendation': decision['promotion_recommendation'],
        'recommended_family': decision['recommended_family'],
        'recommended_config': decision['recommended_config'],
        'deployment_status': decision['deployment_status'],
        'incumbent_csv_sha256': CSV_SHA256,
        'incumbent_csv_unchanged': sha256(
            INCUMBENT_RUN / 'submission/submission.csv') == CSV_SHA256,
        'new_final_evaluations': 0, 'kaggle_action': 'none',
        'source': source_identity(),
    }
    document['identity'] = fingerprint(document)
    path = run / 'submission-refusal.json'
    if path.exists():
        if read_json(path) != document:
            raise InclusionError('sealed refusal receipt changed')
    else:
        write_json(path, document, run)
    return document


def generate(config, checksum, run):
    run = Path(run)
    protocol, decision, references = generation_authorization(config, checksum, run)
    if (run / 'submission-manifest.json').exists():
        return validate_submissions(config, checksum, run)
    if not decision['promotion_recommendation']:
        return _refusal(config, checksum, run, protocol, decision,
                        'no candidate passed the sealed promotion criteria; '
                        'the accepted incumbent is retained')
    if decision['deployment_status'] == 'refused-no-authorization':
        return _refusal(config, checksum, run, protocol, decision,
                        'a challenger qualified, but the existing audit permits only '
                        'policy changes on the original predictive tuple; a changed '
                        'inclusion head requires separate explicit authorization')
    if decision['deployment_status'] != 'authorized':
        raise InclusionError('authorized generation state is inconsistent')
    from .deployment import generate_authorized
    return generate_authorized(config, checksum, run, decision, references)


def validate_submissions(config, checksum, run):
    run = Path(run)
    protocol, decision, references = generation_authorization(config, checksum, run)
    refusal_path = run / 'submission-refusal.json'
    if refusal_path.exists():
        refusal = read_json(refusal_path)
        content = {key: value for key, value in refusal.items() if key != 'identity'}
        if (refusal.get('identity') != fingerprint(content)
                or refusal.get('protocol_identity') != protocol['identity']
                or refusal.get('recommendation_identity') != decision['identity']
                or refusal.get('incumbent_csv_sha256') != CSV_SHA256
                or sha256(INCUMBENT_RUN / 'submission/submission.csv') != CSV_SHA256):
            raise InclusionError('refusal receipt or incumbent CSV drift')
        if (run / 'submission-manifest.json').exists():
            raise InclusionError('refusal and challenger publication cannot coexist')
        return {'passed': True, 'mode': 'refusal',
                'refusal_identity': refusal['identity'], 'reason': refusal['reason'],
                'incumbent_csv_sha256': CSV_SHA256, 'challengers': 0}
    manifest_path = run / 'submission-manifest.json'
    if not manifest_path.is_file():
        raise InclusionError('neither a refusal receipt nor a submission manifest exists')
    manifest = read_json(manifest_path)
    content = {key: value for key, value in manifest.items() if key != 'identity'}
    if (manifest.get('identity') != fingerprint(content)
            or manifest.get('protocol_identity') != protocol['identity']
            or manifest.get('recommendation_identity') != decision['identity']):
        raise InclusionError('stale submission manifest/decision identity')
    test_ids = tuple(paper.id for paper in load_papers(INPUTS['test_formatted.csv']).papers)
    bundle = manifest['full_data']
    ids = tuple(bundle['ids'])
    gains = dict(zip(ids, bundle['gain']))
    for entry in manifest['entries']:
        path = run / entry['csv_path']
        validation = independent_csv_validation(
            path, test_ids, gains, dict(zip(ids, entry['probabilities'])),
            expected_sha256=entry['csv_sha256'])
        if not validation['passed']:
            raise InclusionError('published CSV failed independent validation')
        if read_json(path.parent / 'provenance.json') != entry:
            raise InclusionError('candidate provenance differs from manifest')
    if sha256(INCUMBENT_RUN / 'submission/submission.csv') != CSV_SHA256:
        raise InclusionError('accepted incumbent CSV changed')
    return {'passed': True, 'mode': 'published', 'candidates': len(manifest['entries']),
            'manifest_identity': manifest['identity']}
