"""Exact saved-utility incumbent replay; no fresh model or final evaluation."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..data import ROOT, sha256
from ..finalization.submission import render_csv
from ..models import Prediction
from ..semantic_models import bundle_predictions
from ..splits import fingerprint
from .config import CSV_SHA256, InclusionError
from .io import publish, read_json, source_identity, verify_inventory, write_json
from .policy import apply
from .references import verified_protocol, verify_incumbent_bundle


INCUMBENT_RUN = ROOT / 'artifacts/change07/main-v3'
POLICY_CANDIDATE = {'policy': {'family': 'top-blend', 'fraction': '0.70', 'alpha': 0.75}}


def saved_bundle(predictions):
    ids = tuple(predictions['prediction_ids'])
    utilities = predictions['utilities']
    if any(set(utilities[name]) != set(ids) for name in ('expected_gain', 'p_positive')):
        raise InclusionError('incumbent utilities do not match prediction IDs')
    return bundle_predictions(
        Prediction(ids, expected_gain=tuple(utilities['expected_gain'][i] for i in ids),
                   info=predictions['info']['gain']),
        Prediction(ids, p_positive=tuple(utilities['p_positive'][i] for i in ids),
                   info=predictions['info']['inclusion']))


def exact_saved_replay(predictions, csv_bytes, *, expected_utilities_identity=None):
    bundle = saved_bundle(predictions)
    result = apply(bundle.ids, bundle.expected_gain, bundle.p_positive)
    priorities = [[identity, value] for identity, value in sorted(result['priority'].items())]
    payload = render_csv(POLICY_CANDIDATE, result['priority'], bundle.ids)
    checks = {
        'ids': len(bundle.ids) == 596 and len(set(bundle.ids)) == 596,
        'selected_count': result['n_selected'] == 418,
        'mask_and_raw_gain_order': list(result['selected_ids']) == predictions['selected_ids'],
        'priorities': priorities == predictions['priority'],
        'csv_bytes': payload == csv_bytes,
        'csv_checksum': hashlib.sha256(payload).hexdigest() == CSV_SHA256,
        'utilities_identity': (expected_utilities_identity is None
                               or fingerprint(predictions['utilities'])
                               == expected_utilities_identity),
    }
    if not all(checks.values()):
        raise InclusionError(f'incumbent replay discrepancy: {checks}')
    return payload, {
        'passed': True, 'checks': checks,
        'utilities_identity': fingerprint(predictions['utilities']),
        'selected_ids': list(result['selected_ids']), 'priority': priorities,
        'csv_sha256': CSV_SHA256, 'model_fits': 0, 'encodes': 0,
        'evidence': 'saved-utility policy/serialization replay, not a fresh model',
    }


def replay_saved(config, checksum, run):
    run = Path(run)
    protocol = verified_protocol(config, checksum, run)
    _, _, references = verify_incumbent_bundle(config)
    predictions = read_json(INCUMBENT_RUN / 'submission/predictions.json')
    payload, document = exact_saved_replay(
        predictions, (INCUMBENT_RUN / 'submission/submission.csv').read_bytes(),
        expected_utilities_identity=fingerprint(predictions['utilities']))
    document['protocol_identity'] = protocol['identity']
    document['configuration_checksum'] = checksum
    document['accepted_configuration_sha256'] = references['files'][
        'finalization_config']['sha256']
    document['source'] = source_identity()
    verify_inventory(read_json(run / 'preservation.json'))
    publish(run / 'incumbent/saved/submission.csv', payload, run)
    write_json(run / 'incumbent/saved/replay.json', document, run)
    return document


def replay_incumbent(config, checksum, run):
    run = Path(run)
    saved = replay_saved(config, checksum, run)
    document = {
        'passed': True, 'saved_utility_replay': saved,
        'fresh_model_evidence': 'none; Change 09 never refits the frozen KRR gain model',
        'model_fits': 0, 'encodes': 0, 'new_final_evaluations': 0,
        'protocol_identity': verified_protocol(config, checksum, run)['identity'],
        'saved_submission_sha256': sha256(run / 'incumbent/saved/submission.csv'),
        'saved_replay_sha256': sha256(run / 'incumbent/saved/replay.json'),
        'configuration_checksum': checksum, 'source': source_identity(),
    }
    write_json(run / 'incumbent-replay.json', document, run)
    return document


def require_replay(config, checksum, run):
    run = Path(run)
    protocol = verified_protocol(config, checksum, run)
    document = read_json(run / 'incumbent-replay.json')
    if (document.get('passed') is not True
            or document.get('protocol_identity') != protocol['identity']
            or document.get('model_fits') != 0 or document.get('encodes') != 0
            or document.get('new_final_evaluations') != 0):
        raise InclusionError('verified matching saved-utility incumbent replay is required')
    if sha256(run / 'incumbent/saved/submission.csv') != document['saved_submission_sha256']:
        raise InclusionError('saved incumbent submission drift')
    if sha256(run / 'incumbent/saved/replay.json') != document['saved_replay_sha256']:
        raise InclusionError('saved incumbent replay receipt drift')
    if read_json(run / 'incumbent/saved/replay.json').get('passed') is not True:
        raise InclusionError('saved incumbent replay failed')
    return protocol, document
