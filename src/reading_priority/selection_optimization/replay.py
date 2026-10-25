"""Exact policy replay and isolated full-data incumbent preflight."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from ..data import ROOT, sha256
from ..finalization.submission import render_csv
from ..models import Prediction
from ..semantic_models import apply_semantic_policy, bundle_predictions
from ..splits import fingerprint
from .config import CSV_SHA256, SelectionError
from .io import publish, read_json, source_identity, verify_inventory, write_json
from .references import INCUMBENT_RUN, verified_protocol, verify_incumbent


def saved_bundle(predictions):
    ids = tuple(predictions['prediction_ids'])
    utilities = predictions['utilities']
    if any(set(utilities[name]) != set(ids) for name in ('expected_gain', 'p_positive')):
        raise SelectionError('incumbent utilities do not match prediction IDs')
    return bundle_predictions(
        Prediction(ids, expected_gain=tuple(utilities['expected_gain'][i] for i in ids),
                   info=predictions['info']['gain']),
        Prediction(ids, p_positive=tuple(utilities['p_positive'][i] for i in ids),
                   info=predictions['info']['inclusion']))


def exact_saved_replay(predictions, candidate, csv_bytes):
    bundle = saved_bundle(predictions)
    policy = candidate['policy']
    result = apply_semantic_policy(bundle, policy['family'],
                                   fraction=policy['fraction'], alpha=policy['alpha'])
    priorities = [[i, v] for i, v in sorted(result.priority.items())]
    payload = render_csv(candidate, result.priority, bundle.ids)
    checks = {
        'ids': len(bundle.ids) == 596 and len(set(bundle.ids)) == 596,
        'selected_count': len(result.selected_ids) == 418,
        'mask_and_raw_gain_order': list(result.selected_ids) == predictions['selected_ids'],
        'priorities': priorities == predictions['priority'],
        'csv_bytes': payload == csv_bytes,
        'csv_checksum': hashlib.sha256(payload).hexdigest() == CSV_SHA256,
    }
    if not all(checks.values()):
        raise SelectionError(f'incumbent replay discrepancy: {checks}')
    return payload, {'passed': True, 'checks': checks,
                     'utilities_identity': fingerprint(predictions['utilities']),
                     'selected_ids': list(result.selected_ids), 'priority': priorities,
                     'csv_sha256': CSV_SHA256, 'model_fits': 0, 'encodes': 0,
                     'evidence': 'saved-utility policy/serialization replay, not a fresh model'}


def replay_saved(config, checksum, run):
    run = Path(run)
    protocol = verified_protocol(config, checksum, run)
    _, _, references = verify_incumbent(config)
    predictions = read_json(INCUMBENT_RUN / 'submission/predictions.json')
    payload, document = exact_saved_replay(
        predictions, references['incumbent_candidate'],
        (INCUMBENT_RUN / 'submission/submission.csv').read_bytes())
    document['protocol_identity'] = protocol['identity']
    verify_inventory(read_json(run / 'preservation.json'))
    publish(run / 'incumbent/saved/submission.csv', payload, run)
    write_json(run / 'incumbent/saved/replay.json', document, run)
    return document


def replay_incumbent(config, checksum, run):
    run = Path(run)
    saved = replay_saved(config, checksum, run)
    # The child is the only preflight process allowed full-data targets; no
    # target mapping returns to the parent or to later development stages.
    argv = [sys.executable, '-m', 'reading_priority.selection_optimization.deployment',
            '--scope', 'incumbent-replay', '--config', str(ROOT / 'experiments/selection.json'),
            '--run', str(run.resolve())]
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT / 'src')
    started = time.perf_counter()
    executed = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True,
                              timeout=600)
    receipt = {'argv': argv, 'cwd': str(ROOT), 'exit_code': executed.returncode,
               'stdout': executed.stdout, 'stderr': executed.stderr,
               'wall_seconds': time.perf_counter() - started, 'source': source_identity()}
    references = read_json(run / 'references.json')
    models = read_json(ROOT / 'artifacts/change03/cache-v2/models.json')
    receipt['input_checksums'] = references['input_checksums']
    receipt['configuration_checksum'] = checksum
    receipt['protocol_sha256'] = sha256(run / 'protocol.json')
    receipt['accepted_configuration_sha256'] = references['files']['finalization_config']['sha256']
    receipt['asset_sha256'] = {name: value['sha256']
                              for name, value in models['encoders']['bge']['assets'].items()}
    receipt['new_final_evaluations'] = 0
    write_json(run / 'incumbent/fresh/command.json', receipt, run)
    if executed.returncode != 0:
        raise SelectionError(f'isolated incumbent fit failed: {executed.stderr}')
    fresh = read_json(run / 'incumbent/fresh/predictions.json')
    accepted = read_json(INCUMBENT_RUN / 'submission/predictions.json')
    if fresh['utilities'] != accepted['utilities']:
        raise SelectionError('fresh incumbent utility discrepancy; experimentation blocked')
    payload, checks = exact_saved_replay(
        fresh, read_json(INCUMBENT_RUN / 'submission/configuration.json')['candidate'],
        (INCUMBENT_RUN / 'submission/submission.csv').read_bytes())
    if payload != (run / 'incumbent/fresh/submission.csv').read_bytes():
        raise SelectionError('fresh incumbent CSV discrepancy')
    verify_inventory(read_json(run / 'preservation.json'))
    document = {'passed': True, 'saved_utility_replay': saved,
                'fresh_model_replay': {**checks, 'model_fits': 2, 'encodes': 0,
                                       'evidence': 'executed full-data fit on verified accepted vectors'},
                'command_receipt_sha256': sha256(run / 'incumbent/fresh/command.json'),
                'fresh_predictions_sha256': sha256(run / 'incumbent/fresh/predictions.json'),
                'protocol_identity': verified_protocol(config, checksum, run)['identity'],
                'new_final_evaluations': 0}
    write_json(run / 'incumbent-replay.json', document, run)
    return document


def require_replay(config, checksum, run):
    run = Path(run)
    protocol = verified_protocol(config, checksum, run)
    document = read_json(run / 'incumbent-replay.json')
    if (document.get('passed') is not True
            or document.get('protocol_identity') != protocol['identity']
            or document.get('new_final_evaluations') != 0):
        raise SelectionError('verified matching incumbent replay is required')
    for name, field in [('command', 'command_receipt_sha256'),
                        ('predictions', 'fresh_predictions_sha256')]:
        if sha256(run / f'incumbent/fresh/{name}.json') != document[field]:
            raise SelectionError('incumbent replay evidence drift')
    if read_json(run / 'incumbent/fresh/command.json').get('exit_code') != 0:
        raise SelectionError('incumbent replay command failed')
    return protocol, document
