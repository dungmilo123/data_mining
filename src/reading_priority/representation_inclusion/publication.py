"""Explicitly authorized full-data fixed-head prediction; no final scoring."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ..data import INPUTS, ROOT, load_papers, sha256
from ..inclusion_head.deployment import _full_data_gain
from ..inclusion_head.policy import apply
from ..splits import fingerprint
from .config import RepresentationError, read_json
from .deployment import validate_authorization
from .io import publish, source_identity, write_json
from .preflight import guarded_worker
from .protocol import seal, verify_seal
from .submission import independent_validation
from .vectors import extract_shards, load_vectors, supervised_features


def load_full_data(context):
    # This function is reachable only after the independent authorization gate.
    train = load_papers(INPUTS['train.csv'], training=True)
    test = load_papers(INPUTS['test_formatted.csv'])
    train_ids = tuple(sorted(p.id for p in train.papers))
    test_ids = tuple(sorted(p.id for p in test.papers))
    if len(train_ids) != 2494 or len(test_ids) != 596 or set(train_ids) & set(test_ids):
        raise RepresentationError('authorized full-data population mismatch')
    population = context['procedure']['population']
    if (sha256(INPUTS['train.csv']) != population['training_input_sha256']
            or sha256(INPUTS['test_formatted.csv']) != population['test_input_sha256']):
        raise RepresentationError('authorized input bytes changed')
    papers = {p.id: p for p in train.papers + test.papers}
    rows = [{'id': i, 'title': papers[i].title,
             'input_sha256': hashlib.sha256(papers[i].title.encode('utf-8')).hexdigest()} for i in sorted(papers)]
    return train_ids, test_ids, train.labels, rows


def accepted_gains(train_ids, test_ids, labels):
    _, gain = _full_data_gain(SimpleNamespace(fit_ids=train_ids, predict_ids=test_ids))
    saved_path = ROOT / 'artifacts/change07/main-v3/submission/predictions.json'
    saved = read_json(saved_path)
    info = saved['info']['gain']
    if (info.get('head') != 'kernel-ridge' or info.get('representation') != 'bge'
            or info.get('parameters') != {'alpha': 1, 'gamma': 2}
            or info.get('target') != '(Label-1)/4'
            or info.get('settings') != {'kernel': 'precomputed', 'fit_intercept': False}
            or info.get('training_ids') != list(train_ids)
            or info.get('training_fingerprint') != fingerprint({
                'train_ids': train_ids, 'labels': [labels[i] for i in train_ids]})):
        raise RepresentationError('accepted full-data BGE KRR tuple/target/boundary drift')
    return gain, {'source': 'artifacts/change07/main-v3/submission/predictions.json',
                   'sha256': sha256(saved_path), 'gain_info': info, 'gain_payload_identity': fingerprint(gain)}


def extract_full_representation(run, context, authorization, train_ids, test_ids, rows):
    run = Path(run)
    candidate = context['procedure']['candidate']
    material = {'schema_version': 2, 'candidate': candidate,
                'registry': context['procedure']['registry'], 'profile': context['procedure']['profile'],
                'phase': 'submission', 'rows': rows,
                'train_ids': list(train_ids), 'test_ids': list(test_ids),
                'models_identity': context['procedure']['models_identity'],
                'authorization_identity': authorization['identity'],
                'procedure_identity': fingerprint(context['procedure']), 'source': source_identity()}
    request = seal({'schema_version': 1, 'material': material,
                    'models_path': context['protocol']['models_path'],
                    'authorization': authorization, 'procedure': context['procedure']})
    write_json(run / 'generation/encoding-request.json', request, run)
    python = ROOT / ('runtimes/specter2/.venv/bin/python' if candidate in 'BC' else '.venv/bin/python')
    execution = guarded_worker([str(python), 'scripts/representation_submission_worker.py',
                                 '--request', str(run / 'generation/encoding-request.json'), '--run', str(run)],
                                run, 'authorized-submission-extraction', timeout=7200)
    if execution['exit_code'] != 0:
        raise RepresentationError('authorized selected-encoder extraction failed; no CSV can be published')
    directory = run / 'submission-vectors'
    index = extract_shards(material, directory, run,
                           lambda _: (_ for _ in ()).throw(RepresentationError('missing committed submission shard')))
    native, _ = load_vectors(directory / 'index.json', material)
    features = supervised_features(native)
    positions = {row['id']: n for n, row in enumerate(rows)}
    return features[[positions[i] for i in train_ids]], features[[positions[i] for i in test_ids]], index


def fit_full(train, test, labels, train_ids, head):
    if train.shape[0] != 2494 or test.shape[0] != 596 or train.shape[1] != test.shape[1]:
        raise RepresentationError('full inclusion head requires 2,494 training and 596 test vectors')
    if (train.dtype != np.float64 or test.dtype != np.float64 or set(labels) != set(train_ids)
            or not np.isfinite(train).all() or not np.isfinite(test).all()
            or np.any(np.abs(np.linalg.norm(train, axis=1) - 1) > 1e-12)
            or np.any(np.abs(np.linalg.norm(test, axis=1) - 1) > 1e-12)):
        raise RepresentationError('full inclusion features must be finite row-L2')
    model = LogisticRegression(**{k: v for k, v in head.items() if k != 'target'})
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(train, [int(labels[i] > 1) for i in train_ids])
    if any(issubclass(w.category, ConvergenceWarning) for w in observed):
        raise RepresentationError('authorized fixed head failed to converge')
    return model.predict_proba(test)[:, list(model.classes_).index(1)]


def publish_authorized(run, context, authorization):
    run = Path(run)
    validate_authorization(authorization, context)
    if source_identity()['identity'] != context['procedure']['deployment_source_identity']:
        raise RepresentationError('authorized deployment source changed')
    train_ids, test_ids, labels, rows = load_full_data(context)
    train, test, vectors = extract_full_representation(run, context, authorization, train_ids, test_ids, rows)
    gain, gain_lineage = accepted_gains(train_ids, test_ids, labels)
    values = fit_full(train, test, labels, train_ids, context['procedure']['head'])
    probability = {i: float(p) for i, p in zip(test_ids, values)}
    selected = apply(test_ids, gain, probability)
    payload = ('id,priority\n' + ''.join(f'{i},{selected["priority"][i]}\n' for i in sorted(test_ids))).encode('utf-8')
    candidate = context['procedure']['candidate']
    version = f'{candidate.lower()}-{vectors["content_identity"][:12]}-v1'
    bundle = run / 'submissions' / version
    binding = {'procedure': context['procedure'], 'authorization_identity': authorization['identity'],
               'vector_content_identity': vectors['content_identity'], 'gain_lineage': gain_lineage,
               'training_labels_sha256': fingerprint({'train_ids': train_ids, 'labels': [labels[i] for i in train_ids]}),
               'probability_sha256': fingerprint(probability),
               'incumbent_csv_sha256': context['incumbent_csv_sha256']}
    csv_digest = hashlib.sha256(payload).hexdigest()
    provenance = seal({'binding': binding, 'csv_sha256': csv_digest, 'fresh_inclusion_fits': 1,
                        'gain_fits': 0, 'calibration_fits': 0, 'new_final_evaluations': 0})
    publish(bundle / 'submission.csv', payload, run)
    write_json(bundle / 'provenance.json', provenance, run)
    validation = independent_validation(bundle / 'submission.csv', test_ids, gain, probability, provenance,
                                         binding, expected_sha256=csv_digest)
    write_json(bundle / 'validation.json', validation, run)
    write_json(run / 'generation/predictions.json', seal({'ids': list(test_ids), 'gain': gain,
                                                         'probability': probability, 'binding': binding}), run)
    manifest = seal({'version': version, 'binding': binding, 'csv_sha256': csv_digest,
                     'csv_path': str((bundle / 'submission.csv').relative_to(run)),
                     'state': 'independently-validated-awaiting-authorized-clean-reproduction',
                     'private_performance': 'unknown', 'new_final_evaluations': 0})
    write_json(bundle / 'manifest.json', manifest, run)
    return manifest
