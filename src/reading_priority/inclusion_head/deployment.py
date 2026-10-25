"""Authorized full-data inclusion-head deployment; never used for development truth."""
from __future__ import annotations

from pathlib import Path
import resource
import time

from ..data import INPUTS, ROOT, load_papers, sha256
from ..finalization.adapters import FitInputs, _semantic_matrices
from ..finalization.populations import load_train_labels, records_by_id, submission_population
from ..finalization.submission import render_csv
from ..finalization.vectors import (PhasePool, all_train_test_titles, load_finalization_vectors,
                                    phase_material)
from ..splits import fingerprint
from .config import InclusionError, REGISTRY_BY_ID
from .estimators import fit_calibrated, folds_for_boundary
from .io import publish, read_json, source_identity, verify_inventory, write_json
from .policy import apply
from .references import verify_incumbent_bundle
from .replay import INCUMBENT_RUN, POLICY_CANDIDATE
from .submission import independent_csv_validation


CHANGE08_GENERATION = ROOT / 'artifacts/change08/main-v2/generation/predictions.json'


def _full_data_gain(population):
    if not CHANGE08_GENERATION.is_file():
        raise InclusionError('verified Change 08 full-data gain utilities are missing')
    document = read_json(CHANGE08_GENERATION)
    if (list(document.get('prediction_ids', ())) != list(population.predict_ids)
            or list(document.get('training_ids', ())) != list(population.fit_ids)
            or document.get('new_final_evaluations') != 0):
        raise InclusionError('Change 08 full-data population/evaluation identity drift')
    accepted = read_json(INCUMBENT_RUN / 'submission/predictions.json')
    if document['utilities'] != accepted['utilities']:
        raise InclusionError('Change 08 full-data utilities differ from the accepted incumbent')
    return document, dict(document['utilities']['expected_gain'])


def generate_authorized(config, checksum, run, decision, references):
    run = Path(run)
    if config['authorization']['changed_inclusion_head'] is not True:
        raise InclusionError('changed inclusion head is not authorized')
    if decision['deployment_status'] != 'authorized':
        raise InclusionError('authorized deployment requires a sealed promotion recommendation')
    candidate = REGISTRY_BY_ID[decision['recommended_config']]
    if candidate['family'] == 'A':
        raise InclusionError('Candidate A is the incumbent and needs no challenger fit')
    accepted, final_config, reference_bundle = verify_incumbent_bundle(config)
    papers, labels = load_train_labels()
    test = load_papers(INPUTS['test_formatted.csv'])
    population = submission_population(papers, test.papers, labels)
    seal = read_json(INCUMBENT_RUN / 'decision-seal.json')
    pool = PhasePool('submission', all_train_test_titles(papers, test.papers),
                     seal['scientific_payload_fingerprint'],
                     frozenset(paper.id for paper in papers),
                     frozenset(paper.id for paper in test.papers))
    material = phase_material(final_config, accepted['semantic_config'],
                              accepted['semantic_config_checksum'],
                              accepted['embedding_models'], pool, ('bge',))
    store = load_finalization_vectors(INCUMBENT_RUN / 'submission/vectors/index.json',
                                      pool, material, ('bge',))
    records, test_records = records_by_id(papers), records_by_id(test.papers)
    inputs = FitInputs('submission',
                       tuple(records[identity] for identity in population.fit_ids),
                       tuple(test_records[identity] for identity in population.predict_ids),
                       population.labels, store, store.identity)
    X_train, X_test = _semantic_matrices(inputs)
    binary = {identity: int(labels[identity] > 1) for identity in population.fit_ids}
    folds = folds_for_boundary(population.fit_ids, binary, records)
    started, cpu = time.perf_counter(), time.process_time()
    payload = fit_calibrated(candidate, X_train,
                             [binary[identity] for identity in population.fit_ids],
                             X_test, population.fit_ids, folds)
    payload['ids'] = list(population.predict_ids)
    if len(payload['p_positive']) != len(population.predict_ids):
        raise InclusionError('full-data inclusion prediction count drift')
    change08, gain = _full_data_gain(population)
    incumbent_p = dict(change08['utilities']['p_positive'])
    probabilities = dict(zip(population.predict_ids, payload['p_positive']))
    result = apply(population.predict_ids, gain, probabilities)
    accepted_payload = (INCUMBENT_RUN / 'submission/submission.csv').read_bytes()
    challenger_payload = render_csv(POLICY_CANDIDATE, result['priority'],
                                    population.predict_ids)
    predictions = {
        'prediction_ids': list(population.predict_ids),
        'training_ids': list(population.fit_ids),
        'utilities': {'expected_gain': gain,
                      'p_positive': probabilities,
                      'incumbent_p_positive': incumbent_p},
        'selected_ids': result['selected_ids'], 'priority': result['priority'],
        'candidate_id': candidate['id'], 'family': candidate['family'],
        'calibration': payload['calibration'], 'fold_spec_identity': folds['identity'],
        'fit_counts': payload['fit_counts'],
        'resources': {'wall_seconds': time.perf_counter() - started,
                      'cpu_seconds': time.process_time() - cpu,
                      'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      'base_fits': payload['fit_counts']['base_fits'],
                      'platt_fits': payload['fit_counts']['platt_fits'],
                      'gain_fits': 0, 'encodes': 0},
        'vector_identity': store.identity, 'vector_payload_identity': store.payload_identity,
        'source': source_identity(), 'new_final_evaluations': 0,
    }
    write_json(run / 'generation/predictions.json', predictions, run)
    version = f"{candidate['family'].lower()}-{fingerprint(candidate)[:12]}-v1"
    challenger_dir = run / 'submissions' / version
    incumbent_dir = run / 'submissions/incumbent-v1'
    publish(incumbent_dir / 'submission.csv', accepted_payload, run)
    publish(challenger_dir / 'submission.csv', challenger_payload, run)
    challenger_validation = independent_csv_validation(
        challenger_dir / 'submission.csv', population.predict_ids, gain, probabilities)
    incumbent_validation = independent_csv_validation(
        incumbent_dir / 'submission.csv', population.predict_ids, gain, incumbent_p,
        expected_sha256=config['incumbent_csv_sha256'])
    if not challenger_validation['passed'] or not incumbent_validation['passed']:
        raise InclusionError('authorized deployment CSV failed independent validation')
    write_json(challenger_dir / 'validation.json', challenger_validation, run)
    write_json(incumbent_dir / 'validation.json', incumbent_validation, run)
    entries = []
    for label, config_id, directory, validation, probabilities_entry, csv_bytes in (
            ('incumbent', 'A', incumbent_dir, incumbent_validation, incumbent_p,
             accepted_payload),
            (candidate['family'], candidate['id'], challenger_dir, challenger_validation,
             probabilities, challenger_payload)):
        entry = {
            'family': label, 'config_id': config_id,
            'version': directory.name,
            'csv_path': str((directory / 'submission.csv').relative_to(run)),
            'csv_sha256': sha256(directory / 'submission.csv'),
            'probabilities': [float(probabilities_entry[identity])
                              for identity in population.predict_ids],
            'policy': POLICY_CANDIDATE['policy'],
            'selected': validation['selected'],
            'validation_path': str((directory / 'validation.json').relative_to(run)),
            'validation_sha256': sha256(directory / 'validation.json'),
            'utility_identity': fingerprint({'expected_gain': gain,
                                             'p_positive': probabilities_entry}),
            'vector_identity': store.identity,
            'vector_payload_identity': store.payload_identity,
            'protocol_identity': read_json(run / 'protocol.json')['identity'],
            'recommendation_identity': decision['identity'],
            'comparison_identity': decision['comparison_identity'],
            'choices_identity': decision['choices_identity'],
            'config_sha256': checksum,
            'source': source_identity(),
            'new_final_evaluations': 0,
            'private_performance': 'unknown',
        }
        write_json(directory / 'provenance.json', entry, run)
        entries.append(entry)
    manifest = {
        'protocol_identity': read_json(run / 'protocol.json')['identity'],
        'recommendation_identity': decision['identity'],
        'full_data': {'ids': list(population.predict_ids),
                      'gain': [gain[identity] for identity in population.predict_ids]},
        'entries': entries,
        'fresh_inclusion_head_fits': payload['fit_counts']['base_fits'],
        'fresh_platt_fits': payload['fit_counts']['platt_fits'],
        'fresh_gain_fits': 0, 'encodes': 0, 'new_final_evaluations': 0,
        'authorized_changed_inclusion_head': True,
    }
    manifest['identity'] = fingerprint(manifest)
    write_json(run / 'submission-manifest.json', manifest, run)
    verify_inventory(read_json(run / 'preservation.json'))
    return manifest
