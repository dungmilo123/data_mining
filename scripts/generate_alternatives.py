#!/usr/bin/env python3
"""Generate exploratory local CSVs for the two non-selected candidates.

This script does not run the confirmatory event and does not upload to Kaggle.
The sealed primary remains semantic-krr-bge; these files are explicitly
off-protocol alternatives for human comparison.
"""
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def _thread_environment():
    config_path = ROOT / 'experiments/finalization.json'
    seeds = json.loads(config_path.read_text(encoding='utf-8'))['seeds']
    numeric = str(int(seeds['numeric_threads']))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = numeric
    os.environ['BLAS_NUM_THREADS'] = str(int(seeds['blas_threads']))
    os.environ['OMP_THREAD_LIMIT'] = str(int(seeds['openmp_threads']))
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'


_thread_environment()
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from reading_priority.data import INPUTS, load_papers, sha256
from reading_priority.finalization.adapters import FitInputs, fit_candidate
from reading_priority.finalization.config import (candidate as candidate_config,
                                                  load_config)
from reading_priority.finalization.io import (atomic_write, dirty_state_fingerprint,
                                              read_json, source_identity, write_json)
from reading_priority.finalization.populations import (load_train_labels,
                                                       records_by_id,
                                                       submission_population)
from reading_priority.finalization.references import load_verified_references
from reading_priority.finalization.submission import (render_csv, validate_submission)
from reading_priority.finalization.vectors import (PhasePool, all_train_test_titles,
                                                   encoder_factory,
                                                   ensure_finalization_vectors,
                                                   phase_material)
from reading_priority.splits import fingerprint


def _classical_config(config):
    from reading_priority.classical import load_config as load_classical
    return load_classical(
        ROOT / config['references']['classical_config']['path'])[0]


def _bundle(config, accepted, candidate, output, population, test_records,
            out, vector_document, classical_config, semantic_config, ensemble_config):
    priorities = {identity: float(value)
                  for identity, value in output.selection['priority']}
    csv_bytes = render_csv(candidate, priorities, population.predict_ids)
    out.mkdir(parents=True, exist_ok=True)
    configuration = {
        'schema_version': config['output_schema']['submission_configuration'],
        'kind': 'Change 07 exploratory alternative submission',
        'candidate': json.loads(json.dumps(candidate)),
        'policy': json.loads(json.dumps(candidate['policy'])),
        'populations': {
            'fit_rows': len(population.fit_ids),
            'predict_rows': len(population.predict_ids),
            'fit_ids_sha256': fingerprint(list(population.fit_ids)),
            'predict_ids_sha256': fingerprint(list(population.predict_ids)),
        },
        'train_only_learned_state': True,
        'test_labels_available': False,
        'source': source_identity(),
        'source_dirty_state': dirty_state_fingerprint(),
        'exploratory_off_protocol': True,
        'sealed_primary': 'semantic-krr-bge',
        'vector_identity': None if vector_document is None else vector_document['identity'],
        'selected_count': len(output.selection['selected_ids']),
    }
    predictions = {
        'schema_version': config['output_schema']['submission_predictions'],
        'kind': 'Change 07 exploratory alternative predictions',
        'candidate_id': candidate['id'],
        'training_ids': list(output.train_ids),
        'prediction_ids': list(output.predict_ids),
        'utilities': output.utilities,
        'selected_ids': list(output.selection['selected_ids']),
        'priority': [[identity, value] for identity, value in sorted(priorities.items())],
        'selection': output.selection,
        'info': output.info,
        'final_performance': 'unknown for hidden split',
        'private_performance': 'unknown',
        'exploratory_off_protocol': True,
    }
    write_json(out / 'configuration.json', configuration, config)
    write_json(out / 'predictions.json', predictions, config)
    atomic_write(out / 'submission.csv', csv_bytes, config)
    validation = validate_submission(config, out, expected_candidate=candidate)
    write_json(out / 'validation.json', validation, config)
    provenance = {
        'schema_version': config['output_schema']['submission_provenance'],
        'kind': 'Change 07 exploratory alternative provenance',
        'candidate_id': candidate['id'],
        'input_checksums': {name: sha256(path) for name, path in INPUTS.items()},
        'csv_sha256': sha256(out / 'submission.csv'),
        'csv_bytes': (out / 'submission.csv').stat().st_size,
        'validation_sha256': sha256(out / 'validation.json'),
        'training_ids_sha256': fingerprint(list(output.train_ids)),
        'prediction_ids_sha256': fingerprint(list(output.predict_ids)),
        'training_label_fingerprint': fingerprint(
            [list(pair) for pair in sorted(population.labels.items())]),
        'policy': candidate['policy'],
        'required_encoders': candidate['required_encoders'],
        'vector_identity': None if vector_document is None else vector_document['identity'],
        'source': source_identity(),
        'source_dirty_state': dirty_state_fingerprint(),
        'sealed_primary': 'semantic-krr-bge',
        'exploratory_off_protocol': True,
        'final_performance': 'unknown for hidden split',
        'private_performance': 'unknown',
        'kaggle_action': 'none',
    }
    write_json(out / 'provenance.json', provenance, config)
    if not validation['passed']:
        raise RuntimeError(f'{candidate["id"]}: exploratory validation failed')
    return {
        'candidate_id': candidate['id'],
        'csv_path': str(out / 'submission.csv'),
        'csv_sha256': provenance['csv_sha256'],
        'selected': validation['selected'],
        'validation_passed': True,
    }


def main():
    config, _ = load_config(ROOT / 'experiments/finalization.json')
    papers, train_labels = load_train_labels()
    test = load_papers(INPUTS['test_formatted.csv'])
    population = submission_population(papers, test.papers, train_labels)
    records = records_by_id(papers)
    test_records = records_by_id(test.papers)
    fit_papers = tuple(records[identity] for identity in population.fit_ids)
    predict_papers = tuple(test_records[identity] for identity in population.predict_ids)
    accepted = load_verified_references(config)
    classical_config = _classical_config(config)
    semantic_config = accepted['semantic_config']
    ensemble_config = accepted['historical']['config']
    root = ROOT / 'artifacts/change07'

    scored_source = root / 'main-v3/submission'
    scored_target = root / 'submitted/semantic-krr-bge'
    if not (scored_source / 'submission.csv').is_file():
        raise SystemExit('current scored submission.csv is missing')
    scored_target.mkdir(parents=True, exist_ok=True)
    for name in ('submission.csv', 'configuration.json', 'predictions.json',
                 'validation.json', 'provenance.json'):
        shutil.copy2(scored_source / name, scored_target / name)
    write_json(root / 'submitted/user_reported_public_score.json', {
        'candidate_id': 'semantic-krr-bge',
        'submission_csv': str(scored_target / 'submission.csv'),
        'csv_sha256': sha256(scored_target / 'submission.csv'),
        'kaggle_public_score': 0.66303,
        'score_source': 'user-reported',
        'note': 'Public score only; Private remains unknown. No upload performed by this script.',
    }, config)
    print('saved scored submission to', scored_target)

    alternatives = root / 'alternatives'
    vectors = alternatives / 'vectors/index.json'
    pool = PhasePool(
        'submission', all_train_test_titles(papers, test.papers),
        'exploratory-historical-full',
        frozenset(population.fit_ids), frozenset(population.predict_ids))
    material = phase_material(config, semantic_config,
                              accepted['semantic_config_checksum'],
                              accepted['embedding_models'], pool, ['mpnet', 'bge'])
    store, vector_document, _ = ensure_finalization_vectors(
        vectors, pool, material, ['mpnet', 'bge'],
        encoder_factory(accepted['embedding_models'], semantic_config))

    results = []
    historical = candidate_config(config, 'historical-full')
    output = fit_candidate(
        historical,
        FitInputs('submission', fit_papers, predict_papers, population.labels,
                  store, store.identity),
        classical_config, semantic_config, ensemble_config)
    results.append(_bundle(config, accepted, historical, output, population,
                           test_records, alternatives / 'historical-full',
                           vector_document, classical_config, semantic_config,
                           ensemble_config))

    classical = candidate_config(config, 'classical-char')
    output = fit_candidate(
        classical,
        FitInputs('submission', fit_papers, predict_papers, population.labels,
                  None, None),
        classical_config, semantic_config, ensemble_config)
    results.append(_bundle(config, accepted, classical, output, population,
                           test_records, alternatives / 'classical-char',
                           None, classical_config, semantic_config,
                           ensemble_config))

    manifest = {
        'schema_version': 1,
        'kind': 'Change 07 exploratory alternative submissions',
        'sealed_primary': 'semantic-krr-bge',
        'sealed_primary_public_score': 0.66303,
        'public_feedback_used_for_selection': False,
        'kaggle_action': 'none',
        'note': 'These are off-protocol local alternatives. Public leaderboard '
                'feedback must not be used to rewrite the sealed decision or '
                'claim an independent model improvement.',
        'candidates': results,
    }
    write_json(alternatives / 'manifest.json', manifest, config)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
