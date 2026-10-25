"""Isolated deployment-target process. Never used as a development truth API."""
from __future__ import annotations

import argparse
from pathlib import Path
import resource
import time

from ..data import INPUTS, load_papers
from ..finalization.adapters import FitInputs, fit_semantic
from ..finalization.populations import load_train_labels, records_by_id, submission_population
from ..finalization.vectors import (
    PhasePool, all_train_test_titles, encoder_factory, ensure_finalization_vectors,
    load_finalization_vectors, phase_material)
from .config import SelectionError, load_config
from .io import check_destination, protected_roots, read_json, write_json, publish, source_identity
from .references import INCUMBENT_RUN, verified_protocol, verify_incumbent
from .replay import exact_saved_replay


def incumbent_fit(config, checksum, run, *, scope):
    if scope not in ('incumbent-replay', 'generation', 'clean-generation'):
        raise SelectionError('deployment targets unavailable to development/tuning scope')
    run = Path(run)
    if scope in ('generation', 'clean-generation'):
        from .submission import generation_authorization
        generation_authorization(config, checksum, run)
    verified_protocol(config, checksum, run)
    saved = read_json(run / 'incumbent/saved/replay.json')
    if saved.get('passed') is not True:
        raise SelectionError('original-sealed incumbent preflight requires saved replay')
    accepted, final_config, references = verify_incumbent(config)
    candidate = references['incumbent_candidate']
    original_config = read_json(INCUMBENT_RUN / 'submission/configuration.json')
    seal = read_json(INCUMBENT_RUN / 'decision-seal.json')
    # All original-source/configuration/audit checks have passed before opening
    # the deployment-only target mapping. Nothing scores these labels.
    papers, labels = load_train_labels()
    test = load_papers(INPUTS['test_formatted.csv'])
    population = submission_population(papers, test.papers, labels)
    pool = PhasePool('submission', all_train_test_titles(papers, test.papers),
                     seal['scientific_payload_fingerprint'],
                     frozenset(p.id for p in papers), frozenset(p.id for p in test.papers))
    material = phase_material(final_config, accepted['semantic_config'],
                              accepted['semantic_config_checksum'],
                              accepted['embedding_models'], pool, ('bge',))
    extraction = {'encoded_records': 0, 'encoded_shards': 0}
    if scope == 'clean-generation':
        out = run / 'generation/vectors/index.json'
        check_destination(out, run)
        store, vector_document, extraction = ensure_finalization_vectors(
            out, pool, material, ('bge',),
            encoder_factory(accepted['embedding_models'], accepted['semantic_config']),
            protected=protected_roots(), fresh=True)
    else:
        store = load_finalization_vectors(INCUMBENT_RUN / 'submission/vectors/index.json',
                                          pool, material, ('bge',))
    records, test_records = records_by_id(papers), records_by_id(test.papers)
    started, cpu = time.perf_counter(), time.process_time()
    output = fit_semantic(candidate, FitInputs(
        'submission', tuple(records[i] for i in population.fit_ids),
        tuple(test_records[i] for i in population.predict_ids), population.labels,
        store, store.identity), accepted['semantic_config'])
    predictions = {'prediction_ids': list(output.predict_ids),
                   'training_ids': list(output.train_ids), 'utilities': output.utilities,
                   'info': output.info, 'selected_ids': output.selection['selected_ids'],
                   'priority': output.selection['priority']}
    payload, _ = exact_saved_replay(predictions, candidate,
                                    (INCUMBENT_RUN / 'submission/submission.csv').read_bytes())
    predictions['resources'] = {'wall_seconds': time.perf_counter() - started,
                                'cpu_seconds': time.process_time() - cpu,
                                'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                'gain_fits': 1, 'inclusion_fits': 1, 'encodes': 0}
    predictions['source'] = source_identity()
    predictions['accepted_configuration_source'] = original_config['source']
    predictions['vector_identity'] = store.identity
    predictions['vector_payload_identity'] = store.payload_identity
    predictions['extraction'] = extraction
    predictions['new_final_evaluations'] = 0
    directory = run / ('incumbent/fresh' if scope == 'incumbent-replay' else 'generation')
    write_json(directory / 'predictions.json', predictions, run)
    publish(directory / 'submission.csv', payload, run)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=('incumbent-replay', 'generation', 'clean-generation'), required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    config, checksum = load_config(args.config)
    incumbent_fit(config, checksum, args.run, scope=args.scope)


if __name__ == '__main__':
    main()
