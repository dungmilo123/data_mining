"""Inner-only choices, then A reliability, then paired conditional outer evidence."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import statistics

import numpy as np

from ..data import sha256
from ..metric import evaluate
from ..representation_inclusion.references import replay_unit
from ..splits import fingerprint
from ..validation_reliability.config import GRID, HISTORICAL, OUTERS, ReliabilityError, read_json
from ..validation_reliability.guards import no_predictive_fits
from ..validation_reliability.io import emit
from ..validation_reliability.partitions import load_partitions, overlap_summary
from ..validation_reliability.protocol import verified_choices
from ..validation_reliability.references import verify_references
from ..validation_reliability.statistics import (family_of, paired_bootstrap, summary,
                                                summarize_rows, validate_rows)
from .diagnostics import diagnose_row, evaluate_variant, strata_for
from .models import component, component_path, configuration_id
from .policy import ablations, apply


def config_tie(parameters):
    return (parameters != {'alpha': 1, 'gamma': 2}, -parameters['alpha'],
            parameters['gamma'] != 2, configuration_id(parameters))


def winner(scores):
    if set(scores) != {configuration_id(p) for p in GRID}:
        raise ReliabilityError('tuning requires every sealed conditional grid point')
    best = max(scores.values())
    eligible = [p for p in GRID if scores[configuration_id(p)] >= best - 1e-12]
    return min(eligible, key=config_tie)


def choose(inner_rows):
    expected = {f'{o}-inner-{j}' for o in OUTERS for j in range(3)}
    if len(inner_rows) != 15 or {r['id'] for r in inner_rows} != expected:
        raise ReliabilityError('all fifteen aligned inner partitions are required')
    per_outer = {}
    for outer in OUTERS:
        rows = [r for r in inner_rows if r['id'].startswith(outer + '-inner-')]
        means = {configuration_id(p): statistics.mean(r['scores'][configuration_id(p)] for r in rows) for p in GRID}
        per_outer[outer] = {'configuration': winner(means), 'mean_scores': means}
    counts = Counter(configuration_id(r['configuration']) for r in per_outer.values())
    maximum = max(counts.values())
    eligible = [p for p in GRID if counts[configuration_id(p)] == maximum]
    means = {configuration_id(p): statistics.mean(r['scores'][configuration_id(p)] for r in inner_rows) for p in GRID}
    best = max(means[configuration_id(p)] for p in eligible)
    deployment = min([p for p in eligible if means[configuration_id(p)] >= best - 1e-12], key=config_tie)
    return {'per_outer': per_outer, 'deployment': deployment, 'mode_counts': dict(sorted(counts.items())),
            'all_fifteen_means': means}


def fit_inner(config, protocol, freeze, bundle, records, run, stop_after=None):
    committed, reused, paths = 0, 0, []
    for record in [p for p in records if p['role'] == 'inner']:
        for head, parameters in [('p', {}), *(('c', p) for p in GRID)]:
            payload, fresh = component(bundle, record, head, parameters, protocol, freeze, run, fit_allowed=True)
            path = component_path(run, record, head, parameters)
            paths.append(str(path.relative_to(run)))
            committed += int(fresh)
            reused += int(not fresh)
            if stop_after is not None and committed >= stop_after:
                return {'state': 'interrupted-after-committed-model-unit', 'committed': committed, 'reused': reused}
    if len(paths) != 105:
        raise ReliabilityError('inner fitting must produce exactly 15 p + 90 c units')
    document = {'protocol_identity': protocol['identity'], 'freeze_identity': freeze['identity'],
                'units': {path: sha256(run / path) for path in paths}, 'expected_units': 105,
                'inner_g_fits': 0, 'encodes': 0}
    emit(run / 'inner-units.json', document, run)
    return {'state': 'inner-fit-complete', 'committed': committed, 'reused': reused, 'units': 105}


def tune_inner(config, protocol, freeze, bundle, records, run):
    fitted = read_json(run / 'inner-units.json')
    for path, digest in fitted['units'].items():
        if sha256(run / path) != digest:
            raise ReliabilityError('inner unit checksum drift before tuning')
    rows = []
    with no_predictive_fits():
        for record in [p for p in records if p['role'] == 'inner']:
            inclusion, _ = component(bundle, record, 'p', {}, protocol, freeze, run, fit_allowed=False)
            truth = bundle.labels_for(record['validation_ids'])
            scores = {}
            for parameters in GRID:
                conditional, _ = component(bundle, record, 'c', parameters, protocol, freeze, run, fit_allowed=False)
                result = apply(record['validation_ids'], None, inclusion['values'], conditional['values'], 'B3')
                scores[configuration_id(parameters)] = evaluate(list(truth.items()), list(result['priority'].items())).score
            rows.append({'id': record['id'], 'scores': scores})
    result = {'protocol_identity': protocol['identity'], 'freeze_identity': freeze['identity'],
              'partitions': rows, 'tuning_objective': 'B3 canonical score only', 'predictive_fits': 0}
    emit(run / 'inner-results.json', result, run)
    choices = {'protocol_identity': protocol['identity'], 'freeze_identity': freeze['identity'],
               **choose(rows), 'inputs': {'inner-results.json': sha256(run / 'inner-results.json'),
                                          'inner-units.json': sha256(run / 'inner-units.json')},
               'outer_scoring_started': False}
    choices['identity'] = fingerprint(choices)
    emit(run / 'choices.json', choices, run)
    return {'choices_identity': choices['identity'], 'deployment': choices['deployment']}


def incumbent_utilities(bundle, partition, protocol, freeze, run):
    if partition['id'] in HISTORICAL:
        unit = bundle.historical_units[partition['id']]
        replay = replay_unit(unit)
        return list(unit['gain'].expected_gain), list(unit['inclusion'].p_positive), {
            'imported': True, 'source_sha256': unit['sha256'], 'gain_identity': unit['gain_identity'],
            'inclusion_identity': unit['inclusion_identity'], 'replay': replay}
    gain, _ = component(bundle, partition, 'g', {'alpha': 1, 'gamma': 2}, protocol, freeze, run, fit_allowed=True)
    inclusion, _ = component(bundle, partition, 'p', {}, protocol, freeze, run, fit_allowed=True)
    return gain['values'], inclusion['values'], {'imported': False,
        'gain_sha256': sha256(component_path(run, partition, 'g', {'alpha': 1, 'gamma': 2})),
        'inclusion_sha256': sha256(component_path(run, partition, 'p', {}))}


def outer_partitions(bundle, records):
    return [p for p in records if p['role'] != 'inner'] + [bundle.historical_units[i]['partition'] for i in HISTORICAL]


def reliability(config, protocol, freeze, choices, bundle, records, shift, run):
    papers = {p.id: p for p in bundle.scope.papers}
    rows = []
    for partition in outer_partitions(bundle, records):
        ids = partition['validation_ids']
        g, p, lineage = incumbent_utilities(bundle, partition, protocol, freeze, run)
        result = apply(ids, g, p)
        if partition['id'] in HISTORICAL:
            replay = lineage['replay']
            if (result['selected_ids'] != replay['selected_ids']
                    or [[i, value] for i, value in sorted(result['priority'].items())] != replay['priority']):
                raise ReliabilityError('historical A mask/order/priority failed exact accepted replay')
        truth = bundle.labels_for(ids)
        rows.append({'id': partition['id'], 'family': family_of(partition['id']), 'ids': ids,
                     'truth': truth, 'g': g, 'p': p, 'lineage': lineage,
                     'variants': {'A': evaluate_variant(ids, truth, result, papers, shift)}})
    expected = OUTERS + HISTORICAL
    document = {'protocol_identity': protocol['identity'], 'freeze_identity': freeze['identity'],
                'choices_identity': choices['identity'], 'partitions': rows,
                'summary': summarize_rows(rows, expected, ('A',)),
                'overlap': {family: overlap_summary([p for p in outer_partitions(bundle, records)
                                                    if family_of(p['id']) == family])
                            for family in ('test-aware', 'matched', 'general')},
                'private_performance': 'unknown', 'new_final_evaluations': 0}
    emit(run / 'reliability.json', document, run)
    # The optional simulation is unnecessary if the primary A-only spread already
    # exceeds the historical small gains. This predeclared option cannot qualify.
    spread = document['summary']['families']['test-aware']['A']['metrics']['score']['sample_sd']
    omission = {'executed': False, 'qualifying': False, 'test_aware_A_score_sample_sd': spread,
                'reason': 'Primary 298-paper composition dispersion is reported directly; a reduced-1600-training simulation adds a geometry confound.',
                'evidence': 'reliability.json', 'historical_small_gain_range': [0.003, 0.005]}
    emit(run / 'simulation-omission.json', omission, run)
    return {'state': 'A-only-reliability-complete', 'families': {
        f: document['summary']['families'][f]['A']['metrics']['score'] for f in ('test-aware', 'matched', 'general')}}


def compare(config, protocol, freeze, choices, bundle, records, shift, run):
    baseline = read_json(run / 'reliability.json')
    if baseline['choices_identity'] != choices['identity']:
        raise ReliabilityError('A-only reliability must follow the same inner choice seal')
    a_rows = {r['id']: r for r in baseline['partitions']}
    papers = {p.id: p for p in bundle.scope.papers}
    rows, nested = [], []
    for partition in outer_partitions(bundle, records):
        previous = a_rows[partition['id']]
        ids, truth = partition['validation_ids'], previous['truth']
        if ids != previous['ids'] or truth != bundle.labels_for(ids):
            raise ReliabilityError('outer paired ID/truth alignment drift')
        g, p = previous['g'], previous['p']
        parameters = choices['deployment']
        conditional, _ = component(bundle, partition, 'c', parameters, protocol, freeze, run, fit_allowed=True)
        c = conditional['values']
        outputs = ablations(ids, g, p, c)
        if outputs['A'] != {key: previous['variants']['A'][key] for key in outputs['A']}:
            raise ReliabilityError('conditional comparison changed the incumbent policy')
        row = {'id': partition['id'], 'family': family_of(partition['id']), 'ids': ids,
               'truth': truth, 'g': g, 'p': p, 'c': c,
               'e': (np.asarray(p) * np.clip(c, 0, 1)).tolist(),
               'conditional_parameters': parameters,
               'conditional_unit_sha256': sha256(component_path(run, partition, 'c', parameters)),
               'stratum_ids': strata_for(ids, papers, shift),
               'variants': {v: evaluate_variant(ids, truth, output, papers, shift) for v, output in outputs.items()}}
        rows.append(row)
        if partition['id'] in OUTERS:
            parameters = choices['per_outer'][partition['id']]['configuration']
            sensitivity, _ = component(bundle, partition, 'c', parameters, protocol, freeze, run, fit_allowed=True)
            nested.append({'id': partition['id'], 'ids': ids, 'parameters': parameters,
                           'variants': {v: evaluate_variant(ids, truth, output, papers, shift) for v, output in
                                        ablations(ids, g, p, sensitivity['values']).items()}})
    validate_rows(rows, OUTERS + HISTORICAL, ('A', 'B1', 'B2', 'B3'))
    index = {'protocol_identity': protocol['identity'], 'freeze_identity': freeze['identity'],
             'choices_identity': choices['identity'], 'partitions': rows, 'nested_sensitivity': nested,
             'components': {str(p.relative_to(run)): sha256(p) for p in sorted((run / 'predictions/components').glob('*.json'))}}
    if len(index['components']) > 135:
        raise ReliabilityError('predictive-fit budget exceeded')
    index['identity'] = fingerprint(index)
    emit(run / 'predictions/index.json', index, run)
    document = {'protocol_identity': protocol['identity'], 'freeze_identity': freeze['identity'],
                'choices_identity': choices['identity'], 'prediction_identity': index['identity'],
                'partitions': rows, 'nested_sensitivity': nested,
                'summary': summarize_rows(rows, OUTERS + HISTORICAL, ('A', 'B1', 'B2', 'B3')),
                'predictive_fit_count': len(index['components']), 'predictive_fit_cap': 135,
                'nested_qualifying': False, 'private_performance': 'unknown'}
    emit(run / 'comparison.json', document, run)
    return {'state': 'paired-outer-comparison-complete', 'predictive_fits': len(index['components']),
            'test_aware_score_deltas': {v: document['summary']['families']['test-aware'][v]['paired_delta']['score']['mean']
                                       for v in ('B1', 'B2', 'B3')}}


def diagnose(config, protocol, run, bundle):
    comparison = read_json(run / 'comparison.json')
    rows = []
    for row in comparison['partitions']:
        titles = [p.title for p in bundle.scope.records(row['ids'])]
        diagnostic = diagnose_row(row)
        diagnostic['bootstrap'] = paired_bootstrap(row['ids'], titles, row['truth'],
            {v: result['priority'] for v, result in row['variants'].items()},
            seed=config['bootstrap']['seed'], replicates=config['bootstrap']['replicates'])
        rows.append(diagnostic)
    document = {'protocol_identity': protocol['identity'], 'comparison_sha256': sha256(run / 'comparison.json'),
                'partitions': rows, 'qualifying': False, 'predictive_fits': 0, 'encodes': 0}
    emit(run / 'diagnostics.json', document, run)
    return {'state': 'diagnostics-complete', 'partitions': len(rows), 'predictive_fits': 0, 'encodes': 0}


def model_stage(stage, config, protocol, freeze, run, partitions, stop_after=None):
    bundle = verify_references()
    records = load_partitions(partitions, bundle, protocol)
    shift = read_json(partitions / 'shift.json')
    if stage == 'fit-conditional':
        return fit_inner(config, protocol, freeze, bundle, records, run, stop_after)
    if stage == 'tune-conditional':
        return tune_inner(config, protocol, freeze, bundle, records, run)
    choices = verified_choices(run, protocol, freeze)
    if stage == 'reliability':
        return reliability(config, protocol, freeze, choices, bundle, records, shift, run)
    if stage == 'compare':
        return compare(config, protocol, freeze, choices, bundle, records, shift, run)
    with no_predictive_fits():
        return diagnose(config, protocol, run, bundle)
