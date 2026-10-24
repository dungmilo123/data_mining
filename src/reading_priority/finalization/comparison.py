"""Bounded development comparison, paired diagnostics and report generation."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import json
import math
import platform
import resource
import statistics
import time

from ..data import ROOT, sha256
from ..metric import evaluate
from ..splits import fingerprint
from .adapters import FitInputs, fit_candidate, frozen_development_output
from .config import (FinalizationError, candidate as candidate_config,
                     policy_parameters)
from .io import (dirty_state_fingerprint, preservation_inventory, read_json,
                 source_fingerprint, verify_inventory, write_json, write_markdown)
from .populations import (development_population, load_train_labels,
                          records_by_id)
from .references import load_verified_references


METRICS = ('q', 'r', 'score', 'n_selected', 'selection_fraction',
           'n_worthwhile_recovered')
GEOMETRIES = ('development-matched', 'development-general')
HIGH_VALUE = (4, 5)


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def _sample_sd(values):
    values = list(values)
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _summary(values):
    values = [float(value) for value in values]
    if not values:
        return {'n': 0, 'mean': None, 'sample_sd': None, 'min': None, 'max': None}
    return {'n': len(values), 'mean': _mean(values), 'sample_sd': _sample_sd(values),
            'min': min(values), 'max': max(values)}


def _canonical_key(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def derive_modal_tuple(choices):
    """D2 deterministic mode with selection-fraction and lexical tie-breaks."""
    if not choices:
        raise FinalizationError('cannot derive a mode from no matched choices')
    for choice in choices:
        required = {'complete_tuple', 'selection_fraction', 'canonical_id',
                    'outer_id'}
        if not required.issubset(choice):
            raise FinalizationError(f'matched choice lacks {sorted(required)}')
    counts = Counter(choice['complete_tuple'] for choice in choices)
    best = max(counts.values())
    tied = [key for key, count in counts.items() if count == best]
    ranked = sorted(
        tied,
        key=lambda key: (-max(choice['selection_fraction'] for choice in choices
                              if choice['complete_tuple'] == key),
                         min(choice['canonical_id'] for choice in choices
                             if choice['complete_tuple'] == key)))
    selected = ranked[0]
    return {
        'complete_tuple': selected,
        'frequency': best,
        'matched_choices': deepcopy(choices),
        'frequency_table': {str(key): counts[key] for key in sorted(counts, key=str)},
        'tie_break': ('larger selection fraction then canonical lexical tuple ID'
                      if len(tied) > 1 else 'unique mode'),
        'selected_selection_fraction': max(
            choice['selection_fraction'] for choice in choices
            if choice['complete_tuple'] == selected),
    }


def _classical_choices(accepted):
    chosen = []
    for row in accepted['classical']['comparator']['outer_results']:
        if row['role'] != 'development-matched':
            continue
        params = row['chosen_params']
        if row['chosen_policy_family'] == 'top-blend':
            complete = [float(row['chosen_hyperparameter']), 'top-blend',
                        str(params['fraction']), float(params['alpha'])]
            fraction = float(params['fraction'])
        else:
            complete = [float(row['chosen_hyperparameter']),
                        row['chosen_policy_family'], str(params)]
            fraction = float(params.get('fraction', 0.0)) if isinstance(
                params.get('fraction', 0.0), (int, float, str)) else 0.0
        chosen.append({
            'outer_id': row['outer_id'],
            'complete_tuple': tuple(complete),
            'canonical_id': _canonical_key(complete),
            'selection_fraction': fraction,
            'source_policy_id': row['chosen_policy_id'],
        })
    return chosen


def _semantic_choices(accepted):
    chosen = []
    for row in accepted['semantic']['outer_results']:
        if row['role'] != 'development-matched':
            continue
        choice = row['choice']
        parameters = choice['parameters']
        params = choice['params']
        complete = [int(parameters['alpha']), int(parameters['gamma']),
                    choice['policy_family'], str(params['fraction'])]
        if choice['policy_family'] == 'top-blend':
            complete.append(float(params['alpha']))
        chosen.append({
            'outer_id': row['outer_id'],
            'complete_tuple': tuple(complete),
            'canonical_id': _canonical_key(complete),
            'selection_fraction': float(params['fraction']),
            'source_policy_id': choice['policy_id'],
        })
    return chosen


def assert_modal_tuples(config, accepted):
    classical_choices = _classical_choices(accepted)
    semantic_choices = _semantic_choices(accepted)
    classical = derive_modal_tuple(classical_choices)
    semantic = derive_modal_tuple(semantic_choices)
    classical_candidate = candidate_config(config, 'classical-char')
    semantic_candidate = candidate_config(config, 'semantic-krr-bge')
    expected_classical = (float(classical_candidate['hyperparameter']), 'top-blend',
                          str(classical_candidate['policy']['fraction']),
                          float(classical_candidate['policy']['alpha']))
    expected_semantic = (
        int(semantic_candidate['gain_parameters']['alpha']),
        int(semantic_candidate['gain_parameters']['gamma']), 'top-blend',
        str(semantic_candidate['policy']['fraction']),
        float(semantic_candidate['policy']['alpha']))
    if tuple(classical['complete_tuple']) != expected_classical:
        raise FinalizationError(
            f'derived classical modal tuple {classical["complete_tuple"]!r} differs '
            f'from frozen tuple {expected_classical!r}')
    if tuple(semantic['complete_tuple']) != expected_semantic:
        raise FinalizationError(
            f'derived semantic modal tuple {semantic["complete_tuple"]!r} differs '
            f'from frozen tuple {expected_semantic!r}')
    if classical['frequency'] != config['expected_modal_counts']['classical-char']:
        raise FinalizationError('classical modal frequency differs from accepted evidence')
    if semantic['frequency'] != config['expected_modal_counts']['semantic-krr-bge']:
        raise FinalizationError('semantic modal frequency differs from accepted evidence')
    return json.loads(json.dumps({'classical-char': classical,
                                  'semantic-krr-bge': semantic}, sort_keys=True))


def prepare(config, config_checksum, run):
    from .config import BOUNDARY_DOCUMENTATION
    before = preservation_inventory(config)
    accepted = load_verified_references(config)
    modal = assert_modal_tuples(config, accepted)
    after = preservation_inventory(config)
    verification = verify_inventory(before, config)
    if not verification['passed']:
        raise FinalizationError(
            f'protected evidence changed during preparation: {verification["changed"][:5]}')
    references = {
        'schema_version': config['output_schema']['references'],
        'kind': 'Change 07 immutable accepted references',
        'protocol_version': config['protocol_version'],
        'configuration_checksum': config_checksum,
        'configuration': deepcopy(config),
        'reference_files': accepted['reference_files'],
        'accepted_identities': deepcopy(config['accepted_identities']),
        'protocol_checks': deepcopy(accepted['protocol_checks']),
        'original_protocol_hashes': {
            'foundation_config': sha256(ROOT / 'experiments/foundation.json'),
            'foundation_manifest': config['references']['foundation_manifest']['sha256'],
            'classical_config': config['references']['classical_config']['sha256'],
            'semantic_config': config['references']['semantic_config']['sha256'],
            'ensemble_config': config['references']['ensemble_config']['sha256'],
        },
        'accepted_means': {
            'classical': accepted['classical']['comparator']['means'],
            'semantic': accepted['semantic']['means'],
            'historical-bge': accepted['historical']['streams']['bge-only']['means'],
            'historical-full': accepted['historical']['streams']['ensemble-full']['means'],
        },
        'classical_evidence': {
            'family_id': accepted['classical']['comparator']['family_id'],
            'outer_results': deepcopy(accepted['classical']['comparator']['outer_results'])},
        'semantic_evidence': deepcopy(accepted['semantic']),
        'historical_evidence': {
            key: {'means': deepcopy(value['means']),
                  'configuration': deepcopy(value['configuration'])}
            for key, value in accepted['historical']['streams'].items()},
        'acceptance_identities': {
            'semantic_complete': accepted['acceptance']['semantic_acceptance']['complete'],
            'ensemble_complete': accepted['acceptance']['ensemble_acceptance']['complete'],
            'abstracts_complete': accepted['acceptance']['abstracts_acceptance']['complete'],
            'enriched_complete': accepted['acceptance']['enriched_acceptance']['complete'],
            'enriched_outcome': accepted['acceptance']['enriched_analysis']['decision'][
                'overall_outcome'],
        },
        'embeddings': {
            'identity': accepted['embedding_store'].identity,
            'payload_identity': accepted['embedding_store'].payload_identity,
            'records': len(accepted['embedding_store'].pool.ids),
            'encoders': sorted(accepted['embedding_store']._matrices),
        },
        'preservation': before,
        'source': dirty_state_fingerprint(),
        'lock_sha256': sha256(ROOT / 'uv.lock'),
        'software': {'python': platform.python_version(),
                     'platform': platform.platform()},
        'modal_derivation': modal,
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'public_feedback_used': False,
    }
    candidates = {
        'schema_version': config['output_schema']['candidates'],
        'kind': 'Change 07 closed candidate registry',
        'configuration_checksum': config_checksum,
        'configuration': deepcopy(config),
        'candidates': deepcopy(config['candidates']),
        'modal_derivation': modal,
        'decision_rules': deepcopy(config['decision_rules']),
        'audit_rules': deepcopy(config['audit_rules']),
        'phase_populations': deepcopy(config['populations']),
        'boundary_documentation': deepcopy(BOUNDARY_DOCUMENTATION),
        'command_contract': deepcopy(config['command_contract']),
        'source': dirty_state_fingerprint(),
        'lock_sha256': sha256(ROOT / 'uv.lock'),
    }
    for name, document in (('references.json', references),
                           ('preservation.json', before),
                           ('candidates.json', candidates)):
        path = run / name
        if path.exists():
            if read_json(path) != document:
                raise FinalizationError(
                    f'prepare replay differs at {path}; use a fresh namespace')
        else:
            write_json(path, document, config)
    return references, modal


def _development_truth(context, ids):
    return context.guard.labels_for(ids)


def _row_metrics(output, truth):
    priority = dict(output.selection['priority'])
    if set(priority) != set(output.predict_ids):
        raise FinalizationError('selection priorities do not cover the prediction IDs')
    return evaluate(list(truth.items()), list(priority.items())).__dict__


def _diagnostics(output, truth, records):
    ids = tuple(output.predict_ids)
    priority = dict(output.selection['priority'])
    selected = {identity for identity in ids if priority[identity] > 0}
    excluded = set(ids) - selected
    labels = {identity: truth[identity] for identity in ids}
    rating_counts = Counter(labels.values())
    selected_counts = Counter(labels[i] for i in selected)
    excluded_counts = Counter(labels[i] for i in excluded)
    high_denominator = sum(rating_counts[r] for r in HIGH_VALUE)
    high_excluded = sum(excluded_counts[r] for r in HIGH_VALUE)
    venues = defaultdict(lambda: {'n': 0, 'selected': 0, 'recovered': 0,
                                  'rating1_included': 0, 'rating4_excluded': 0,
                                  'rating5_excluded': 0})
    for identity in ids:
        venue = records[identity].venue
        item = venues[venue]
        item['n'] += 1
        label = labels[identity]
        if identity in selected:
            item['selected'] += 1
            item['recovered'] += label > 1
            item['rating1_included'] += label == 1
        if identity in excluded and label == 4:
            item['rating4_excluded'] += 1
        if identity in excluded and label == 5:
            item['rating5_excluded'] += 1

    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    def examples(predicate):
        return sorted(identity for identity in ids if predicate(identity))[:5]

    lics_high = examples(lambda identity: records[identity].venue == 'lics'
                         and identity in excluded and labels[identity] in HIGH_VALUE)
    return {
        'split_id': output.info.get('split_id'),
        'role': output.info.get('role'),
        'n': len(ids),
        'n_selected': len(selected),
        'n_excluded': len(excluded),
        'rating_counts': {str(rating): rating_counts[rating] for rating in range(1, 6)},
        'rating1_included': selected_counts[1],
        'rating1_inclusion_rate': rate(selected_counts[1], rating_counts[1]),
        'false_exclusions': {str(rating): excluded_counts[rating]
                             for rating in range(2, 6)},
        'false_exclusion_denominators': {str(rating): rating_counts[rating]
                                         for rating in range(2, 6)},
        'rating4_false_exclusion_rate': rate(excluded_counts[4], rating_counts[4]),
        'rating5_false_exclusion_rate': rate(excluded_counts[5], rating_counts[5]),
        'rating45_false_exclusion_rate': rate(high_excluded, high_denominator),
        'rating45_denominator': high_denominator,
        'venues': {name: dict(value) for name, value in sorted(venues.items())},
        'examples': {
            'rating1_included': examples(lambda identity: labels[identity] == 1
                                         and identity in selected),
            'high_value_false_excluded': examples(
                lambda identity: identity in excluded and labels[identity] in HIGH_VALUE),
            'lics_high_value_false_excluded': lics_high,
        },
    }


def _aggregate_rates(splits, key, denominator_key=None):
    values = []
    for split in splits:
        value = split.get(key)
        if value is not None:
            values.append(value)
    return {'n_defined': len(values), 'mean': _mean(values) if values else None,
            'sample_sd': _sample_sd(values) if values else None,
            'defined_values': values}


def _unique_appearances(splits, records, venue=None):
    seen = set()
    appearances = 0
    for split in splits:
        for identity in split['_ids']:
            if records[identity].venue != venue and venue is not None:
                continue
            appearances += 1
            seen.add(identity)
    return {'appearances': appearances, 'unique': len(seen)}


def candidate_diagnostics(rows, records):
    result = {}
    for geometry in GEOMETRIES:
        splits = [row['diagnostics'] for row in rows if row['role'] == geometry]
        if not splits:
            raise FinalizationError(f'no {geometry} rows for diagnostics')
        result[geometry] = {
            'splits': deepcopy(splits),
            'rating1_inclusion_rate': _aggregate_rates(splits, 'rating1_inclusion_rate'),
            'rating4_false_exclusion_rate': _aggregate_rates(
                splits, 'rating4_false_exclusion_rate'),
            'rating5_false_exclusion_rate': _aggregate_rates(
                splits, 'rating5_false_exclusion_rate'),
            'rating45_false_exclusion_rate': _aggregate_rates(
                splits, 'rating45_false_exclusion_rate'),
            'appearance_counts': {
                'all': _unique_appearances(splits, records),
                'lics': _unique_appearances(splits, records, 'lics'),
            },
            'venue_unique': {
                venue: _unique_appearances(splits, records, venue)
                for venue in sorted({value.venue for value in records.values()})},
        }
    return result


def _candidate_summary(rows, geometry, key='frozen_metrics'):
    selected = [row for row in rows if row['role'] == geometry]
    if len(selected) != 5:
        raise FinalizationError(f'{geometry} must contain exactly five partitions')
    summary = {metric: _summary(row[key][metric] for row in selected)
               for metric in METRICS}
    summary['splits'] = [{'split_id': row['outer_id'], **row[key]} for row in selected]
    return summary


def paired_differences(rows_by_candidate):
    result = {}
    names = list(rows_by_candidate)
    for left, right in combinations(names, 2):
        label = f'{left}-minus-{right}'
        result[label] = {}
        for geometry in GEOMETRIES:
            left_rows = {row['outer_id']: row for row in rows_by_candidate[left]
                         if row['role'] == geometry}
            right_rows = {row['outer_id']: row for row in rows_by_candidate[right]
                          if row['role'] == geometry}
            ids = sorted(set(left_rows) & set(right_rows))
            values = [left_rows[i]['frozen_metrics']['score']
                      - right_rows[i]['frozen_metrics']['score'] for i in ids]
            if not values:
                result[label][geometry] = {
                    'per_split': [], 'mean': None, 'sample_sd': None,
                    'min': None, 'max': None, 'positive': 0, 'negative': 0,
                    'zero': 0, 'n': 0,
                    'interpretation': 'no aligned split rows'}
                continue
            result[label][geometry] = {
                'per_split': [{'split_id': identity, 'delta': delta}
                              for identity, delta in zip(ids, values)],
                'mean': _mean(values), 'sample_sd': _sample_sd(values),
                'min': min(values), 'max': max(values),
                'positive': sum(value > 0 for value in values),
                'negative': sum(value < 0 for value in values),
                'zero': sum(value == 0 for value in values),
                'n': len(values),
                'interpretation': 'descriptive paired difference across overlapping '
                                  'development holdouts; not an independent-sample test',
            }
    return result


def _original_rows(config, accepted, candidate_id):
    if candidate_id == 'classical-char':
        return deepcopy(accepted['classical']['comparator']['outer_results'])
    if candidate_id == 'semantic-krr-bge':
        return deepcopy(accepted['semantic']['outer_results'])
    mapping = {'historical-bge': 'bge-only', 'historical-full': 'ensemble-full'}
    return deepcopy(accepted['historical']['streams'][mapping[candidate_id]][
        'outer_results'])


def _original_metrics(row):
    return row.get('primary_metrics', row.get('metrics'))


def compare(config, config_checksum, run):
    references_path = run / 'references.json'
    candidates_path = run / 'candidates.json'
    if not references_path.is_file() or not candidates_path.is_file():
        raise FinalizationError('compare requires prepared references/candidates')
    references = read_json(references_path)
    if (references.get('configuration_checksum') != config_checksum
            or references.get('configuration') != config):
        raise FinalizationError('prepared reference/configuration identity drift')
    accepted = load_verified_references(config)
    modal = assert_modal_tuples(config, accepted)
    if references.get('modal_derivation') != modal:
        raise FinalizationError('modal tuple derivation drifted after preparation')
    papers, train_labels = load_train_labels()
    records = records_by_id(papers)
    partitions = {part['id']: part for part in accepted['context'].manifest['partitions']
                  if part['role'] != 'reserved-final'}
    if list(partitions) != config['outer_order']:
        raise FinalizationError('development partition order differs from frozen order')
    vector_store = accepted['embedding_store']
    accepted_context = accepted['context']
    classical_config = _load_classical_config(config)
    rows_by_candidate = {}
    original_by_candidate = {}
    fit_records = []
    started, cpu_started = time.perf_counter(), time.process_time()
    for candidate in config['candidates']:
        candidate_id = candidate['id']
        frozen_outputs = frozen_development_output(config, candidate_id, accepted)
        frozen_rows = []
        for outer_id in config['outer_order']:
            population = development_population(
                accepted_context.manifest, papers, train_labels, outer_id)
            output = frozen_outputs.get(outer_id)
            fitted = False
            if output is None:
                train_papers = tuple(records[i] for i in population.fit_ids)
                predict_papers = tuple(records[i] for i in population.predict_ids)
                fit_started = time.perf_counter()
                fit_peak_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                output = fit_candidate(
                    candidate,
                    FitInputs('development', train_papers, predict_papers,
                              population.labels, vector_store, vector_store.identity),
                    classical_config, accepted['semantic_config'],
                    accepted['historical']['config'])
                fitted = True
                fit_records.append({
                    'candidate_id': candidate_id, 'outer_id': outer_id,
                    'phase': 'development', 'fitted': True,
                    'wall_seconds': time.perf_counter() - fit_started,
                    'host_peak_rss_kib_delta': max(
                        0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        - fit_peak_before),
                    'required_encoders': candidate['required_encoders'],
                })
            else:
                fit_records.append({
                    'candidate_id': candidate_id, 'outer_id': outer_id,
                    'phase': 'development', 'fitted': False,
                    'wall_seconds': 0.0, 'required_encoders': candidate['required_encoders'],
                })
            if tuple(output.predict_ids) != tuple(population.predict_ids):
                raise FinalizationError(
                    f'{candidate_id}/{outer_id}: prediction boundary drift')
            truth = _development_truth(accepted_context, population.predict_ids)
            metrics = _row_metrics(output, truth)
            diagnostics = _diagnostics(output, truth, records)
            diagnostics['split_id'] = outer_id
            diagnostics['role'] = partitions[outer_id]['role']
            diagnostics['_ids'] = list(population.predict_ids)
            frozen_rows.append({
                'candidate_id': candidate_id, 'outer_id': outer_id,
                'role': partitions[outer_id]['role'],
                'n_training': len(population.fit_ids),
                'n_validation': len(population.predict_ids),
                'frozen_metrics': metrics,
                'selection': deepcopy(output.selection),
                'utilities': deepcopy(output.utilities),
                'info': deepcopy(output.info),
                'diagnostics': diagnostics,
                'reused': 'fitted' if fitted else output.info.get('reused'),
            })
        original_rows = _original_rows(config, accepted, candidate_id)
        original_rows = [{'outer_id': row['outer_id'], 'role': row['role'],
                          'metrics': _original_metrics(row)}
                         for row in original_rows]
        rows_by_candidate[candidate_id] = frozen_rows
        original_by_candidate[candidate_id] = original_rows
    paired = paired_differences(rows_by_candidate)
    diagnostics = {candidate_id: candidate_diagnostics(rows, records)
                   for candidate_id, rows in rows_by_candidate.items()}
    resources = {
        'schema_version': config['output_schema']['resources'],
        'kind': 'Change 07 fixed-fit resources',
        'wall_seconds': time.perf_counter() - started,
        'cpu_seconds': time.process_time() - cpu_started,
        'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
        'fixed_fits': fit_records,
        'fit_count': sum(record['fitted'] for record in fit_records),
        'scope': 'one fixed deployment tuple per candidate on unchanged '
                 'development partitions; no search matrix',
        'historical_matrix_costs': {
            'change03': _runtime_summary(
                read_json(ROOT / 'artifacts/change03/cache-v2/results.json')),
            'change04': _runtime_summary(
                read_json(ROOT / 'artifacts/change04/final/results.json')),
            'change06': _runtime_summary(
                read_json(ROOT / 'artifacts/change06/pilot/results.json')),
        },
        'cost_scope_note': 'Historical matrix costs cover complete experiments, not '
                           'single deployable-model inference; fixed-fit costs are '
                           'reported separately.',
    }
    results = {
        'schema_version': config['output_schema']['development_results'],
        'kind': 'Change 07 frozen development comparison rows',
        'configuration_checksum': config_checksum,
        'configuration': deepcopy(config),
        'modal_derivation': modal,
        'complete': True,
        'candidates': frozen_rows_by_candidate(rows_by_candidate),
        'original': original_by_candidate,
        'fit_count': resources['fit_count'],
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'public_feedback_used': False,
    }
    comparison = {
        'schema_version': config['output_schema']['comparison'],
        'kind': 'Change 07 bounded development comparison',
        'configuration_checksum': config_checksum,
        'configuration': deepcopy(config),
        'complete': True,
        'candidates': {
            candidate_id: {
                'original': {geometry: _candidate_summary(
                    [{'outer_id': row['outer_id'], 'role': row['role'],
                      'frozen_metrics': row['metrics']}
                     for row in original_by_candidate[candidate_id]], geometry,
                    key='frozen_metrics') for geometry in GEOMETRIES},
                'frozen': {geometry: _candidate_summary(rows, geometry)
                           for geometry in GEOMETRIES},
                'diagnostics': diagnostics[candidate_id],
            }
            for candidate_id, rows in rows_by_candidate.items()
        },
        'paired': paired,
        'resources': resources,
        'overlap': 'Development holdouts overlap (28-63 records pairwise); paired '
                   'differences are descriptive, not independent observations.',
        'selection_disclosure': 'All frozen rows are post-selection reused-development '
                                'evidence; modal tuple selection and family selection '
                                'are optimistic.',
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
    }
    errors = {
        'schema_version': config['output_schema']['errors'],
        'kind': 'Change 07 development diagnostics and examples',
        'configuration_checksum': config_checksum,
        'candidates': {
            candidate_id: {
                'policy': candidate_config(config, candidate_id)['policy'],
                'policy_semantics': candidate_config(config, candidate_id)['policy_semantics'],
                'diagnostics': diagnostics[candidate_id],
            } for candidate_id in rows_by_candidate},
        'notes': 'Appearance counts and unique-paper counts are separate. Null strata '
                 'remain null and are omitted from rate means. Reserved records were '
                 'never scored or used as examples.',
    }
    write_json(run / 'development/results.json', results, config)
    write_json(run / 'comparison.json', comparison, config)
    write_json(run / 'errors.json', errors, config)
    write_json(run / 'resources.json', resources, config)
    write_markdown(run / 'comparison.md', render_comparison(comparison), config)
    return comparison


def _load_classical_config(config):
    from ..classical import load_config as load_classical
    return load_classical(
        ROOT / config['references']['classical_config']['path'])[0]


def _runtime_summary(document):
    runtime = document.get('runtime', {})
    return {name: runtime.get(name) for name in (
        'wall_seconds', 'cpu_seconds', 'host_peak_rss_kib',
        'actual_executed_fits', 'logical_maximum_fits', 'memory_method')}


def frozen_rows_by_candidate(rows_by_candidate):
    return {candidate_id: [
        {key: deepcopy(value) for key, value in row.items() if key != 'diagnostics'}
        for row in rows] for candidate_id, rows in rows_by_candidate.items()}


def _metric_line(summary):
    return (f"{summary['mean']:.6f} ± {summary['sample_sd']:.6f} "
            f"[{summary['min']:.6f}, {summary['max']:.6f}]")


def render_comparison(comparison):
    lines = ['# Change 07 bounded development comparison', '',
             'Frozen deployment tuples are evaluated on the unchanged ten development '
             'partitions. Original rows retain their fold-adaptive accepted policies. '
             'Both tables reuse overlapping development holdouts and are optimistic; '
             'they are not independent or final estimates.', '',
             '## Frozen deployment tuples (matched)', '',
             '| Candidate | Q mean | R mean | Score mean ± sample SD [min, max] | Selected fraction |',
             '|---|---:|---:|---:|---:|']
    for candidate_id, item in comparison['candidates'].items():
        matched = item['frozen']['development-matched']
        lines.append(
            f"| {candidate_id} | {matched['q']['mean']:.6f} | {matched['r']['mean']:.6f} "
            f"| {_metric_line(matched['score'])} | "
            f"{matched['selection_fraction']['mean']:.4f} |")
    lines += ['', '## Frozen deployment tuples (general diagnostic)', '',
              '| Candidate | Q mean | R mean | Score mean ± sample SD [min, max] | Selected fraction |',
              '|---|---:|---:|---:|---:|']
    for candidate_id, item in comparison['candidates'].items():
        general = item['frozen']['development-general']
        lines.append(
            f"| {candidate_id} | {general['q']['mean']:.6f} | {general['r']['mean']:.6f} "
            f"| {_metric_line(general['score'])} | "
            f"{general['selection_fraction']['mean']:.4f} |")
    lines += ['', '## Original accepted procedures (matched)', '',
              '| Candidate | Score mean ± sample SD [min, max] |',
              '|---|---:|']
    for candidate_id, item in comparison['candidates'].items():
        matched = item['original']['development-matched']
        lines.append(f"| {candidate_id} | {_metric_line(matched['score'])} |")
    lines += ['', '## Paired frozen score differences', '',
              '| Contrast | Geometry | Mean | Sample SD | Positive/Negative/Zero |',
              '|---|---|---:|---:|---:|']
    for label, value in comparison['paired'].items():
        for geometry in GEOMETRIES:
            item = value[geometry]
            lines.append(
                f"| {label} | {geometry.replace('development-', '')} | "
                f"{item['mean']:+.6f} | {item['sample_sd']:.6f} | "
                f"{item['positive']}/{item['negative']}/{item['zero']} |")
    lines += ['', '## High-value false-exclusion diagnostics (matched mean)', '',
              '| Candidate | Rating 4 | Rating 5 | Combined 4-5 | Rating-1 inclusion |',
              '|---|---:|---:|---:|---:|']
    for candidate_id, item in comparison['candidates'].items():
        diagnostic = item['diagnostics']['development-matched']
        def rate(key):
            value = diagnostic[key]['mean']
            return 'null' if value is None else f'{value:.4f}'
        lines.append(
            f"| {candidate_id} | {rate('rating4_false_exclusion_rate')} "
            f"| {rate('rating5_false_exclusion_rate')} "
            f"| {rate('rating45_false_exclusion_rate')} "
            f"| {rate('rating1_inclusion_rate')} |")
    lines += ['', '## Policies, overlap and cost', '',
              'Policies, rounding, clipping and ordering are listed in '
              '`errors.json` and `candidates.json`. The six paired contrasts align '
              'identical split IDs; no pooled ranking or significance claim is made. '
              'Fixed-fit costs are reported separately from prior complete-matrix costs '
              'in `resources.json`.', '']
    return '\n'.join(lines)


def replay_frozen_rows(config, run):
    """Offline parity check of every declared development setting.

    Saved accepted rows are re-applied to their frozen policy; only the two
    semantic rows whose accepted fold choice differs from the frozen tuple are
    re-fitted.  No final/test identity is read and no alternative tuple is
    evaluated.
    """
    results_path = run / 'development/results.json'
    if not results_path.is_file():
        raise FinalizationError('pre-final replay requires development results')
    stored = read_json(results_path)
    accepted = load_verified_references(config)
    papers, train_labels = load_train_labels()
    records = records_by_id(papers)
    vector_store = accepted['embedding_store']
    classical_config = _load_classical_config(config)
    stored_rows = {
        (row['candidate_id'], row['outer_id']): row
        for row in (item for rows in stored['candidates'].values() for item in rows)}
    checks = {}
    recent_fits = 0
    for candidate in config['candidates']:
        candidate_id = candidate['id']
        frozen_outputs = frozen_development_output(config, candidate_id, accepted)
        candidate_checks = []
        for outer_id in config['outer_order']:
            population = development_population(
                accepted['context'].manifest, papers, train_labels, outer_id)
            expected = stored_rows.get((candidate_id, outer_id))
            if expected is None:
                raise FinalizationError(
                    f'{candidate_id}/{outer_id}: missing stored parity row')
            output = frozen_outputs.get(outer_id)
            if output is None:
                train_papers = tuple(records[i] for i in population.fit_ids)
                predict_papers = tuple(records[i] for i in population.predict_ids)
                output = fit_candidate(
                    candidate,
                    FitInputs('development', train_papers, predict_papers,
                              population.labels, vector_store, vector_store.identity),
                    classical_config, accepted['semantic_config'],
                    accepted['historical']['config'])
                recent_fits += 1
            stored_priority = [[identity, value] for identity, value
                               in expected['selection']['priority']]
            actual_priority = [[identity, value] for identity, value
                               in output.selection['priority']]
            truth = accepted['context'].guard.labels_for(population.predict_ids)
            actual_metrics = _row_metrics(output, truth)
            exact = (stored_priority == actual_priority
                     and expected['frozen_metrics'] == actual_metrics)
            candidate_checks.append({
                'outer_id': outer_id, 'exact': exact,
                'reused': output.info.get('reused', 'fitted'),
            })
        checks[candidate_id] = {
            'passed': all(item['exact'] for item in candidate_checks),
            'rows': candidate_checks,
        }
    checked = read_json(run / 'references.json').get('preservation')
    inventory = verify_inventory(checked, config)
    return {
        'schema_version': config['output_schema']['pre_final_checks'],
        'kind': 'Change 07 offline fixed-model parity and preservation check',
        'passed': all(item['passed'] for item in checks.values()) and inventory['passed'],
        'candidates': checks,
        'recent_fits': recent_fits,
        'preservation': inventory,
        'final_or_test_access': False,
        'alternative_tuples_evaluated': False,
    }
