"""Six-configuration outer-only fixed comparison with exact fit sharing."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import platform
import resource
import time
from pathlib import Path

from ..data import INPUTS, ROOT, sha256
from ..metric import evaluate
from ..semantic import development_records
from ..splits import fingerprint
from .cache import HistoricalCache, root_identity
from .config import EnsembleError
from .features import view
from .io import check_destination
from .pipeline import fit_all, selection_for
from .predictions import combine, from_saved_classical
from .protocol import load_execution_context


PRIMARY_IDS = (
    'classical-historical-policy', 'bge-only', 'mpnet-only', 'ensemble-full',
    'ensemble-no-authors', 'ensemble-no-lexical')
REFERENCE_IDS = ('accepted-classical', 'accepted-krr-bge')


def _labels(context, ids, stage):
    try:
        return context.guard.labels_for(tuple(ids))
    except Exception as exc:
        raise EnsembleError(f'{stage}: guarded label access failed: {exc}') from exc


def _metrics(labels, selection):
    return evaluate(labels.items(), selection.priority.items()).__dict__.copy()


def _prediction_for(configuration, fit_result, classical_row, outer):
    if configuration['kind'] == 'saved-classical-utilities':
        if classical_row is None:
            raise EnsembleError('classical fixed-policy control lacks saved utilities')
        prediction = from_saved_classical(classical_row, outer_id=outer['id'],
                                          role=outer['role'])
        if list(prediction.ids) != list(outer['validation_ids']):
            raise EnsembleError('classical fixed-policy prediction IDs differ')
        return prediction
    variant = configuration['variant']
    if variant not in fit_result['variants']:
        raise EnsembleError(f'{configuration["id"]}: unknown feature variant')
    component = fit_result['variants'][variant]
    weights = configuration['final_weights']
    return combine({'mpnet': component['mpnet'], 'bge': component['bge']}, weights)


def run_outer(context, outer, store, config, references, *, cache=None, protected=()):
    """Fit/load eight units, evaluate six fixed configurations on one outer."""
    if outer['role'] not in ('development-matched', 'development-general'):
        raise EnsembleError('reserved-final/unknown outer role is not executed')
    if set(outer['train_ids']) & set(outer['validation_ids']):
        raise EnsembleError('outer training/validation overlap')
    if set(outer['train_ids']) & context.reserved or set(outer['validation_ids']) & context.reserved:
        raise EnsembleError('reserved-final record entered an outer')
    training = development_records(context, outer['train_ids'])
    prediction_papers = development_records(context, outer['validation_ids'])
    train_views = tuple(view(p) for p in training)
    predict_views = tuple(view(p) for p in prediction_papers)
    labels = _labels(context, outer['train_ids'], 'outer training')
    if cache is not None:
        cache.check_store(store)
    fit_result = fit_all(train_views, predict_views, labels, store, config,
                         cache=cache, outer=outer, protected=protected,
                         training_papers=training, prediction_papers=prediction_papers)
    classical_rows = {row['outer_id']: row
                      for row in references['reference_streams'][0]['rows']}
    rows = []
    for configuration in config['configurations']:
        prediction = _prediction_for(configuration, fit_result,
                                     classical_rows.get(outer['id']), outer)
        # All selections are constructed before reporting labels are requested.
        selection = selection_for(prediction, config)
        rows.append({
            'config_id': configuration['id'], 'outer_id': outer['id'],
            'role': outer['role'], 'n_training': len(outer['train_ids']),
            'n_validation': len(outer['validation_ids']),
            'configuration': deepcopy(configuration),
            'predictions': prediction.payload(),
            'selection': {
                'policy_family': selection.policy_family,
                'params': selection.params,
                'selected_ids': list(selection.selected_ids),
                'priority': {identity: value for identity, value in
                             sorted(selection.priority.items())},
                'n_selected': selection.n_selected,
                'selection_fraction': selection.selection_fraction,
                'order_field': selection.order_field,
            },
            '_selection_object': selection,
        })
    reporting_labels = _labels(context, outer['validation_ids'], 'outer reporting')
    for row in rows:
        selection = row.pop('_selection_object')
        row['metrics'] = _metrics(reporting_labels, selection)
    return {
        'rows': rows, 'fits': {
            'actual_model_fits': fit_result['actual_model_fits'],
            'loaded_model_units': fit_result['loaded_model_units'],
            'feature_fits': dict(fit_result['feature_fits']),
            'by_component': {'fitted': dict(fit_result['fitted']),
                             'loaded': dict(fit_result['loaded'])},
        },
    }


def _reference_rows(references):
    output = []
    for stream in references['reference_streams']:
        rows = []
        for row in stream['rows']:
            rows.append({
                'stream_id': stream['id'], 'family_id': stream['family_id'],
                'outer_id': row['outer_id'], 'role': row['role'],
                'n_training': row['n_training'], 'n_validation': row['n_validation'],
                'training_ids': list(row['training_ids']),
                'training_fingerprint': row['training_fingerprint'],
                'predictions': deepcopy(row['predictions']),
                'primary_priorities': deepcopy(row['primary_priorities']),
                'primary_metrics': deepcopy(row['primary_metrics']),
                'choice': deepcopy(row.get('choice', {
                    'chosen_hyperparameter': row.get('chosen_hyperparameter'),
                    'chosen_policy_id': row.get('chosen_policy_id'),
                    'chosen_policy_family': row.get('chosen_policy_family'),
                    'chosen_params': row.get('chosen_params')})),
                'preservation': stream['preservation'],
                'qualification': stream['qualification'],
            })
        output.append({'id': stream['id'], 'family_id': stream['family_id'],
                       'means': deepcopy(stream['means']), 'rows': rows,
                       'preservation': stream['preservation'],
                       'qualification': stream['qualification']})
    return output


def run_fixed(context, store, references, config, checksum, cache_directory, *,
              protected=(), fresh=False, progress=None):
    """Run only cached frozen vectors; no encode path or inner tuning exists."""
    if fresh and Path(cache_directory).exists():
        raise EnsembleError('fresh supervised execution requires a new cache destination')
    started, cpu_started = time.perf_counter(), time.process_time()
    source_checks = references['source_checks']
    fixtures = references['fixtures']
    preservation = references['preservation']
    software = {name: version(name) for name in (
        'numpy', 'scipy', 'scikit-learn', 'pandas', 'threadpoolctl',
        'sentence-transformers', 'torch', 'transformers', 'tokenizers')}
    identity = root_identity(config, checksum, references, store, source_checks,
                             fixtures, preservation, software)
    cache = HistoricalCache(cache_directory, identity, config, protected)
    cache.check_store(store)
    outers = {part['id']: part for part in context.manifest['partitions']
              if part['role'] != 'reserved-final'}
    if set(outers) != set(config['outer_order']):
        raise EnsembleError('runner outer partitions differ from the frozen order')
    primary = {name: {'config_id': name, 'outer_results': []} for name in PRIMARY_IDS}
    fit_rows = []
    for outer_id in config['outer_order']:
        if progress:
            progress(f'outer {outer_id}')
        outer = outers[outer_id]
        result = run_outer(context, outer, store, config, references,
                           cache=cache, protected=protected)
        for row in result['rows']:
            primary[row['config_id']]['outer_results'].append(row)
        fit_rows.append({'outer_id': outer_id, **result['fits']})
    complete = all(len(item['outer_results']) == 10 for item in primary.values())
    reference_streams = _reference_rows(references)
    if complete and any(len(stream['rows']) != 10 for stream in reference_streams):
        raise EnsembleError('reference streams lack exact ten rows')
    totals = {
        'actual_model_fits': sum(row['actual_model_fits'] for row in fit_rows),
        'loaded_model_units': sum(row['loaded_model_units'] for row in fit_rows),
        'feature_fits': {name: sum(row['feature_fits'].get(name, 0) for row in fit_rows)
                         for name in ('metadata', 'title_tfidf', 'author_tfidf')},
        'by_component_fitted': {name: sum(row['by_component']['fitted'][name]
                                          for row in fit_rows)
                                for name in fit_rows[0]['by_component']['fitted']} if fit_rows else {},
        'by_component_loaded': {name: sum(row['by_component']['loaded'][name]
                                          for row in fit_rows)
                                for name in fit_rows[0]['by_component']['loaded']} if fit_rows else {},
    }
    if complete and totals['actual_model_fits'] + totals['loaded_model_units'] != 80:
        raise EnsembleError('executed/loaded model units do not equal the declared 80 fits')
    return {
        'schema_version': config['output_schema']['results'],
        'kind': 'historical ensemble fixed development comparison',
        'complete': complete,
        'configuration_checksum': checksum,
        'configuration': deepcopy(config),
        'identity': identity,
        'primary_configurations': list(primary.values()),
        'reference_streams': reference_streams,
        'fit_accounting': {
            'per_outer': fit_rows, 'totals': totals,
            'expected_unique_fits_per_outer': config['coverage']['unique_fits_per_outer'],
            'expected_unique_fits_total': config['coverage']['unique_fits_total'],
            'logical_maximum_fits': config['coverage']['unique_fits_total'],
            'sharing': 'SVR and MPNet inclusion KRR are shared by all feature variants; '
                       'lexical Ridge and BGE mixed KRR have three variants each.',
        },
        'final_performance': 'unmeasured', 'private_performance': 'unknown',
        'public_feedback': 'none used',
        'runtime': {
            'actual_executed_fits': totals['actual_model_fits'],
            'loaded_components': cache.loaded, 'saved_components': cache.saved,
            'feature_fits': totals['feature_fits'],
            'encoding_calls': 0,
            'wall_seconds': time.perf_counter() - started,
            'cpu_seconds': time.process_time() - cpu_started,
            'host_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'memory_method': 'Linux getrusage RUSAGE_SELF ru_maxrss (KiB)',
            'device': 'cpu', 'accelerator_memory': 'not applicable',
            'numeric_threads': config['seeds']['numeric_threads'],
            'blas_threads': config['seeds']['blas_threads'],
            'openmp_threads': config['seeds']['openmp_threads'],
            'hardware': {'platform': platform.platform(), 'machine': platform.machine(),
                         'processor': platform.processor()},
            'kernel_dimension_bound': 1898,
            'input_checksums': {name: sha256(path) for name, path in INPUTS.items()},
            'reference_hashes': {name: reference['sha256']
                                 for name, reference in config['references'].items()},
            'cache_compressed_bytes': sum(path.stat().st_size
                                          for path in Path(cache_directory).glob('*.json')),
            'finished_utc': datetime.now(timezone.utc).isoformat(),
        },
    }


def guarded_run(config, checksum, references_path, cache_directory, out,
                *, protected=(), fresh=False, progress=None):
    """Load verified context/vectors, execute fixed outer comparison, return results."""
    context, store, references, semantic_config, semantic_checksum = load_execution_context(
        config, checksum, references_path)
    results = run_fixed(context, store, references, config, checksum,
                        cache_directory, protected=protected, fresh=fresh,
                        progress=progress)
    results['references'] = references
    results['semantic_configuration_checksum'] = semantic_checksum
    return results


def check_no_encoding(results):
    if results['runtime']['encoding_calls'] != 0:
        raise EnsembleError('unexpected encoder call in fixed execution')
    return True
