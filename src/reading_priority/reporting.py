"""Paired development tables, title-length ablations and the deployable recommendation."""
from __future__ import annotations

from collections import Counter
import math
import statistics

from .classical import ClassicalError, DEVELOPMENT_ROLES, METRICS, MODEL_ORDER


def _validate_results(results, config):
    if not isinstance(results, dict):
        raise ClassicalError('results must be a JSON object')
    if results.get('schema_version') != config['output_schema']['results_version']:
        raise ClassicalError('results schema version mismatch')
    if results.get('diagnostic_only') is True or results.get('deployable') is False:
        raise ClassicalError('diagnostic or nondeployable results cannot be summarized')
    families = results.get('families')
    if not isinstance(families, list) or len(families) != 15:
        raise ClassicalError('results must contain exactly 15 families')
    if any(not family.get('complete') for family in families):
        raise ClassicalError('results contain incomplete families')
    if [family.get('family_id') for family in families] != [
            f'{model_id}/{feature_id}' for model_id in MODEL_ORDER
            for feature_id in ('word', 'char', 'word-char', 'metadata', 'char-metadata')]:
        raise ClassicalError('results family order/identities differ from the fixed matrix')
    return results


def _describe(values):
    return {'mean': statistics.mean(values),
            'sample_sd': statistics.stdev(values) if len(values) > 1 else 0.0,
            'min': min(values), 'max': max(values), 'n': len(values)}


def _metric_summary(rows):
    return {metric: _describe([row[metric] for row in rows]) for metric in METRICS}


def _rows(family, role):
    return [row for row in family['outer_results'] if row['role'] == role]


def _family_rows(families, role):
    rows = []
    for family in families:
        split_rows = _rows(family, role)
        if not split_rows:
            continue
        rows.append({
            'family_id': family['family_id'], 'model_id': family['model_id'],
            'feature_id': family['feature_id'], 'complete': family['complete'],
            'n_splits': len(split_rows),
            'metrics': _metric_summary([row['primary_metrics'] for row in split_rows]),
            'chosen_hyperparameters': dict(sorted(Counter(
                row['chosen_hyperparameter_key'] for row in split_rows).items())),
            'chosen_policy_ids': dict(sorted(Counter(
                row['chosen_policy_id'] for row in split_rows).items())),
            'chosen_policy_families': dict(sorted(Counter(
                row['chosen_policy_family'] for row in split_rows).items())),
        })
    return rows


def _policy_rows(families, role):
    rows = []
    for family in families:
        split_rows = _rows(family, role)
        if not split_rows:
            continue
        for policy_family in ('all', 'top-gain', 'top-probability', 'top-blend',
                              'probability-threshold'):
            selected = [row['policy_results'][policy_family] for row in split_rows
                        if policy_family in row['policy_results']]
            if not selected:
                continue
            rows.append({
                'family_id': family['family_id'], 'policy_family': policy_family,
                'n_splits': len(selected),
                'config_ids': dict(sorted(Counter(
                    item['config_id'] for item in selected).items())),
                'metrics': _metric_summary([item['metrics'] for item in selected]),
            })
    return rows


def _nested_row(results, role):
    rows = [row for row in results['nested_winner']['outer_results']
            if row['role'] == role]
    if not rows:
        return None
    return {
        'family_id': 'nested-winner', 'n_splits': len(rows),
        'metrics': _metric_summary([row['metrics'] for row in rows]),
        'chosen_families': dict(sorted(Counter(row['family_id'] for row in rows).items())),
    }


def _paired(families, role, other):
    output = []
    for family in families:
        split_rows = _rows(family, role)
        if not split_rows:
            continue
        differences = []
        for row in split_rows:
            if other == 'all':
                reference = row['policy_results']['all']['metrics']
            elif other == 'venue-mean':
                reference = row.get('_venue_mean')
            else:
                raise ClassicalError(f'unknown paired reference {other!r}')
            if reference is None:
                raise ClassicalError(f'{family["family_id"]}: missing {other} reference')
            differences.append({
                'split_id': row['outer_id'],
                **{metric: row['primary_metrics'][metric] - reference[metric]
                   for metric in METRICS},
            })
        output.append({
            'family_id': family['family_id'],
            'reference': 'same-fit all-selected policy' if other == 'all'
                         else 'Change 01 venue-mean diagnostic on the same split',
            'per_split': differences,
            'summary': {metric: _describe([row[metric] for row in differences])
                        for metric in METRICS},
        })
    return output


def _within_feature(families, role):
    output = []
    by_key = {family['family_id']: family for family in families}
    for feature_id in ('word', 'char', 'word-char', 'metadata', 'char-metadata'):
        for left, right in (('binary-logistic', 'gain-ridge'),
                            ('binary-logistic', 'multiclass-logistic'),
                            ('gain-ridge', 'multiclass-logistic')):
            left_family = by_key[f'{left}/{feature_id}']
            right_family = by_key[f'{right}/{feature_id}']
            left_rows = {row['outer_id']: row for row in _rows(left_family, role)}
            right_rows = {row['outer_id']: row for row in _rows(right_family, role)}
            if set(left_rows) != set(right_rows):
                raise ClassicalError(f'{feature_id}: within-feature split alignment failed')
            differences = [{
                'split_id': split_id,
                **{metric: left_rows[split_id]['primary_metrics'][metric]
                   - right_rows[split_id]['primary_metrics'][metric] for metric in METRICS},
            } for split_id in left_rows]
            output.append({
                'feature_id': feature_id,
                'left_model': left, 'right_model': right,
                'per_split': differences,
                'summary': {metric: _describe([row[metric] for row in differences])
                            for metric in ('score', 'q', 'r')},
            })
    return output


def _attach_venue_reference(results):
    venue = results.get('foundation_venue_mean', {})
    families = []
    for family in results['families']:
        copy = dict(family)
        copy['outer_results'] = []
        for row in family['outer_results']:
            copied = dict(row)
            copied['_venue_mean'] = venue.get(row['outer_id'])
            copy['outer_results'].append(copied)
        families.append(copy)
    return families


def build_comparison(results, config):
    _validate_results(results, config)
    families = _attach_venue_reference(results)
    tables = {}
    for role in DEVELOPMENT_ROLES:
        tables[role] = {
            'family_rows': _family_rows(families, role),
            'policy_rows': _policy_rows(families, role),
            'nested_winner_row': _nested_row(results, role),
            'paired_vs_all_selected': _paired(families, role, 'all'),
            'paired_vs_foundation_venue_mean': _paired(families, role, 'venue-mean'),
            'within_feature_comparisons': _within_feature(families, role),
        }
    ablation_rows = [{
        'control_id': control['control_id'],
        'parent_family_id': control['parent_family_id'],
        'model_id': control['model_id'], 'feature_id': control['feature_id'],
        'removed_metadata_fields': control['removed_metadata_fields'],
        'summary': control['summary'],
    } for control in results['ablations']]
    return {
        'schema_version': config['output_schema']['comparison_version'],
        'kind': 'classical development comparison',
        'diagnostic_only': False,
        'deployable': False,
        'report_only': True,
        'final_performance': 'unmeasured',
        'private_performance': 'unknown',
        'notes': {
            'geometry': 'Matched is primary for the recommendation; general is diagnostic.',
            'overlap': 'The ten outer holdouts overlap. Paired differences are '
                       'descriptive; no independent-observation significance claim is made.',
            'recommendation_optimism': 'The recommended family is selected using these '
                                        'same development comparisons, so its reported '
                                        'score is optimistic and not a final estimate.',
            'pooled_official_score': 'No pooled cross-split official score is computed.',
            'ablations': 'The six no-title-length controls are not candidates in the '
                         'search and do not affect nested-winner or recommendation.',
        },
        'tables': tables,
        'ablations': ablation_rows,
        'fits': results['fits'],
        'checks': results['checks'],
        'provenance': results.get('provenance', {}),
    }


def _gap(metrics, metric='score'):
    return metrics[metric]['mean']


def _choose_recommendation(family_rows, tolerance):
    candidates = [row for row in family_rows if row['complete']]
    if not candidates:
        raise ClassicalError('no complete deployable family to recommend')
    best = max(_gap(row['metrics']) for row in candidates)
    close = [row for row in candidates if best - _gap(row['metrics']) <= tolerance]
    close.sort(key=lambda row: (
        0 if row['chosen_policy_families'].get('all') else 1,
        -row['metrics']['selection_fraction']['mean'],
        row['family_id']))
    return close[0]


def build_recommendation(comparison, results, config):
    tolerance = config['tie']['absolute_tolerance']
    matched_rows = comparison['tables']['development-matched']['family_rows']
    general_rows = comparison['tables']['development-general']['family_rows']
    chosen = _choose_recommendation(matched_rows, tolerance)
    family_id = chosen['family_id']
    matched = next(row for row in matched_rows if row['family_id'] == family_id)
    general = next((row for row in general_rows if row['family_id'] == family_id), None)
    matched_paired_all = next(row for row in
                              comparison['tables']['development-matched']['paired_vs_all_selected']
                              if row['family_id'] == family_id)
    matched_paired_venue = next(
        row for row in comparison['tables']['development-matched']
        ['paired_vs_foundation_venue_mean'] if row['family_id'] == family_id)
    general_paired_all = next((row for row in
                               comparison['tables']['development-general']['paired_vs_all_selected']
                               if row['family_id'] == family_id), None)
    general_paired_venue = next((row for row in
                                 comparison['tables']['development-general']
                                 ['paired_vs_foundation_venue_mean']
                                 if row['family_id'] == family_id), None)
    nested = comparison['tables']['development-matched']['nested_winner_row']
    return {
        'schema_version': config['output_schema']['recommendation_version'],
        'kind': 'classical recommendation',
        'deployable': True,
        'diagnostic_only': False,
        'family_id': family_id,
        'model_id': matched['model_id'], 'feature_id': matched['feature_id'],
        'rule': 'Highest mean matched outer harmonic score; within 1e-12 prefer a '
                'chosen all-selected policy family, then the larger mean selection '
                'fraction, then lexical family id. Fixed before oracle diagnostics.',
        'development_basis': {
            'primary_geometry': 'development-matched',
            'matched': matched,
            'general': general,
            'matched_paired_vs_all_selected': matched_paired_all,
            'matched_paired_vs_foundation_venue_mean': matched_paired_venue,
            'general_paired_vs_all_selected': general_paired_all,
            'general_paired_vs_foundation_venue_mean': general_paired_venue,
        },
        'nested_winner': nested,
        'procedure': {
            'tuning': 'Hyperparameter/policy tuples selected by mean inner canonical '
                      'score over three shared 298-paper inner splits per outer.',
            'freeze': 'Chosen settings are frozen before outer predictions are scored.',
            'refit': 'The chosen pipeline is refitted on all 1,898 outer training papers.',
            'chosen_hyperparameters': matched['chosen_hyperparameters'],
            'chosen_policy_ids': matched['chosen_policy_ids'],
            'chosen_policy_families': matched['chosen_policy_families'],
        },
        'nested_winner_distinction':
            'This recommendation is chosen after comparing outer development results, '
            'so its reported score is optimistic. The nested-winner row instead measures '
            'the complete inner-only family-selection procedure on each outer split.',
        'limitations': {
            'final_performance': 'unmeasured',
            'private_performance': 'unknown',
            'public_feedback': 'none used',
            'uncertainty': 'The ten holdouts overlap; differences are descriptive. '
                           'A small paired difference does not establish an improvement.',
            'scope': 'No test prediction, submission or final refit was produced.',
        },
        'cost': results['fits'],
        'checks': results['checks'],
        'provenance': results.get('provenance', {}),
    }


def _fmt(value, digits=6):
    if value is None:
        return 'n/a'
    if isinstance(value, int):
        return str(value)
    return f'{value:.{digits}f}'


def _metric_cell(metrics, metric):
    row = metrics[metric]
    return f"{_fmt(row['mean'])} ± {_fmt(row['sample_sd'])}"


def render_markdown(comparison, recommendation):
    lines = ['# Change 02: classical nested development comparison', '',
             'Development-only evidence. Final performance is unmeasured and Private '
             'performance is unknown. The ten 298-paper outer holdouts overlap; '
             'variability is descriptive, not independent inference.', '']
    for role, title in (('development-matched', 'Matched geometry (primary)'),
                        ('development-general', 'General geometry (diagnostic)')):
        table = comparison['tables'][role]
        lines += [f'## {title}', '',
                  '| Family | Chosen policy | Q mean ± SD | R mean ± SD | Score mean ± SD | Selected |',
                  '|---|---|---:|---:|---:|---:|']
        for row in table['family_rows']:
            policies = ', '.join(f'{name}:{count}' for name, count in
                                 row['chosen_policy_families'].items())
            lines.append(
                f"| {row['family_id']} | {policies} | "
                f"{_metric_cell(row['metrics'], 'q')} | "
                f"{_metric_cell(row['metrics'], 'r')} | "
                f"{_metric_cell(row['metrics'], 'score')} | "
                f"{100 * row['metrics']['selection_fraction']['mean']:.1f}% |")
        nested = table['nested_winner_row']
        if nested:
            lines.append(
                f"| nested-winner | inner-selected families | "
                f"{_metric_cell(nested['metrics'], 'q')} | "
                f"{_metric_cell(nested['metrics'], 'r')} | "
                f"{_metric_cell(nested['metrics'], 'score')} | "
                f"{100 * nested['metrics']['selection_fraction']['mean']:.1f}% |")
        lines += ['', '### Compatible policy rows', '',
                  '| Family | Policy | Q mean | R mean | Score mean ± SD | Selected |',
                  '|---|---|---:|---:|---:|---:|']
        for row in table['policy_rows']:
            lines.append(
                f"| {row['family_id']} | {row['policy_family']} | "
                f"{_fmt(row['metrics']['q']['mean'])} | "
                f"{_fmt(row['metrics']['r']['mean'])} | "
                f"{_metric_cell(row['metrics'], 'score')} | "
                f"{100 * row['metrics']['selection_fraction']['mean']:.1f}% |")
        lines += ['', '### Paired score differences', '',
                  '| Family | Versus | Mean Δ score | Sample SD | Min | Max |',
                  '|---|---|---:|---:|---:|---:|']
        for label, rows in (('same-fit all-selected', table['paired_vs_all_selected']),
                            ('Change 01 venue-mean', table['paired_vs_foundation_venue_mean'])):
            for row in rows:
                summary = row['summary']['score']
                lines.append(f"| {row['family_id']} | {label} | "
                             f"{_fmt(summary['mean'])} | {_fmt(summary['sample_sd'])} | "
                             f"{_fmt(summary['min'])} | {_fmt(summary['max'])} |")
        lines.append('')
    lines += ['## No-title-length controls', '',
              'These six controls remove only title character count, reuse the parent '
              'hyperparameter/policy and training boundaries, and are not candidates.', '',
              '| Control | Geometry | Δ score selected | Sample SD | Changed inclusions |',
              '|---|---|---:|---:|---:|']
    for control in comparison['ablations']:
        for role in DEVELOPMENT_ROLES:
            if role not in control['summary']:
                continue
            summary = control['summary'][role]
            lines.append(
                f"| {control['control_id']} | {role} | "
                f"{_fmt(summary['delta_selected']['score']['mean'])} | "
                f"{_fmt(summary['delta_selected']['score']['sample_sd'])} | "
                f"{_fmt(summary['changed_inclusion_count_selected']['mean'], 3)} |")
    lines += ['', '## Recommendation', '',
              f"Recommended family: **{recommendation['family_id']}**. "
              f"Matched primary score mean: "
              f"{_fmt(recommendation['development_basis']['matched']['metrics']['score']['mean'])}. "
              'This family was selected using these same development comparisons; the '
              'score is optimistic. The nested-winner procedure is reported separately. '
              'Final performance remains unmeasured and Private performance is unknown.', '']
    return '\n'.join(lines) + '\n'
