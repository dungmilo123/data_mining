"""Execute bounded diagnostics only from sealed development predictions."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import resource
import time

import numpy as np

from ..data import ROOT, sha256
from .classification import classify
from .comparison import compare
from .disagreements import appearance_summary, disagreement
from .geometry import class_similarity, neighborhood
from .guards import cache_only
from .io import write_json
from .population import DevelopmentScope
from .predictions import load_predictions
from .protocol import seal
from .selection import publish_equal


def diagnose(run):
    run = Path(run)
    started, cpu = time.perf_counter(), time.process_time()
    with cache_only():
        comparison = compare(run)
        protocol, accepted, units, predictions, index, stores = load_predictions(run)
        context = accepted['context']
        scope = DevelopmentScope.from_context(context)
        titles = dict(scope.titles)
        papers = {p.id: p for p in context.papers if p.id in titles}
        venues = {i: p.venue for i, p in papers.items()}
        positions = {identity: n for n, (identity, _) in enumerate(scope.titles)}
        class_rows, geometry_rows, disagreement_rows = [], [], []
        classification_by_key = {}
        comparison_rows = {(name, row['outer_id']): row for name, rows in comparison['streams'].items() for row in rows}
        for outer in protocol['configuration']['outer_order']:
            partition = units[outer]['partition']
            train_ids, predict_ids = partition['train_ids'], partition['validation_ids']
            training_truth = scope.labels_for(train_ids, context.guard)
            truth = scope.labels_for(predict_ids, context.guard)
            train_positions, query_positions = ([positions[i] for i in ids] for ids in (train_ids, predict_ids))
            fold_classification = {}
            for candidate in predictions:
                payload = predictions[candidate][outer]
                diagnostics = classify(payload['ids'], truth, payload['p_positive'])
                fold_classification[candidate] = diagnostics
                classification_by_key[candidate, outer] = diagnostics
                probability = dict(zip(payload['ids'], payload['p_positive']))
                by_venue = {}
                for venue in sorted({venues[i] for i in predict_ids}):
                    values = [probability[i] for i in predict_ids if venues[i] == venue]
                    by_venue[venue] = {'n': len(values), 'mean': float(np.mean(values)),
                                       'min': min(values), 'max': max(values)}
                class_rows.append({'candidate': candidate, 'outer_id': outer,
                                   'role': partition['role'], 'diagnostics': diagnostics,
                                   'venue_probability_distributions': by_venue})
                matrix = stores[candidate]['features']
                train, query = matrix[train_positions], matrix[query_positions]
                geometry_rows.append({
                    'candidate': candidate, 'outer_id': outer, 'role': partition['role'],
                    'class_similarity': class_similarity(train, train_ids, training_truth, titles),
                    'neighborhood': neighborhood(train, query, train_ids, predict_ids,
                                                   training_truth, truth, titles, venues),
                })
            for candidate in predictions:
                row = comparison_rows[candidate, outer]
                disagreement_rows.append(disagreement(
                    row, comparison_rows['A', outer], truth, papers,
                    predictions[candidate][outer]['p_positive'], units[outer]['gain'].expected_gain,
                    fold_classification[candidate], fold_classification['A']))
        source = {str(p.relative_to(ROOT)): sha256(p) for p in [
            Path(__file__), *(Path(__file__).with_name(name + '.py') for name in
                              ('classification', 'geometry', 'disagreements', 'guards'))]}
        common = {'schema_version': 1, 'comparison_identity': comparison['identity'],
                  'scientific_protocol_identity': protocol['scientific_protocol']['identity'],
                  'diagnostic_source': source, 'predictive_fits': 0, 'encodes': 0,
                  'network_calls': 0, 'new_final_evaluations': 0}
        classification = seal({**common, 'rows': class_rows,
                               'calibration': 'reporting-only; original probabilities unchanged'})
        geometry = seal({**common, 'rows': geometry_rows,
                         'interpretation': 'normalized within-space summaries, not interchangeable raw distances',
                         'scientific_input_limitation': 'title-only with empty abstract, not the training input distribution'})
        disagreements = seal({**common, 'rows': disagreement_rows,
                              'summaries': {candidate: appearance_summary([r for r in disagreement_rows if r['candidate'] == candidate])
                                            for candidate in predictions},
                              'divergence_cases': [{'candidate': row['candidate'], 'outer_id': row['outer_id'],
                                                    **row['classification_score_translation']}
                                                   for row in disagreement_rows if row['classification_score_translation'][
                                                       'classification_improves_but_score_decreases']],
                              'ranking': 'membership and mask-induced rank compression, never a changed gain model',
                              'historical_change09': {'test_swaps_aggregate': 7, 'public_delta_aggregate': -0.00220,
                                                       'test_identities_used': False, 'role': 'historical context only'}})
        for name, document in [('classification', classification), ('representation-diagnostics', geometry),
                                ('selection-disagreements', disagreements)]:
            publish_equal(run / f'{name}.json', document, run)
        execution_path = run / 'diagnostics-execution.json'
        if not execution_path.exists():
            write_json(execution_path, {'wall_seconds': time.perf_counter() - started,
                                        'cpu_seconds': time.process_time() - cpu,
                                        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                                        'classification_rows': len(class_rows), 'geometry_rows': len(geometry_rows),
                                        'disagreement_rows': len(disagreement_rows)}, run)
    return {'classification_identity': classification['identity'], 'geometry_identity': geometry['identity'],
            'disagreement_identity': disagreements['identity'], 'rows_per_diagnostic': len(class_rows),
            'divergence_cases': disagreements['divergence_cases']}


def main(args):
    if not args.run:
        raise ValueError('diagnose requires --run')
    print(json.dumps(diagnose(args.run), indent=2))
    return 0
