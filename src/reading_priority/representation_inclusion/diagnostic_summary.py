"""Compact reporting tables derived from sealed diagnostic receipts only."""
from pathlib import Path
import json

from .comparison import distribution
from .config import RepresentationError, read_json
from .guards import cache_only
from .protocol import seal, verify_seal
from .selection import publish_equal


def summarize(run):
    run = Path(run)
    documents = {name: read_json(run / f'{name}.json') for name in
                 ('classification', 'representation-diagnostics', 'selection-disagreements')}
    for document in documents.values():
        verify_seal(document)
    result = {}
    for candidate in 'ABCD':
        result[candidate] = {}
        for geometry in ('matched', 'general'):
            role = f'development-{geometry}'
            rows = [r for r in documents['classification']['rows'] if r['candidate'] == candidate and r['role'] == role]
            spatial = [r for r in documents['representation-diagnostics']['rows'] if r['candidate'] == candidate and r['role'] == role]
            if len(rows) != 5 or len(spatial) != 5:
                raise RepresentationError('diagnostic summary requires all five folds per candidate/geometry')
            classification = {key: distribution(r['diagnostics'][key] for r in rows)
                              for key in ('roc_auc', 'pr_auc', 'log_loss', 'brier', 'ece')}
            classification['f1'] = distribution(r['diagnostics']['precision_recall_f1']['f1'] for r in rows)
            result[candidate][geometry] = {
                'classification': classification,
                'standardized_separation': distribution(r['class_similarity']['standardized_separation'] for r in spatial),
                'positive_query_neighbor_purity': {
                    venue: distribution(r['neighborhood']['summaries'].get(venue, {}).get('positive_query_purity') for r in spatial)
                    for venue in ('overall', 'cav', 'lics')},
                'selection_appearances': documents['selection-disagreements']['summaries'][candidate][geometry]}
    return seal({'schema_version': 1, 'inputs': {k: d['identity'] for k, d in documents.items()},
                 'candidates': result,
                 'divergence_cases': documents['selection-disagreements']['divergence_cases']})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    with cache_only():
        summary = summarize(args.run)
        publish_equal(Path(args.run) / 'diagnostic-summary.json', summary, args.run)
    print(json.dumps({c: {g: {'roc_auc': v['classification']['roc_auc']['mean'],
                              'pr_auc': v['classification']['pr_auc']['mean'],
                              'f1': v['classification']['f1']['mean'],
                              'separation': v['standardized_separation']['mean'],
                              'positive_neighbor_purity': v['positive_query_neighbor_purity']['overall']['mean']}
                          for g, v in data.items()} for c, data in summary['candidates'].items()}, indent=2))
