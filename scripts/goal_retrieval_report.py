"""Post-choice local-fold diagnostics; never selects a model or a policy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
from reading_priority.goal import policy, protocol
from reading_priority.abstract_enrichment.io import write_json


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def covered_ids(path):
    if path.suffix == '.jsonl':
        records = [json.loads(line) for line in path.read_text().splitlines() if line]
        return {row['id'] for row in records if row['usable_abstract']}
    value = json.loads(path.read_text())
    return {row['id'] for row in value['papers'] if row['abstract'] is not None}


def stratum(ids, labels, priorities):
    positives = [pid for pid in ids if labels[pid] > 1]
    selected = [pid for pid in ids if priorities[pid] > 0]
    retained = sum(priorities[pid] > 0 for pid in positives)
    return {
        'rows': len(ids), 'positives': len(positives), 'selected': len(selected),
        'selected_fraction': len(selected) / len(ids) if ids else None,
        'positive_recall': retained / len(positives) if positives else None,
        'false_inclusions': sum(labels[pid] == 1 for pid in selected),
        'false_exclusions': len(positives) - retained,
    }


def diagnose(receipt_path, dataset, splits, covered):
    receipt = json.loads(receipt_path.read_text())
    if receipt['protocol_digest'] != protocol.manifest_digest(list(splits.values())):
        raise ValueError('receipt does not use the current fixed selection protocol')
    chosen = policy.Policy(**receipt['policy'])
    papers = {paper.id: paper for paper in dataset.papers}
    rows = []
    for seed_text, prediction in receipt['splits'].items():
        seed = int(seed_text)
        ids = splits[seed].evaluate
        for target in ('gain', 'prob'):
            values = prediction[target]
            if set(values) != set(ids) or any(
                    not np.isfinite(value) or not 0 <= value <= 1
                    for value in values.values()):
                raise ValueError(f'invalid {target} predictions for fold {seed}')
        priorities = policy.apply(ids, prediction['gain'], prediction['prob'], chosen)

        def example(pid):
            paper = papers[pid]
            return {
                'id': pid, 'title': paper.title, 'venue': paper.venue, 'year': paper.year,
                'label': dataset.labels[pid], 'gain': prediction['gain'][pid],
                'positive_probability': prediction['prob'][pid],
                'priority': priorities[pid], 'abstract_available': pid in covered,
            }

        def grouped(attribute):
            buckets = {}
            for pid in ids:
                key = str(getattr(papers[pid], attribute))
                status = 'covered' if pid in covered else 'missing'
                buckets.setdefault(key, {'covered': [], 'missing': []})[status].append(pid)
            return {key: {status: stratum(members, dataset.labels, priorities)
                          for status, members in groups.items()}
                    for key, groups in sorted(buckets.items())}

        included = sorted((pid for pid in ids if priorities[pid] > 0
                           and dataset.labels[pid] == 1),
                          key=lambda pid: (-prediction['gain'][pid], pid))
        excluded = sorted((pid for pid in ids if priorities[pid] == 0
                           and dataset.labels[pid] > 1),
                          key=lambda pid: (-dataset.labels[pid], prediction['prob'][pid], pid))
        rows.append({
            'seed': seed,
            'covered': stratum([pid for pid in ids if pid in covered], dataset.labels, priorities),
            'missing': stratum([pid for pid in ids if pid not in covered], dataset.labels, priorities),
            'by_venue': grouped('venue'),
            'by_year': grouped('year'),
            'false_inclusions': [example(pid) for pid in included[:5]],
            'false_exclusions': [example(pid) for pid in excluded[:5]],
        })
    return {'path': str(receipt_path), 'sha256': checksum(receipt_path),
            'candidate': receipt['candidate'], 'scope': receipt['evaluation_scope'],
            'policy': receipt['policy'], 'folds': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, action='append', required=True)
    parser.add_argument('--corpus', type=Path, default=ROOT / 'artifacts/change05/main-v5/snapshot/papers.jsonl')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dataset = protocol.load_training()
    splits = {split.seed: split for split in protocol.ensure_splits(dataset)}
    covered = covered_ids(args.corpus)
    result = {
        'kind': 'post-choice-local-fold-diagnostics',
        'note': ('Descriptive overlapping training-data holdouts only. Coverage strata do not '
                 'estimate the causal benefit of abstracts. Title-only models never used '
                 'the abstract-availability flag. This command fits or tunes nothing.'),
        'metadata': {'path': str(args.corpus), 'sha256': checksum(args.corpus),
                     'covered_ids': len(covered)},
        'source_sha256': checksum(__file__), 'command': sys.argv,
        'receipts': [diagnose(path, dataset, splits, covered) for path in args.receipt],
    }
    write_json(args.out, result)
    print(json.dumps({'out': str(args.out), 'receipts': len(result['receipts']),
                      'folds': [len(row['folds']) for row in result['receipts']]}))


if __name__ == '__main__':
    main()
