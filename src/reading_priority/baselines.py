"""Non-ML ordering diagnostics, all-selected; no selection tuning or test path.

Predictions receive unlabelled Paper metadata and optional training-only venue
statistics. Lexical/random policies fit nothing. Venue means break ties by exact
string ID and fall back to the training-global mean. Final evaluation is rejected.
Overlapping development resamples support descriptive, paired comparisons only.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
import random
import statistics
from .metric import evaluate

POLICIES = ('recommend-all', 'random', 'venue-mean')
METRICS = ('q', 'r', 'score', 'n_selected', 'selection_fraction', 'n_worthwhile_recovered')


@dataclass(frozen=True)
class VenueStatistics:
    means: dict[str, float]
    global_mean: float
    n_training: int


def fit_venue(papers, labels):
    if not papers or set(labels) != {p.id for p in papers}:
        raise ValueError('venue fit requires exactly the nonempty training label subset')
    totals, counts = Counter(), Counter()
    for p in papers:
        label = labels[p.id]
        if type(label) is not int or label not in range(1, 6):
            raise ValueError(f'invalid training label for {p.id}')
        totals[p.venue] += label
        counts[p.venue] += 1
    return VenueStatistics({v: totals[v]/counts[v] for v in sorted(counts)},
                           sum(totals.values())/len(papers), len(papers))


def predict(papers, policy, seed=0, stats=None):
    """Emit unique priorities n..1; no labels accepted by this interface."""
    if policy not in POLICIES:
        raise ValueError(f'unknown baseline policy {policy!r}')
    ids = sorted(p.id for p in papers)
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate prediction id')
    if policy == 'random':
        random.Random(seed).shuffle(ids)
    elif policy == 'venue-mean':
        if stats is None:
            raise ValueError('venue-mean requires training statistics')
        records = {p.id: p for p in papers}
        ids.sort(key=lambda i: (-stats.means.get(records[i].venue, stats.global_mean), i))
    return [(identity, len(ids)-rank) for rank, identity in enumerate(ids)]


def evaluate_partition(partition, data, random_seed_offset):
    if partition['role'] not in ('development-matched', 'development-general'):
        raise ValueError('reserved-final/unknown roles cannot be evaluated by Change 01')
    records = {p.id: p for p in data.papers}
    train_ids, valid_ids = partition['train_ids'], partition['validation_ids']
    if set(train_ids) & set(valid_ids):
        raise ValueError('training/validation overlap')
    training = tuple(records[i] for i in train_ids)
    validation = tuple(records[i] for i in valid_ids)
    training_labels = {i: data.labels[i] for i in train_ids}
    stats = fit_venue(training, training_labels)
    # Validation labels cross the boundary only after all predictions exist.
    predictions = {policy: predict(validation, policy, partition['seed']+random_seed_offset, stats)
                   for policy in POLICIES}
    truth = [(i, data.labels[i]) for i in valid_ids]
    results = []
    for policy, priority in predictions.items():
        metrics = asdict(evaluate(truth, priority))
        false_inclusions = [dict(id=i, title=records[i].title, venue=records[i].venue,
                                 label=data.labels[i], priority=p)
                            for i, p in sorted(priority, key=lambda r: (-r[1], r[0]))
                            if p > 0 and data.labels[i] == 1]
        false_exclusions = [i for i, p in priority if p == 0 and data.labels[i] > 1]
        results.append({'policy': policy, 'metrics': metrics,
                        'priorities': sorted(priority),
                        'n_false_inclusions': len(false_inclusions),
                        'false_inclusion_examples': false_inclusions[:5],
                        'n_false_exclusions': len(false_exclusions),
                        'false_exclusion_examples': sorted(false_exclusions)[:5]})
    return {'split_id': partition['id'], 'role': partition['role'],
            'split_seed': partition['seed'], 'random_policy_seed': partition['seed']+random_seed_offset,
            'n_training': len(training), 'n_validation': len(validation),
            'venue_statistics': asdict(stats),
            'unseen_venue_fallback_ids': sorted(p.id for p in validation if p.venue not in stats.means),
            'policies': results}


def descriptive(values):
    return {'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values) if len(values) > 1 else 0.0,
            'min': min(values), 'max': max(values)}


def run_baselines(data, manifest, config):
    partitions = manifest['partitions']
    if not partitions or sum(p['role'] == 'reserved-final' for p in partitions) != 1:
        raise ValueError('runner requires a full protocol manifest with one reserved-final partition')
    if any(p['role'] not in ('reserved-final', 'development-general', 'development-matched') for p in partitions):
        raise ValueError('unknown role in manifest')
    final = next(p for p in partitions if p['role'] == 'reserved-final')
    reserved = set(final['validation_ids'])
    development = [p for p in partitions if p['role'] != 'reserved-final']
    if not development:
        raise ValueError('reserved-final-only evaluation is forbidden')
    for part in development:
        if reserved & (set(part['train_ids']) | set(part['validation_ids'])):
            raise ValueError('reserved-final records cannot enter development')
    per_split = [evaluate_partition(p, data, config['random_policy_seed_offset']) for p in development]
    summaries, paired = {}, {}
    for role in ('development-matched', 'development-general'):
        rows = [s for s in per_split if s['role'] == role]
        if not rows:
            continue
        summaries[role] = {}
        paired[role] = {}
        for policy in POLICIES:
            metrics = [next(p['metrics'] for p in s['policies'] if p['policy'] == policy) for s in rows]
            summaries[role][policy] = {k: descriptive([m[k] for m in metrics]) for k in METRICS}
            differences = [{'split_id': s['split_id'], **{k: m[k]-s['policies'][0]['metrics'][k] for k in METRICS}}
                           for s, m in zip(rows, metrics)]
            paired[role][policy] = {'per_split': differences,
                                   'summary': {k: descriptive([d[k] for d in differences]) for k in METRICS}}
    overlaps = [{'left': a['id'], 'right': b['id'],
                 'validation_id_overlap': len(set(a['validation_ids']) & set(b['validation_ids']))}
                for a, b in combinations(development, 2)]
    return {'kind': 'non-ML local diagnostics', 'final_performance': 'unmeasured',
            'private_performance': 'unknown', 'public_feedback': 'none used',
            'uncertainty': 'Overlapping holdouts; variability is descriptive, not independent inference.',
            'protocol': config, 'per_split': per_split, 'summaries': summaries,
            'paired_differences_vs_recommend_all': paired, 'overlaps': overlaps}
