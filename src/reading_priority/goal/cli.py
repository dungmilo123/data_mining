"""Goal-mode CLI: fixed protocol evaluation, paired gates, submission checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .. import metric
from . import features, finetune, policy, protocol, runner

# Extensible reproduction presets, not a closed model-search space. New recipes
# may be developed on the fixed selection splits, with adaptive-overfitting risk
# logged; a fold's own held-out labels never fit its model or choose its policy.
CANDIDATES = {
    'incumbent': runner.Candidate(
        'incumbent', (runner.Block('bge', 1.0, 2.0),), alpha=1.0, c=1.0,
        notes='sealed Change 07/08 semantic-krr-bge head and policy'),
    'bge-g4': runner.Candidate(
        'bge-g4', (runner.Block('bge', 1.0, 4.0),), alpha=1.0, c=1.0,
        notes='kernel bandwidth sensitivity of the accepted head'),
    'multi': runner.Candidate(
        'multi', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                  runner.Block('char', 0.5, 1.0), runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, notes='sum of semantic, lexical and metadata kernels'),
    'qwen-g4': runner.Candidate(
        'qwen-g4', (runner.Block('qwen', 1.0, 4.0),), alpha=1.0, c=1.0,
        notes='Qwen3-Embedding-0.6B title kernel alone'),
    'bge-qwen': runner.Candidate(
        'bge-qwen', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0)),
        alpha=1.0, c=1.0, notes='semantic kernel sum without lexical/metadata blocks'),
    'specter-g4': runner.Candidate(
        'specter-g4', (runner.Block('specter', 1.0, 4.0),), alpha=1.0, c=1.0,
        notes='SPECTER2 classification-adapter title kernel'),
    'multi-specter': runner.Candidate(
        'multi-specter', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                          runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
                          runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, notes='multi kernel plus SPECTER2 title block'),
    'multi-specterfull': runner.Candidate(
        'multi-specterfull', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                              runner.Block('specterfull', 1.0, 4.0),
                              runner.Block('char', 0.5, 1.0), runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, notes='SPECTER2 title+abstract block in the multi kernel'),
    'gbm-multi': runner.Candidate(
        'gbm-multi', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                      runner.Block('specter', 1.0, 4.0)),
        alpha=1.0, c=1.0, gain_model='gbm',
        notes='histogram gradient boosting on PCA-32 views plus metadata'),
    'multi-specter-bag': runner.Candidate(
        'multi-specter-bag', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                              runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
                              runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, bags=5, notes='0.8-bootstrap bagged kernel ridge'),
    'multi-specter-svr': runner.Candidate(
        'multi-specter-svr', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                              runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
                              runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, gain_model='svr', notes='epsilon-insensitive gain head'),
    'multi-authors': runner.Candidate(
        'multi-authors', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                          runner.Block('char', 0.5, 1.0), runner.Block('meta', 0.3, 1.0),
                          runner.Block('authors', 0.3, 1.0)),
        alpha=1.0, c=1.0, notes='multi kernel plus author-token cosine'),
    'bge-g4-noiclp': runner.Candidate(
        'bge-g4-noiclp', (runner.Block('bge', 1.0, 4.0),), alpha=1.0, c=1.0,
        drop_venues=('iclp',), notes='drop the iclp-only venue from fitting'),
    'multi-large': runner.Candidate(
        'multi-large', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                        runner.Block('specter', 1.0, 4.0),
                        runner.Block('bge-large', 1.0, 4.0),
                        runner.Block('char', 0.5, 1.0), runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, notes='multi-specter plus bge-large title kernel'),
    'multi-e5': runner.Candidate(
        'multi-e5', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                     runner.Block('specter', 1.0, 4.0), runner.Block('e5-large', 1.0, 4.0),
                     runner.Block('char', 0.5, 1.0), runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, notes='multi-specter plus e5-large title kernel'),
    'multi-all': runner.Candidate(
        'multi-all', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                      runner.Block('specter', 1.0, 4.0), runner.Block('bge-large', 1.0, 4.0),
                      runner.Block('e5-large', 1.0, 4.0),
                      runner.Block('char', 0.5, 1.0), runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, notes='all cached semantic title kernels plus lexical/metadata'),
    'multi-specter-ord': runner.Candidate(
        'multi-specter-ord', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                              runner.Block('specter', 1.0, 4.0),
                              runner.Block('char', 0.5, 1.0), runner.Block('meta', 0.3, 1.0)),
        alpha=1.0, c=1.0, inclusion_model='ordinal',
        notes='multi-specter kernels with cumulative-ordinal inclusion head'),
    'multi-specter-rkhs': runner.Candidate(
        'multi-specter-rkhs',
        (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
         runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
         runner.Block('meta', 0.3, 1.0)),
        inclusion_model='rkhs-logistic',
        notes='true RKHS logistic inclusion, rather than logistic on K features'),
    'multi-specter-references': runner.Candidate(
        'multi-specter-references',
        (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
         runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
         runner.Block('meta', 0.3, 1.0), runner.Block('references', 1.0, 4.0)),
        notes='public reference-ID bibliographic coupling, fold-fitted TF-IDF'),
    'multi-qwen4': runner.Candidate(
        'multi-qwen4',
        (runner.Block('bge', 1.0, 4.0), runner.Block('qwen4-instruct', 1.0, 4.0),
         runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
         runner.Block('meta', 0.3, 1.0)),
        notes='replace Qwen0.6B with local NF4 Qwen4B task-aware title embeddings'),
    'joint-semantics': runner.Candidate(
        'joint-semantics', (runner.Block('joint', 3.0, 4.0),
                            runner.Block('char', 0.5, 1.0),
                            runner.Block('meta', 0.3, 1.0)),
        notes='joint RBF over concatenated semantic views, not additive kernels'),
    'multi-specter-author-token': runner.Candidate(
        'multi-specter-author-token',
        (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
         runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
         runner.Block('meta', 0.3, 1.0), runner.Block('authors', 0.3, 1.0)),
        notes='legacy individual-name tokens, controlled author identity ablation'),
    'multi-specter-author-person': runner.Candidate(
        'multi-specter-author-person',
        (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
         runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
         runner.Block('meta', 0.3, 1.0), runner.Block('author-person', 0.3, 1.0)),
        notes='complete comma-delimited person names, not shared first/last words'),
    'multi-legacy-concepts': runner.Candidate(
        'multi-legacy-concepts',
        (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
         runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
         runner.Block('meta', 0.3, 1.0), runner.Block('openalex-concepts', 1.0, 4.0)),
        notes='legacy MAG-trained scientific concept confidences; no LLM Topics'),
    'multi-topics-keywords': runner.Candidate(
        'multi-topics-keywords',
        (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
         runner.Block('specter', 1.0, 4.0), runner.Block('char', 0.5, 1.0),
         runner.Block('meta', 0.3, 1.0), runner.Block('openalex-topics-keywords', 1.0, 4.0)),
        notes='user-approved published OpenAlex topic and keyword confidences'),
    'multi-a03': runner.Candidate(
        'multi-a03', (runner.Block('bge', 1.0, 4.0), runner.Block('qwen', 1.0, 4.0),
                      runner.Block('char', 0.5, 1.0), runner.Block('meta', 0.3, 1.0)),
        alpha=0.3, c=1.0, notes='multi-kernel with weaker ridge penalty'),
}


def _default_policy(text=None):
    if not text:
        return policy.Policy()
    parts = dict(piece.split('=', 1) for piece in text.split(','))
    return policy.Policy(blend=float(parts.get('blend', 0.75)),
                         fraction=float(parts.get('fraction', 0.70)),
                         order=parts.get('order', 'gain'))


def _fingerprints():
    paths = [Path(features.EMBEDDINGS / 'bge-titles.npz')]
    payload = {}
    for path in paths:
        if path.exists():
            payload[str(path.relative_to(protocol.ROOT))] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    return payload


def command_manifest(args):
    dataset = protocol.load_training()
    splits = protocol.ensure_splits(dataset, args.protocol)
    report = protocol.verify_splits(dataset, splits, args.protocol)
    print(json.dumps({'digest': protocol.manifest_digest(splits),
                      'path': str(protocol.manifest_path(args.protocol)),
                      'splits': len(splits), 'first': report[0],
                      'last': report[-1]}, indent=1))
    return 0


def command_evaluate(args):
    dataset = protocol.load_training()
    splits = protocol.ensure_splits(dataset, args.protocol)
    if args.seeds:
        seeds = set(int(s) for s in args.seeds.split(','))
        splits = tuple(s for s in splits if s.seed in seeds)
    candidate = CANDIDATES[args.candidate]
    bundle = runner.build_bundle(use=runner.dense_blocks(candidate))
    chosen = _default_policy(args.policy)
    result = runner.run_candidate(candidate, bundle, splits, chosen)
    if args.save_predictions:
        mapping = {}
        for split in splits:
            gain, prob = runner.predict(candidate, bundle, split)
            mapping[str(split.seed)] = {'gain': gain, 'prob': prob}
        Path(args.save_predictions).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_predictions).write_text(json.dumps(
            {'candidate': candidate.name,
             'spec': {'alpha': candidate.alpha, 'c': candidate.c,
                      'blocks': [vars(b) for b in candidate.blocks],
                      'drop_venues': list(candidate.drop_venues)},
             'splits': mapping}), encoding='utf-8')
        print(f'wrote {args.save_predictions}')
    payload = result.summary()
    payload.update({'protocol': args.protocol,
                    'protocol_digest': protocol.manifest_digest(
                        protocol.ensure_splits(dataset, args.protocol)),
                    'candidate_spec': {'name': candidate.name, 'alpha': candidate.alpha,
                                       'drop_venues': list(candidate.drop_venues),
                                       'c': candidate.c, 'fit_intercept': candidate.fit_intercept,
                                       'blocks': [vars(b) for b in candidate.blocks],
                                       'notes': candidate.notes},
                    'fingerprints': _fingerprints()})
    print(json.dumps({k: v for k, v in payload.items() if k != 'rows'}, indent=1))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1) + '\n', encoding='utf-8')
        print(f'wrote {path}')
    return 0


def command_compare(args):
    baseline = json.loads(Path(args.baseline).read_text(encoding='utf-8'))
    challenger = json.loads(Path(args.challenger).read_text(encoding='utf-8'))
    comparison = runner.paired(runner.Result(baseline['candidate'], policy.Policy(),
                                             baseline['rows']),
                               runner.Result(challenger['candidate'], policy.Policy(),
                                             challenger['rows']))
    comparison['baseline_mean'] = baseline['mean']
    comparison['challenger_mean'] = challenger['mean']
    print(json.dumps(comparison, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(comparison, indent=1) + '\n', encoding='utf-8')
    return 0


def _goal_receipt_rows(receipt, manifest):
    """Only complete results from the unchanged fixed validator can reach its gate."""
    rows = receipt.get('rows')
    if not isinstance(rows, list) or len(rows) != len(protocol.SEEDS):
        raise ValueError('goal gate requires all 20 fixed selection partitions, not a pilot')
    if receipt.get('protocol_digest') != manifest:
        raise ValueError('goal receipt does not match the fixed selection manifest')
    seeds = [row['seed'] for row in rows]
    if len(set(seeds)) != len(seeds) or set(seeds) != set(protocol.SEEDS):
        raise ValueError('goal receipt must contain each seed 42..61 exactly once')
    scores = [row['score'] for row in rows]
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or not 0 <= value <= 1 for value in scores):
        raise ValueError('goal receipt contains an invalid fold score')
    mean = math.fsum(scores) / len(scores)
    claimed = receipt.get('mean')
    if (isinstance(claimed, bool) or not isinstance(claimed, (int, float))
            or not math.isfinite(claimed)
            or not math.isclose(claimed, mean, rel_tol=0, abs_tol=1e-12)):
        raise ValueError('reported mean differs from the 20 fold scores')
    return sorted(rows, key=lambda row: row['seed']), mean


def _rescore_rows(rows, built, labels):
    """Recompute every fold score from its stored priorities with the canonical metric.

    Returns False when any fold lacks priorities (legacy receipt: the score is
    self-reported and cannot pass the gate). A fold whose priorities cover a
    different ID set than the manifest split, or whose recomputed score differs
    from the reported one, is an error.
    """
    if not all(isinstance(row.get('priorities'), dict) for row in rows):
        return False
    by_seed = {split.seed: split for split in built}
    for row in rows:
        split = by_seed[row['seed']]
        priorities = row['priorities']
        if set(priorities) != set(split.evaluate):
            raise ValueError(f"seed {row['seed']}: priorities do not cover exactly "
                             'the manifest evaluation IDs')
        policy.validate(priorities)
        recomputed = metric.evaluate([(pid, labels[pid]) for pid in split.evaluate],
                              list(priorities.items())).score
        if not math.isclose(recomputed, row['score'], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"seed {row['seed']}: reported score {row['score']} "
                             f'differs from re-scored {recomputed}')
    return True


def command_gate(args):
    challenger = json.loads(Path(args.challenger).read_text(encoding='utf-8'))
    payload = {'threshold': 0.66, 'passed': False,
               'scope': 'selection-score gate; confirmation, broader validation, '
                        'leakage checks and reproduction remain separate'}
    try:
        dataset = protocol.load_training()
        built = protocol.ensure_splits(dataset)
        manifest = protocol.manifest_digest(built)
        rows, mean = _goal_receipt_rows(challenger, manifest)
        rescored = _rescore_rows(rows, built, dataset.labels)
        payload.update({'challenger_mean': mean, 'repeats': len(rows),
                        'protocol_digest': manifest, 'rescored': rescored})
        if not rescored:
            payload['problems'] = ['receipt lacks per-fold priorities; fold scores are '
                                   'self-reported and cannot pass the gate']
        if args.baseline:
            baseline = json.loads(Path(args.baseline).read_text(encoding='utf-8'))
            baseline_rows, _ = _goal_receipt_rows(baseline, manifest)
            payload['comparison'] = runner.paired(
                runner.Result(baseline['candidate'], policy.Policy(), baseline_rows),
                runner.Result(challenger['candidate'], policy.Policy(), rows))
            payload['comparison_scope'] = (
                'Descriptive paired resample statistics only; overlapping splits '
                'are not independent and these intervals do not decide the gate.')
        payload['passed'] = rescored and mean >= 0.66
    except (ValueError, KeyError, TypeError) as error:
        payload['problems'] = [str(error)]
    print(json.dumps(payload, indent=1))
    return 0 if payload['passed'] else 1


def command_finetune(args):
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset, args.protocol)
    candidate = finetune.FineTune(args.name, model=args.model, revision=args.revision,
                                  text=args.text, epochs=args.epochs,
                                  lr=args.lr, batch_size=args.batch_size,
                                  max_length=args.max_length, freeze_layers=args.freeze,
                                  dropout=args.dropout, label_smoothing=args.smoothing,
                                  pooling=args.pooling, seed=args.seed)
    result, result_path = finetune.run(candidate, dataset, built, force=args.force,
                                       protocol_name=args.protocol)
    picks = finetune.choose_epochs(result, dataset.labels, _default_policy(args.policy))
    out = args.out or f'artifacts/goal/predictions/{args.name}.json'
    payload = finetune.save_predictions(candidate, result, dataset.labels, out,
                                        _default_policy(args.policy), args.protocol)
    print(json.dumps({'result': str(result_path.relative_to(protocol.ROOT)),
                      'wall_seconds': result.get('wall_seconds'),
                      'epochs': payload['epochs']}, indent=1))
    return 0


def command_score_predictions(args):
    dataset = protocol.load_training()
    splits = protocol.ensure_splits(dataset, args.protocol)
    payload = json.loads(Path(args.predictions).read_text(encoding='utf-8'))
    chosen = _default_policy(args.policy)
    tuned = None
    if args.tune:
        chosen, inner_mean, selections = finetune.tune_from_inner(payload, dataset.labels)
        mapping = {seed: payload['all_epochs'][seed][str(sel['epoch'])]
                   for seed, sel in selections.items()}
        tuned = {'policy': vars(chosen), 'inner_mean': inner_mean, 'selections': selections}
        label = f"{payload['candidate']}-tuned"
    elif args.epoch == 'auto':
        mapping = payload['splits']
        label = payload['candidate']
    elif not args.tune:
        epoch = str(int(args.epoch))
        mapping = {seed: rows[epoch] for seed, rows in payload['all_epochs'].items()}
        label = f"{payload['candidate']}-e{epoch}"
    result = runner.score_predictions(label, splits, mapping,
                                      dataset.labels, chosen)
    summary = result.summary()
    summary.update({'predictions': args.predictions,
                    'protocol_digest': protocol.manifest_digest(splits),
                    'epochs': payload.get('epochs'), 'tuned': tuned})
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=1))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
        print(f'wrote {path}')
    return 0


def command_nested_blend(args):
    """Nested choice of blend weight and policy on inner rows only."""
    dataset = protocol.load_training()
    splits = protocol.ensure_splits(dataset, args.protocol)
    candidate = CANDIDATES[args.candidate]
    bundle = runner.build_bundle(use=runner.dense_blocks(candidate))
    payload = json.loads(Path(args.predictions).read_text(encoding='utf-8'))
    grid = [(w, policy.Policy(blend=b, fraction=f))
            for w in (0.0, 0.25, 0.5, 0.75)
            for b in (0.75, 1.0) for f in (0.66, 0.70)]
    rows, picked = [], []
    for split in splits:
        inner_fit, inner_eval = finetune.inner_split(dataset, split, 298)
        gain_f, prob_f = runner.predict_ids(candidate, bundle, inner_fit, inner_eval)
        seed = str(split.seed)
        best = None
        for epoch, cached_inner in payload['inner'][seed].items():
            ids = cached_inner['ids']
            if set(ids) != set(inner_eval):
                raise ValueError('inner membership mismatch between fine-tune and protocol')
            for weight, point in grid:
                gain = {i: weight * cached_inner['gain'][i] + (1 - weight) * gain_f[i]
                        for i in ids}
                prob = {i: weight * cached_inner['prob'][i] + (1 - weight) * prob_f[i]
                        for i in ids}
                _, metrics = runner.score_rows('inner', gain, prob, ids, dataset.labels, point)
                if best is None or metrics['score'] > best[0]:
                    best = (metrics['score'], int(epoch), weight, point)
        _, epoch, weight, point = best
        gain_o, prob_o = runner.predict_ids(candidate, bundle, split.fit, split.evaluate)
        cached_outer = payload['all_epochs'][seed][str(epoch)]
        gain = {i: weight * cached_outer['gain'][i] + (1 - weight) * gain_o[i]
                for i in split.evaluate}
        prob = {i: weight * cached_outer['prob'][i] + (1 - weight) * prob_o[i]
                for i in split.evaluate}
        _, metrics = runner.score_rows('outer', gain, prob, split.evaluate,
                                       dataset.labels, point)
        rows.append({'seed': split.seed, **metrics})
        picked.append({'seed': split.seed, 'inner': best[0], 'epoch': epoch,
                       'weight': weight, 'policy': vars(point)})
    result = runner._result(f'{candidate.name}-nested-blend', rows, policy.Policy())
    summary = result.summary()
    summary.update({'protocol_digest': protocol.manifest_digest(splits),
                    'picks': picked, 'finetune': args.finetune})
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=1))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
        print(f'wrote {path}')
    return 0


def command_evaluate_nested(args):
    """Nested policy selection: inner rows choose blend/fraction, outer scores."""
    dataset = protocol.load_training()
    splits = protocol.ensure_splits(dataset)
    candidate = CANDIDATES[args.candidate]
    bundle = runner.build_bundle(use=runner.dense_blocks(candidate))
    grid = finetune.policy_grid()
    rows, picked = [], []
    for split in splits:
        inner_fit, inner_eval = finetune.inner_split(dataset, split, 298)
        gain, prob = runner.predict_ids(candidate, bundle, inner_fit, inner_eval)
        best = None
        for point in grid:
            _, metrics = runner.score_rows('inner', gain, prob, inner_eval,
                                           dataset.labels, point)
            if best is None or metrics['score'] > best[0]:
                best = (metrics['score'], point)
        gain, prob = runner.predict_ids(candidate, bundle, split.fit, split.evaluate)
        _, metrics = runner.score_rows('outer', gain, prob, split.evaluate,
                                       dataset.labels, best[1])
        rows.append({'seed': split.seed, **metrics})
        picked.append({'seed': split.seed, 'inner': best[0],
                       'policy': vars(best[1])})
    result = runner._result(f'{candidate.name}-nested', rows, policy.Policy())
    summary = result.summary()
    summary.update({'protocol_digest': protocol.manifest_digest(splits),
                    'policies': picked})
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=1))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
        print(f'wrote {path}')
    return 0


def command_encode_specter(args):
    import subprocess
    from .. import data
    train = data.load_papers(data.INPUTS['train.csv'], training=True)
    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    rows = features.specter_rows(args.kind, train, test)
    inputs = protocol.CACHE / f'specter-input-{args.kind}.json'
    inputs.parent.mkdir(parents=True, exist_ok=True)
    inputs.write_text(json.dumps({'rows': rows}), encoding='utf-8')
    output = protocol.CACHE / 'embeddings' / (
        'specter-title.npz' if args.kind == 'title' else 'specter-full.npz')
    encoder = protocol.ROOT / 'runtimes' / 'specter2' / 'encode_goal.py'
    python = protocol.ROOT / 'runtimes' / 'specter2' / '.venv' / 'bin' / 'python'
    if not python.exists():
        raise SystemExit('run `uv sync --project runtimes/specter2` first')
    completion = subprocess.run([str(python), str(encoder), '--input', str(inputs),
                                 '--output', str(output), '--threads', '6'],
                                check=False, capture_output=True, text=True)
    if completion.returncode != 0:
        raise SystemExit(f'encoder failed: {completion.stderr[-2000:]}')
    print(completion.stdout.strip())
    print(json.dumps({'npz': str(output), 'rows': len(rows)}))
    return 0


def command_blend_predictions(args):
    dataset = protocol.load_training()
    splits = protocol.ensure_splits(dataset, args.protocol)
    candidate = CANDIDATES[args.candidate]
    bundle = runner.build_bundle(use=runner.dense_blocks(candidate))
    payload = json.loads(Path(args.predictions).read_text(encoding='utf-8'))
    weight = args.weight
    rows = []
    for split in splits:
        gain_frozen, prob_frozen = runner.predict(candidate, bundle, split)
        if args.epoch == 'auto':
            cached = payload['splits'][str(split.seed)]
        else:
            cached = payload['all_epochs'][str(split.seed)][str(int(args.epoch))]
        gain = {i: weight * cached['gain'][i] + (1 - weight) * gain_frozen[i]
                for i in split.evaluate}
        prob = {i: weight * cached['prob'][i] + (1 - weight) * prob_frozen[i]
                for i in split.evaluate}
        _, metrics = runner.score_rows('blend', gain, prob, split.evaluate,
                                       dataset.labels, _default_policy(args.policy))
        rows.append({'seed': split.seed, **metrics})
    result = runner._result(f"blend-{args.finetune}-{weight:.2f}-{args.candidate}", rows,
                            _default_policy(args.policy))
    summary = result.summary()
    summary.update({'protocol_digest': protocol.manifest_digest(splits),
                    'finetune': args.finetune, 'weight': weight,
                    'frozen': args.candidate})
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=1))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
        print(f'wrote {path}')
    return 0


def command_write_submission(args):
    from .. import data
    if not args.finetune and not args.candidate:
        raise SystemExit('write-submission needs --candidate or --finetune')
    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    test_ids = [p.id for p in test.papers]
    chosen = _default_policy(args.policy)
    gain = prob = None
    source = ''
    if args.finetune:
        # One full-data fine-tune per seed; a multi-seed bag averages gain/prob.
        seeds = [int(s) for s in args.seeds.split(',')] if args.seeds else [None]
        members = []
        for seed in seeds:
            extra = {} if seed is None else {'seed': seed}
            payload, path = finetune.run_deploy(
                finetune.FineTune(args.finetune, model=args.model, revision=args.revision,
                                  text=args.text, epochs=args.epoch,
                                  freeze_layers=args.freeze, **extra),
                args.epoch, force=args.force)
            members.append(payload['test'])
        gain = {i: sum(m['gain'][i] for m in members) / len(members) for i in test_ids}
        prob = {i: sum(m['prob'][i] for m in members) / len(members) for i in test_ids}
        source = f'finetune:{args.finetune}:e{args.epoch}'
        if args.seeds:
            source += f':seeds{args.seeds}'
    if args.candidate:
        candidate = CANDIDATES[args.candidate]
        bundle = runner.build_bundle(use=runner.dense_blocks(candidate),
                                     include_test=True)
        _, frozen_gain, frozen_prob = runner.deploy(candidate, bundle, test_ids, chosen)
        source = f'{source}+candidate:{candidate.name}' if source else f'candidate:{candidate.name}'
        if gain is None:
            gain, prob = frozen_gain, frozen_prob
        else:
            weight = args.weight
            gain = {i: weight * gain[i] + (1 - weight) * frozen_gain[i] for i in test_ids}
            prob = {i: weight * prob[i] + (1 - weight) * frozen_prob[i] for i in test_ids}
            source += f':w{weight}'
    priorities = policy.apply(test_ids, gain, prob, chosen)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    body = ['id,priority']
    for pid in sorted(test_ids):
        value = priorities[pid]
        body.append(f'{pid},{int(value) if float(value).is_integer() else value}')
    out.write_text('\n'.join(body) + '\n', encoding='utf-8')
    print(json.dumps({'csv': str(out), 'source': source, 'rows': len(test_ids),
                      'selected': sum(1 for v in priorities.values() if v > 0)}))
    from types import SimpleNamespace
    return command_validate_submission(SimpleNamespace(csv=str(out)))


def command_validate_submission(args):
    from .. import data
    import math
    rows = data.read_rows(Path(args.csv).read_text(encoding='utf-8'), ('id', 'priority'), args.csv)
    template = data.load_template(data.INPUTS['Submission.csv'])
    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    expected = {row['id'] for row in template}
    seen = [row['id'] for row in rows]
    ids = set(seen)
    problems = []
    if len(seen) != len(ids):
        problems.append('duplicate ids')
    if ids != expected:
        problems.append(f'id mismatch: missing={sorted(expected - ids)[:5]} extra={sorted(ids - expected)[:5]}')
    if len(test.papers) != len(ids):
        problems.append('row count differs from test population')
    values = []
    for row in rows:
        try:
            value = float(row['priority'])
        except ValueError:
            problems.append(f'invalid priority {row["priority"]!r}')
            continue
        if not math.isfinite(value) or value < 0:
            problems.append(f'non-finite or negative priority {row["id"]!r}')
        values.append(value)
    positives = [v for v in values if v > 0]
    if len(set(positives)) != len(positives):
        problems.append('positive priorities are not unique')
    payload = {'rows': len(rows), 'ids': len(ids), 'selected': len(positives),
               'problems': problems, 'valid': not problems}
    print(json.dumps(payload, indent=1))
    return 0 if not problems else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog='goal')
    sub = parser.add_subparsers(dest='command', required=True)

    manifest = sub.add_parser('manifest', help='build/verify the fixed split manifest')
    manifest.add_argument('--protocol', default='selection',
                          choices=protocol.PROTOCOLS)
    manifest.set_defaults(func=command_manifest)

    evaluate = sub.add_parser('evaluate', help='score one pre-registered candidate')
    evaluate.add_argument('--candidate', required=True, choices=sorted(CANDIDATES))
    evaluate.add_argument('--out')
    evaluate.add_argument('--policy', help='blend=0.75,fraction=0.70,order=gain')
    evaluate.add_argument('--seeds', help='comma separated subset of split seeds')
    evaluate.add_argument('--save-predictions')
    evaluate.add_argument('--protocol', default='selection',
                          choices=protocol.PROTOCOLS)
    evaluate.set_defaults(func=command_evaluate)

    compare = sub.add_parser('compare', help='paired comparison of two saved runs')
    compare.add_argument('--baseline', required=True)
    compare.add_argument('--challenger', required=True)
    compare.add_argument('--out')
    compare.set_defaults(func=command_compare)

    gate = sub.add_parser('gate', help='fixed 20-split mean >=0.66; paired statistics descriptive')
    gate.add_argument('--baseline')
    gate.add_argument('--challenger', required=True)
    gate.set_defaults(func=command_gate)

    tune = sub.add_parser('finetune', help='supervised encoder fine-tuning (GPU runtime)')
    tune.add_argument('--name', required=True)
    tune.add_argument('--model', default=features.BGE_MODEL)
    tune.add_argument('--revision', default=features.BGE_REVISION)
    tune.add_argument('--text', default='title', choices=['title', 'title-abstract'])
    tune.add_argument('--epochs', type=int, default=6)
    tune.add_argument('--lr', type=float, default=3e-5)
    tune.add_argument('--batch-size', type=int, default=32)
    tune.add_argument('--max-length', type=int, default=64)
    tune.add_argument('--freeze', type=int, default=6)
    tune.add_argument('--dropout', type=float, default=0.1)
    tune.add_argument('--smoothing', type=float, default=0.05)
    tune.add_argument('--pooling', default='cls')
    tune.add_argument('--seed', type=int, default=20261028)
    tune.add_argument('--policy')
    tune.add_argument('--out')
    tune.add_argument('--force', action='store_true')
    tune.add_argument('--protocol', default='selection',
                      choices=protocol.PROTOCOLS)
    tune.set_defaults(func=command_finetune)

    score = sub.add_parser('score-predictions', help='score cached fold predictions')
    score.add_argument('--predictions', required=True)
    score.add_argument('--out')
    score.add_argument('--policy')
    score.add_argument('--epoch', default='auto')
    score.add_argument('--protocol', default='selection',
                       choices=protocol.PROTOCOLS)
    score.add_argument('--tune', action='store_true',
                       help='select policy and epoch on inner rows only')
    score.set_defaults(func=command_score_predictions)

    specter = sub.add_parser('encode-specter', help='regenerate SPECTER2 vector caches')
    specter.add_argument('--kind', default='title', choices=['title', 'full'])
    specter.set_defaults(func=command_encode_specter)

    nested_blend = sub.add_parser('nested-blend', help='nested blend weight and policy')
    nested_blend.add_argument('--candidate', required=True, choices=sorted(CANDIDATES))
    nested_blend.add_argument('--predictions', required=True)
    nested_blend.add_argument('--finetune', required=True)
    nested_blend.add_argument('--out')
    nested_blend.add_argument('--protocol', default='selection',
                              choices=protocol.PROTOCOLS)
    nested_blend.set_defaults(func=command_nested_blend)

    nested = sub.add_parser('evaluate-nested', help='nested policy selection on inner rows')
    nested.add_argument('--candidate', required=True, choices=sorted(CANDIDATES))
    nested.add_argument('--out')
    nested.set_defaults(func=command_evaluate_nested)

    blend = sub.add_parser('blend-predictions', help='average fine-tuned and frozen heads')
    blend.add_argument('--predictions', required=True)
    blend.add_argument('--finetune', required=True)
    blend.add_argument('--candidate', required=True, choices=sorted(CANDIDATES))
    blend.add_argument('--weight', type=float, default=0.5)
    blend.add_argument('--policy')
    blend.add_argument('--epoch', default='auto')
    blend.add_argument('--protocol', default='selection',
                       choices=protocol.PROTOCOLS)
    blend.add_argument('--out')
    blend.set_defaults(func=command_blend_predictions)

    write = sub.add_parser('write-submission', help='deploy a candidate to the 596 test rows')
    write.add_argument('--candidate', choices=sorted(CANDIDATES))
    write.add_argument('--finetune')
    write.add_argument('--epoch', type=int, default=3)
    write.add_argument('--text', default='title', choices=['title', 'title-abstract'])
    write.add_argument('--model', default=features.BGE_MODEL)
    write.add_argument('--revision', default=features.BGE_REVISION)
    write.add_argument('--freeze', type=int, default=6)
    write.add_argument('--seeds', help='comma-separated fine-tune seeds to average (bag)')
    write.add_argument('--policy')
    write.add_argument('--out', required=True)
    write.add_argument('--force', action='store_true')
    write.add_argument('--weight', type=float, default=0.75,
                       help='weight of the fine-tuned heads when both are supplied')
    write.set_defaults(func=command_write_submission)

    validate = sub.add_parser('validate-submission')
    validate.add_argument('--csv', required=True)
    validate.set_defaults(func=command_validate_submission)

    args = parser.parse_args(argv)
    return args.func(args)
