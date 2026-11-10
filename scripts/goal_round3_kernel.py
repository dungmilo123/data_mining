"""Round-3 multi-specter kernel variants that read the query pool's metadata.

Query pool = each outer fold's evaluation rows (offline) or the 596 test rows
(``--deploy``): titles/venue/year only, never their labels.

``shiftweight`` (direction 2): fit rows are reweighted toward the query pool's
year mix within each venue,
    w = clip(q(year|venue) / p(year|venue), 0.25, 4), mean-normalized,
with add-0.5 smoothing over the venue's observed years; venues absent from the
query pool (ICLP) keep weight 1 before normalization.

``selftrain`` (direction 4): a teacher (the deployed recipe's fold-local
predictions, fitted on fit labels only) pseudo-labels the query rows. The
student kernel fits fit rows (true labels, weight 1) plus query rows: KRR
target = teacher gain with weight 0.5; logistic target = 1[teacher prob >= 0.5]
with weight 0.5*|2p-1|. The student then predicts the same query rows.

Registered settings are fixed constants here, not tuned on any instrument.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from reading_priority.goal import protocol, runner  # noqa: E402
from reading_priority.goal.cli import CANDIDATES  # noqa: E402

CANDIDATE = CANDIDATES['multi-specter']
CLIP = (0.25, 4.0)
SMOOTH = 0.5
PSEUDO_WEIGHT = 0.5


def fit_predict(bundle, train_ids, gain_target, binary_target, w_gain, w_prob, query_ids):
    """multi-specter KRR gain + kernel-logistic inclusion with sample weights."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import LogisticRegression
    k_fit, k_eval = runner.kernel_matrix(CANDIDATE, bundle, train_ids, query_ids)
    gain = KernelRidge(alpha=CANDIDATE.alpha, kernel='precomputed').fit(
        k_fit, gain_target, sample_weight=w_gain).predict(k_eval)
    head = LogisticRegression(C=CANDIDATE.c, solver='newton-cg', tol=1e-6, max_iter=1000,
                              fit_intercept=CANDIDATE.fit_intercept)
    prob = head.fit(k_fit, binary_target, sample_weight=w_prob).predict_proba(k_eval)[:, 1]
    return ({i: float(g) for i, g in zip(query_ids, gain)},
            {i: float(p) for i, p in zip(query_ids, prob)})


def shift_weights(bundle, fit_ids, query_ids):
    venues_q = {bundle.venue[i] for i in query_ids}
    weights = np.ones(len(fit_ids))
    for venue in venues_q:
        years = sorted({bundle.year[i] for i in (*fit_ids, *query_ids) if bundle.venue[i] == venue})
        nq = {y: 0 for y in years}
        npf = {y: 0 for y in years}
        for i in query_ids:
            if bundle.venue[i] == venue:
                nq[bundle.year[i]] += 1
        for i in fit_ids:
            if bundle.venue[i] == venue:
                npf[bundle.year[i]] += 1
        tq, tp = sum(nq.values()), sum(npf.values())
        for k, i in enumerate(fit_ids):
            if bundle.venue[i] != venue:
                continue
            y = bundle.year[i]
            q = (nq[y] + SMOOTH) / (tq + SMOOTH * len(years))
            p = (npf[y] + SMOOTH) / (tp + SMOOTH * len(years))
            weights[k] = np.clip(q / p, *CLIP)
    return weights / weights.mean()


def labelled_targets(bundle, ids):
    gain = np.array([(bundle.labels[i] - 1) / 4 for i in ids], dtype=np.float64)
    binary = np.array([bundle.labels[i] > 1 for i in ids], dtype=int)
    return gain, binary


def run_shiftweight(bundle, fit_ids, query_ids, teacher=None):
    gain, binary = labelled_targets(bundle, fit_ids)
    weights = shift_weights(bundle, fit_ids, query_ids)
    preds = fit_predict(bundle, fit_ids, gain, binary, weights, weights, query_ids)
    return preds, {'weight_min': float(weights.min()), 'weight_max': float(weights.max()),
                   'ess': float(weights.sum() ** 2 / (weights ** 2).sum())}


def run_selftrain(bundle, fit_ids, query_ids, teacher):
    if set(teacher['prob']) != set(query_ids):
        raise ValueError('teacher must cover exactly the query rows')
    gain, binary = labelled_targets(bundle, fit_ids)  # fit labels only
    t_gain = np.array([teacher['gain'][i] for i in query_ids])
    t_prob = np.array([teacher['prob'][i] for i in query_ids])
    train = (*fit_ids, *query_ids)
    gain_target = np.concatenate([gain, t_gain])
    binary_target = np.concatenate([binary, (t_prob >= 0.5).astype(int)])
    # KRR rows weighted PSEUDO_WEIGHT; logistic rows also scaled by teacher confidence.
    w_gain = np.concatenate([np.ones(len(fit_ids)), np.full(len(query_ids), PSEUDO_WEIGHT)])
    w_prob = np.concatenate([np.ones(len(fit_ids)), PSEUDO_WEIGHT * np.abs(2 * t_prob - 1)])
    preds = fit_predict(bundle, train, gain_target, binary_target, w_gain, w_prob, query_ids)
    return preds, {'pseudo_positive_rate': float((t_prob >= 0.5).mean())}


MODES = {'shiftweight': run_shiftweight, 'selftrain': run_selftrain}


def teacher_bundle(protocol_name, built):
    from goal_decision import RECIPES, combine
    return combine(RECIPES['deployed'][protocol_name], built)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=sorted(MODES))
    parser.add_argument('--protocol', choices=protocol.PROTOCOLS, default='selection')
    parser.add_argument('--deploy', action='store_true',
                        help='fit all labelled rows; the 596 test rows are the query pool')
    parser.add_argument('--teacher-test', type=Path,
                        help='selftrain --deploy: JSON with test gain/prob of the deployed recipe')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    dataset = protocol.load_training()
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    spec = {'mode': args.mode, 'clip': CLIP, 'smooth': SMOOTH, 'pseudo_weight': PSEUDO_WEIGHT,
            'kernel': 'multi-specter', 'source_sha256': source}
    with threadpool_limits(2):
        if args.deploy:
            from reading_priority import data
            test = data.load_papers(data.INPUTS['test_formatted.csv'])
            test_ids = tuple(p.id for p in test.papers)
            bundle = runner.build_bundle(use=runner.dense_blocks(CANDIDATE), include_test=True)
            teacher = None
            if args.mode == 'selftrain':
                teacher = json.loads(args.teacher_test.read_text(encoding='utf-8'))
            (gain, prob), info = MODES[args.mode](bundle, tuple(bundle.train_ids), test_ids,
                                                  teacher)
            payload = {'candidate': f'kernel-{args.mode}', 'spec': spec, 'deploy': True,
                       'gain': gain, 'prob': prob, 'info': info}
        else:
            built = protocol.ensure_splits(dataset, args.protocol)
            bundle = runner.build_bundle(use=runner.dense_blocks(CANDIDATE))
            teachers = teacher_bundle(args.protocol, built) if args.mode == 'selftrain' else {}
            splits, infos = {}, {}
            for split in built:
                seed = str(split.seed)
                (gain, prob), info = MODES[args.mode](bundle, split.fit, split.evaluate,
                                                      teachers.get(seed))
                splits[seed] = {'gain': gain, 'prob': prob}
                infos[seed] = info
                print(json.dumps({'seed': split.seed, **info}), flush=True)
            payload = {'candidate': f'kernel-{args.mode}', 'spec': spec,
                       'protocol': args.protocol,
                       'protocol_digest': protocol.manifest_digest(built),
                       'splits': splits, 'info': infos}
    payload['seconds'] = time.monotonic() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(args.out), 'seconds': payload['seconds']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
