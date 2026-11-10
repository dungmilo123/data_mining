"""Fast grouped-CV screening for goal-mode representation/head hypotheses.

This is a *screening* tool, not gate evidence: it runs 5 grouped folds over the
2,494 labelled rows instead of the 20 fixed 298-row selection splits, so its
canonical score is not comparable to the >=0.66 gate. Its purpose is to reject
or promote hypotheses cheaply. Promotion still requires
``scripts/goal.py evaluate`` on the unchanged selection manifest.

Every view is fold-local: TF-IDF vocabularies/IDF, PCA, scaling and any learned
metric are fit on the fold's fitting rows only. Grouped folds keep repeated
normalized titles together.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority import data, metric  # noqa: E402
from reading_priority.splits import normalize_title  # noqa: E402
from reading_priority.goal import features, protocol, runner  # noqa: E402

FOLDS = 5
SEED = 20261101


# ---------------------------------------------------------------- folds
def grouped_folds(ids, labels, venue, folds=FOLDS, seed=SEED):
    """Venue- and label-stratified grouped folds over normalized-title groups."""
    groups = {}
    for pid in ids:
        groups.setdefault(normalize_title(_titles[pid]), []).append(pid)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    # stratify on venue only: the label mix must stay uncontrolled, otherwise
    # the reported AUC is measured on artificially balanced folds.
    buckets = {}
    for k in order:
        v = venue[groups[keys[k]][0]]
        buckets.setdefault(v, []).append(keys[k])
    assignment = {key: -1 for key in keys}
    for bucket in buckets.values():
        for position, key in enumerate(bucket):
            assignment[key] = position % folds
    out = []
    for fold in range(folds):
        fit = tuple(pid for key in keys if assignment[key] != fold for pid in groups[key])
        ev = tuple(pid for key in keys if assignment[key] == fold for pid in groups[key])
        out.append((fit, ev))
    return out


_titles: dict[str, str] = {}


# ---------------------------------------------------------------- views
def _cos(fit, rows):
    return (np.clip(fit @ fit.T, -1.0, 1.0), np.clip(rows @ fit.T, -1.0, 1.0))


def dense_view(bundle, name, fit_ids, eval_ids):
    where = bundle.index()
    matrix = bundle.dense[name]
    fit = matrix[[where[i] for i in fit_ids]]
    rows = matrix[[where[i] for i in eval_ids]]
    return _cos(fit, rows)


def abstract_view(bundle, fit_ids, eval_ids):
    """Abstract-token embedding kernel over the covered subset (title fallback)."""
    return dense_view(bundle, 'abstract', fit_ids, eval_ids)


def tfidf_view(bundle, kind, fit_ids, eval_ids, ngrams=(1, 2), sublinear=True):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(sublinear_tf=sublinear, ngram_range=ngrams,
                                 min_df=2, max_features=40000)
    fit = vectorizer.fit_transform([bundle.titles[i] for i in fit_ids])
    rows = vectorizer.transform([bundle.titles[i] for i in eval_ids])
    from sklearn.preprocessing import normalize
    return (fit @ fit.T).toarray(), (rows @ fit.T).toarray()


def meta_view(bundle, fit_ids, eval_ids):
    venues = sorted({bundle.venue[i] for i in fit_ids})
    years = [bundle.year[i] for i in fit_ids]
    lo, span = min(years), max(max(years) - min(years), 1)

    def row(pid):
        onehot = [1.0 if bundle.venue[pid] == v else 0.0 for v in venues]
        scaled = (bundle.year[pid] - lo) / span
        return onehot + [scaled, scaled * scaled]

    fit = np.array([row(i) for i in fit_ids], dtype=np.float64)
    rows = np.array([row(i) for i in eval_ids], dtype=np.float64)
    return fit @ fit.T, rows @ fit.T


VIEWS = {
    'bge': lambda b, f, e: dense_view(b, 'bge', f, e),
    'qwen': lambda b, f, e: dense_view(b, 'qwen', f, e),
    'specter': lambda b, f, e: dense_view(b, 'specter', f, e),
    'specterfull': lambda b, f, e: dense_view(b, 'specterfull', f, e),
    'bge-large': lambda b, f, e: dense_view(b, 'bge-large', f, e),
    'e5-large': lambda b, f, e: dense_view(b, 'e5-large', f, e),
    'qwen4': lambda b, f, e: dense_view(b, 'qwen4-instruct', f, e),
    'abstract': abstract_view,
    'char': lambda b, f, e: tfidf_view(b, 'char', f, e, ngrams=(3, 5)),
    'word': lambda b, f, e: tfidf_view(b, 'word', f, e, ngrams=(1, 2)),
    'meta': meta_view,
}


def rbf(sim, gamma):
    return np.exp(-gamma * (1.0 - sim))


def local_scale(sim_fit, sim_eval, gamma, neighbours=7):
    """Self-tuning bandwidth: narrow where the fitting set is dense."""
    dist_fit = np.clip(1.0 - sim_fit, 0.0, None)
    np.fill_diagonal(dist_fit, np.inf)
    k = min(neighbours, dist_fit.shape[0] - 1)
    sigma_fit = np.sqrt(np.sort(dist_fit, axis=1)[:, k - 1])
    sigma_fit = np.maximum(sigma_fit, 1e-6)
    dist_eval = np.clip(1.0 - sim_eval, 0.0, None)
    sigma_eval = np.maximum(np.sqrt(np.sort(dist_eval, axis=1)[:, k - 1]), 1e-6)
    scale = np.outer(sigma_fit, sigma_fit)
    fit = np.exp(-gamma * np.clip(1.0 - sim_fit, 0.0, None) / scale)
    ev = np.exp(-gamma * dist_eval / np.outer(sigma_eval, sigma_fit))
    return fit, ev


def query_expansion(sim_fit, sim_eval, gamma, topk=3, alpha=0.5):
    """Alpha query expansion in the fitting set, then a plain RBF kernel."""
    fit = np.exp(-gamma * (1.0 - sim_fit))
    ev = np.exp(-gamma * (1.0 - sim_eval))
    order = np.argsort(-sim_eval, axis=1)[:, :topk]
    rows = np.arange(ev.shape[0])
    extra = sum(ev[rows, order[:, j]][:, None] * fit[order[:, j]] for j in range(topk))
    return fit, (1.0 - alpha) * ev + alpha * extra / topk


def propagate(fit_kernel, eval_kernel, binary, rounds=6, damping=0.5):
    """Semi-supervised label propagation over the fitting graph."""
    n = fit_kernel.shape[0]
    degree = fit_kernel.sum(axis=1, keepdims=True)
    transition = fit_kernel / np.maximum(degree, 1e-12)
    prior = np.full(n, binary.mean())
    f = np.where(binary > 0, 1.0, 0.0)
    labelled = np.ones(n, dtype=bool)
    for _ in range(rounds):
        f = damping * (transition @ f) + (1.0 - damping) * np.where(labelled, binary, prior)
    weights = eval_kernel / np.maximum(eval_kernel.sum(axis=1, keepdims=True), 1e-12)
    return weights @ f


# ---------------------------------------------------------------- heads
def fit_krr(k_fit, k_eval, target, alpha=1.0):
    from sklearn.kernel_ridge import KernelRidge
    return KernelRidge(alpha=alpha, kernel='precomputed').fit(k_fit, target).predict(k_eval)


def fit_logistic(k_fit, k_eval, binary, c=1.0):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=c, solver='newton-cg', tol=1e-6, max_iter=1000,
                              fit_intercept=False).fit(k_fit, binary).predict_proba(k_eval)[:, 1]


def auc(scores, truth):
    s = np.asarray(scores, float)
    t = np.asarray(truth, bool)
    order = np.argsort(s, kind='stable')
    rank = np.empty(len(s))
    rank[order] = np.arange(1, len(s) + 1)
    n1 = t.sum()
    n0 = len(t) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((rank[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def canonical(ids, gain, prob, truth, fraction=0.66, blend=0.75):
    score = {i: blend * min(max(gain[k], 0.0), 1.0) + (1 - blend) * prob[k]
             for k, i in enumerate(ids)}
    ranked = sorted(ids, key=lambda i: (-score[i], i))
    keep = ranked[:max(1, int(round(fraction * len(ids))))]
    keep = sorted(keep, key=lambda i: (-gain[ids.index(i)], i))
    m = len(keep)
    priorities = {i: float(m - r) for r, i in enumerate(keep)}
    result = metric.evaluate([(i, truth[i]) for i in ids],
                             [(i, priorities.get(i, 0.0)) for i in ids])
    return result.score, result.q, result.r


# ---------------------------------------------------------------- driver
def evaluate_spec(name, bundle, folds, combine, head):
    """``combine(fit_ids, eval_ids)`` -> (k_fit, k_eval); ``head`` -> (gain, prob)."""
    rows = []
    for fit_ids, eval_ids in folds:
        if head is None:
            gain, prob = combine(fit_ids, eval_ids)
        else:
            k_fit, k_eval = combine(fit_ids, eval_ids)
            gain, prob = head(k_fit, k_eval, fit_ids, eval_ids)
        truth = {i: bundle.labels[i] for i in eval_ids}
        y = np.array([bundle.labels[i] > 1 for i in eval_ids])
        s, q, r = canonical(list(eval_ids), gain, prob, truth)
        rows.append({'auc': auc(prob, y), 'gain_auc': auc(gain, y),
                     'score': s, 'q': q, 'r': r, 'n': len(eval_ids)})
    summary = {'name': name, 'folds': len(rows),
               'auc': float(np.nanmean([r['auc'] for r in rows])),
               'gain_auc': float(np.nanmean([r['gain_auc'] for r in rows])),
               'score': float(np.mean([r['score'] for r in rows])),
               'q': float(np.mean([r['q'] for r in rows])),
               'r': float(np.mean([r['r'] for r in rows])),
               'rows': rows}
    print(f"{name:34s} AUC={summary['auc']:.4f} gainAUC={summary['gain_auc']:.4f} "
          f"score={summary['score']:.4f} Q={summary['q']:.4f} R={summary['r']:.4f}",
          flush=True)
    return summary


def standard_head(k_fit, k_eval, fit_ids, eval_ids, alpha=1.0, c=1.0):
    target = np.array([(runner_bundle.labels[i] - 1) / 4 for i in fit_ids])
    binary = np.array([runner_bundle.labels[i] > 1 for i in fit_ids], int)
    return fit_krr(k_fit, k_eval, target, alpha), fit_logistic(k_fit, k_eval, binary, c)


runner_bundle = None


def main():
    global runner_bundle, _titles
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts' / 'goal3' / 'screen.json')
    parser.add_argument('--only', default=None)
    args = parser.parse_args()

    bundle = runner.build_bundle(use=('bge', 'qwen', 'specter', 'bge-large',
                                      'e5-large', 'qwen4-instruct'))
    # ``build_bundle`` maps 'specter'/'specterfull' to a single slot; load the
    # title+abstract SPECTER2 cache explicitly so both can be screened.
    with np.load(protocol.CACHE / 'embeddings' / 'specter-full.npz',
                 allow_pickle=False) as cached:
        where = {str(pid): r for r, pid in enumerate(cached['ids'])}
        vectors = np.asarray(cached['vectors'])
    bundle.dense['specterfull'] = vectors[[where[i] for i in bundle.ids]]
    runner_bundle = bundle
    _titles = bundle.titles
    ids = list(bundle.train_ids)
    folds = grouped_folds(ids, bundle.labels, bundle.venue)
    print(f'population {len(ids)} rows, {len(folds)} folds '
          f'(sizes {[len(e) for _, e in folds]})', flush=True)

    def sum_kernel(blocks, mode='rbf'):
        def combine(fit_ids, eval_ids):
            kf = ke = None
            for name, weight, gamma in blocks:
                a, b = VIEWS[name](bundle, fit_ids, eval_ids)
                if mode == 'local':
                    a, b = local_scale(a, b, gamma)
                elif mode == 'qe':
                    a, b = query_expansion(a, b, gamma)
                else:
                    a, b = rbf(a, gamma), rbf(b, gamma)
                a, b = weight * a, weight * b
                kf = a if kf is None else kf + a
                ke = b if ke is None else ke + b
            return kf, ke
        return combine

    def prop_head(k_fit, k_eval, fit_ids, eval_ids):
        binary = np.array([bundle.labels[i] > 1 for i in fit_ids], int)
        target = np.array([(bundle.labels[i] - 1) / 4 for i in fit_ids])
        return fit_krr(k_fit, k_eval, target), propagate(k_fit, k_eval, binary)

    def blend_head(k_fit, k_eval, fit_ids, eval_ids):
        from sklearn.svm import SVC
        target = np.array([(bundle.labels[i] - 1) / 4 for i in fit_ids])
        binary = np.array([bundle.labels[i] > 1 for i in fit_ids], int)
        gain = fit_krr(k_fit, k_eval, target)
        p1 = fit_logistic(k_fit, k_eval, binary)
        p2 = SVC(kernel='precomputed', C=1.0, probability=True,
                 random_state=20261101).fit(k_fit, binary).predict_proba(k_eval)[:, 1]
        return gain, 0.5 * p1 + 0.5 * p2

    def stack_head(block_sets, inner=3):
        """Nested stacking of view-specific gain/prob heads."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        def combine(fit_ids, eval_ids):
            fit_ids = list(fit_ids)
            labels = np.array([bundle.labels[i] > 1 for i in fit_ids], int)
            targets = np.array([(bundle.labels[i] - 1) / 4 for i in fit_ids])
            base_fit_pred, base_eval_pred = [], []
            for blocks in block_sets:
                combine_one = sum_kernel(blocks)
                kf, ke = combine_one(fit_ids, eval_ids)
                base_eval_pred.append((fit_krr(kf, ke, targets),
                                       fit_logistic(kf, ke, labels)))
            skf = StratifiedKFold(n_splits=inner, shuffle=True, random_state=20261101)
            inner_pred = [[] for _ in block_sets]
            for inner_fit, inner_ev in skf.split(np.zeros(len(fit_ids)), labels):
                sub_fit = [fit_ids[k] for k in inner_fit]
                sub_ev = [fit_ids[k] for k in inner_ev]
                for b, blocks in enumerate(block_sets):
                    kf, ke = sum_kernel(blocks)(sub_fit, sub_ev)
                    inner_pred[b].append((inner_ev,
                                          fit_krr(kf, ke, targets[inner_fit]),
                                          fit_logistic(kf, ke, labels[inner_fit])))
            stack_fit, stack_eval = [], []
            for b in range(len(block_sets)):
                column = np.zeros(len(fit_ids))
                for idx, g, p in inner_pred[b]:
                    column[idx] = p
                stack_fit.append(column)
            for g, p in base_eval_pred:
                stack_eval.append(p)
            x_fit = np.array(stack_fit).T
            x_eval = np.array(stack_eval).T
            from sklearn.linear_model import Ridge
            meta_gain = Ridge(alpha=1e-6).fit(x_fit, targets).predict(x_eval)
            meta_prob = LogisticRegression(C=1.0, max_iter=2000).fit(
                x_fit, labels).predict_proba(x_eval)[:, 1]
            return meta_gain, meta_prob
        return combine, None

    def blocks(gamma, lexical='word'):
        return [('bge', 1.0, gamma), ('qwen', 1.0, gamma), ('specter', 1.0, gamma),
                (lexical, 0.5, 1.0), ('meta', 0.3, 1.0)]

    BASE = blocks(8.0)
    STACK_SETS = [[('bge', 1.0, 8.0)], [('qwen', 1.0, 8.0)], [('specter', 1.0, 8.0)],
                  [('bge-large', 1.0, 8.0)], [('e5-large', 1.0, 8.0)],
                  [('qwen4', 1.0, 8.0)], [('word', 0.5, 1.0)], [('meta', 0.3, 1.0)]]
    specs = {
        'sum-g4-char': (sum_kernel(blocks(4.0, 'char')), standard_head),
        'sum-g4-word': (sum_kernel(blocks(4.0)), standard_head),
        'sum-g8-word': (sum_kernel(BASE), standard_head),
        'sum-g12-word': (sum_kernel(blocks(12.0)), standard_head),
        'sum-g8-nometa': (sum_kernel([('bge', 1.0, 8.0), ('qwen', 1.0, 8.0),
                                      ('specter', 1.0, 8.0), ('word', 0.5, 1.0)]),
                          standard_head),
        'stack-8': stack_head(STACK_SETS),
        'blend-svm': (sum_kernel(BASE), blend_head),
        'propagate': (sum_kernel(BASE), prop_head),
        'query-expand': (sum_kernel(BASE, 'qe'), standard_head),
    }
    for view in ('bge', 'qwen', 'specter', 'bge-large', 'e5-large', 'qwen4',
                 'char', 'word', 'meta'):
        specs[f'solo-{view}'] = (sum_kernel([(view, 1.0, 8.0)]), standard_head)
    specs['local-scale'] = (sum_kernel(BASE, 'local'), standard_head)
    out = {}
    for name, (combine, head) in specs.items():
        if args.only and args.only not in name:
            continue
        out[name] = evaluate_spec(name, bundle, folds, combine, head)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
