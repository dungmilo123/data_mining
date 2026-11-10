"""Candidate predictors and paired evaluation over the fixed 20-split protocol."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import data
from ..metric import evaluate
from . import features, policy, protocol


@dataclass(frozen=True)
class Block:
    """One kernel block: cached embedding, fold-fitted lexical, or metadata."""
    name: str
    weight: float = 1.0
    gamma: float = 1.0


@dataclass(frozen=True)
class Candidate:
    name: str
    blocks: tuple[Block, ...]
    alpha: float = 1.0
    c: float = 1.0
    fit_intercept: bool = True
    drop_venues: tuple = ()
    bags: int = 1
    gain_model: str = 'krr'
    inclusion_model: str = 'logistic'
    notes: str = ''


@dataclass
class Bundle:
    """Population-level features; labels exist only for the training rows."""
    ids: list
    labels: dict
    titles: dict
    venue: dict
    year: dict
    authors: dict
    train_ids: list
    dense: dict = field(default_factory=dict)

    def index(self):
        return {pid: row for row, pid in enumerate(self.ids)}


def build_bundle(use=('bge',), include_test=False):
    dataset = protocol.load_training()
    train_ids = [p.id for p in dataset.papers]
    titles = {p.id: p.title for p in dataset.papers}
    venue = {p.id: p.venue for p in dataset.papers}
    year = {p.id: p.year for p in dataset.papers}
    authors = {p.id: p.authors for p in dataset.papers}
    ids = list(train_ids)
    if include_test:
        test = data.load_papers(data.INPUTS['test_formatted.csv'])
        for paper in test.papers:
            ids.append(paper.id)
            titles[paper.id] = paper.title
            venue[paper.id] = paper.venue
            year[paper.id] = paper.year
            authors[paper.id] = paper.authors
    bundle = Bundle(ids, dict(dataset.labels), titles, venue, year, authors, train_ids)
    if 'bge' in use:
        path = None if not include_test else protocol.CACHE / 'embeddings' / 'bge-all.npz'
        bundle.dense['bge'] = features.encode_bge(ids, titles, path)
    if 'specter' in use or 'specterfull' in use:
        name = 'specter' if 'specter' in use else 'specterfull'
        file = 'specter-title.npz' if name == 'specter' else 'specter-full.npz'
        path = protocol.CACHE / 'embeddings' / file
        if not path.exists():
            kind = 'title' if name == 'specter' else 'full'
            raise FileNotFoundError(
                f'missing {path}; regenerate with '
                f'`uv run --frozen python scripts/goal.py encode-specter --kind {kind}`')
        with np.load(path, allow_pickle=False) as cached:
            where = {str(pid): r for r, pid in enumerate(cached['ids'])}
            vectors = cached['vectors']
        bundle.dense[name] = vectors[[where[i] for i in ids]]
    if 'qwen' in use:
        qwen_ids, qwen_vectors = features.load_qwen()
        where = {pid: r for r, pid in enumerate(qwen_ids)}
        missing = [i for i in ids if i not in where]
        if missing:
            raise ValueError(f'qwen vectors missing for {len(missing)} rows')
        bundle.dense['qwen'] = np.stack([qwen_vectors[where[i]] for i in ids])
    for name in use:
        if name in bundle.dense:
            continue
        bundle.dense[name] = features.load_dense(name, ids)
    return bundle


DENSE_NAMES = ('bge', 'qwen', 'specter', 'specterfull', 'bge-large', 'e5-large',
               'qwen4-instruct')


def dense_blocks(candidate):
    """Dense caches a candidate needs; ``specter`` and ``specterfull`` are exclusive."""
    names = {block.name for block in candidate.blocks} & set(DENSE_NAMES)
    if any(block.name == 'joint' for block in candidate.blocks):
        names.update(('bge', 'qwen', 'specter'))
    if 'specterfull' in names:
        names.discard('specter')
    return tuple(sorted(names))


def _sim(block, bundle, fit_ids, eval_ids):
    where = bundle.index()
    fit_rows = np.array([where[i] for i in fit_ids])
    eval_rows = np.array([where[i] for i in eval_ids])
    if block.name == 'joint':
        fit_sum = eval_sum = None
        for name in ('bge', 'qwen', 'specter'):
            fit_part, eval_part = _sim(Block(name), bundle, fit_ids, eval_ids)
            if fit_sum is None:
                fit_sum, eval_sum = fit_part, eval_part
            else:
                fit_sum += fit_part
                eval_sum += eval_part
        return fit_sum / 3.0, eval_sum / 3.0
    if block.name in bundle.dense:
        matrix = bundle.dense[block.name]
        fit = matrix[fit_rows]
        rows = matrix[eval_rows]
        return (np.clip(fit @ fit.T, -1.0, 1.0),
                np.clip(rows @ fit.T, -1.0, 1.0))
    if block.name in ('openalex-concepts', 'openalex-topics-keywords'):
        kind = 'concepts' if block.name == 'openalex-concepts' else 'topics-keywords'
        fit_sparse, eval_sparse = features.openalex_aboutness_block(
            fit_ids, eval_ids, bundle.titles, kind)
        return ((fit_sparse @ fit_sparse.T).toarray(),
                (eval_sparse @ fit_sparse.T).toarray())
    if block.name == 'references':
        fit_sparse, eval_sparse = features.reference_block(
            fit_ids, eval_ids, bundle.titles)
        return ((fit_sparse @ fit_sparse.T).toarray(),
                (eval_sparse @ fit_sparse.T).toarray())
    if block.name in ('char', 'word'):
        fit_sparse, eval_sparse = features.tfidf_block(
            [bundle.titles[i] for i in fit_ids], [bundle.titles[i] for i in eval_ids],
            block.name)
        sim_fit = fit_sparse @ fit_sparse.T
        sim_eval = eval_sparse @ fit_sparse.T
        return (np.asarray(sim_fit.toarray() if hasattr(sim_fit, 'toarray') else sim_fit),
                np.asarray(sim_eval.toarray() if hasattr(sim_eval, 'toarray') else sim_eval))
    if block.name in ('authors', 'author-person'):
        separator = ',' if block.name == 'author-person' else None
        tokens = {i: {' '.join(t.split()) for t in
                      str(bundle.authors[i] or '').casefold().split(separator) if t.strip()}
                  for i in fit_ids + eval_ids}
        vocabulary = sorted({t for i in fit_ids for t in tokens[i]})
        where_vocab = {t: k for k, t in enumerate(vocabulary)}

        def dense(ids):
            matrix = np.zeros((len(ids), len(vocabulary)), dtype=np.float64)
            for r, pid in enumerate(ids):
                for t in tokens[pid]:
                    column = where_vocab.get(t)
                    if column is not None:
                        matrix[r, column] = 1.0
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            return matrix / np.where(norms > 0, norms, 1.0)

        fit = dense(fit_ids)
        rows = dense(eval_ids)
        return fit @ fit.T, rows @ fit.T
    if block.name == 'meta':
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
    raise ValueError(f'unknown block {block.name!r}')


def kernel_matrix(candidate, bundle, fit_ids, eval_ids):
    fit_kernel = None
    eval_kernel = None
    for block in candidate.blocks:
        sim_fit, sim_eval = _sim(block, bundle, fit_ids, eval_ids)
        fit_block = block.weight * np.exp(-block.gamma * (1.0 - sim_fit))
        eval_block = block.weight * np.exp(-block.gamma * (1.0 - sim_eval))
        fit_kernel = fit_block if fit_kernel is None else fit_kernel + fit_block
        eval_kernel = eval_block if eval_kernel is None else eval_kernel + eval_block
    return fit_kernel, eval_kernel


def _gbm_features(candidate, bundle, fit_ids, eval_ids, components=32):
    from sklearn.decomposition import PCA
    where = bundle.index()
    fit_parts, eval_parts = [], []
    for block in candidate.blocks:
        if block.name not in bundle.dense:
            continue
        matrix = bundle.dense[block.name]
        fit = matrix[[where[i] for i in fit_ids]]
        rows = matrix[[where[i] for i in eval_ids]]
        pca = PCA(n_components=min(components, fit.shape[1]), random_state=20261028)
        fit_parts.append(pca.fit_transform(fit))
        eval_parts.append(pca.transform(rows))
    venues = sorted({bundle.venue[i] for i in fit_ids})
    years = [bundle.year[i] for i in fit_ids]
    lo, span = min(years), max(max(years) - min(years), 1)

    def meta(ids):
        block = [[1.0 if bundle.venue[i] == v else 0.0 for v in venues] +
                 [(bundle.year[i] - lo) / span] for i in ids]
        return np.array(block, dtype=np.float64)

    fit_parts.append(meta(fit_ids))
    eval_parts.append(meta(eval_ids))
    return np.hstack(fit_parts), np.hstack(eval_parts)


def predict_ids(candidate, bundle, fit_ids, eval_ids):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVR

    if candidate.drop_venues:
        fit_ids = tuple(i for i in fit_ids if bundle.venue[i] not in candidate.drop_venues)
    fit_kernel, eval_kernel = kernel_matrix(candidate, bundle, fit_ids, eval_ids)
    target = np.array([(bundle.labels[i] - 1) / 4 for i in fit_ids], dtype=np.float64)
    binary = np.array([bundle.labels[i] > 1 for i in fit_ids], dtype=int)
    if candidate.gain_model == 'gbm':
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        fit_x, eval_x = _gbm_features(candidate, bundle, fit_ids, eval_ids)
        regressor = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                  max_depth=3, l2_regularization=1.0,
                                                  random_state=20261028)
        gain = regressor.fit(fit_x, target).predict(eval_x)
        classifier = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                    max_depth=3, l2_regularization=1.0,
                                                    random_state=20261028)
        prob = classifier.fit(fit_x, binary).predict_proba(eval_x)[:, 1]
        return ({pid: float(g) for pid, g in zip(eval_ids, gain)},
                {pid: float(p) for pid, p in zip(eval_ids, prob)})
    predictions = []
    for bag in range(candidate.bags):
        if candidate.bags == 1:
            rows = np.arange(len(fit_ids))
        else:
            rng = np.random.default_rng(20261028 + bag)
            rows = rng.integers(0, len(fit_ids), len(fit_ids))
        sub_kernel = fit_kernel[np.ix_(rows, rows)]
        columns = eval_kernel[:, rows]
        if candidate.gain_model == 'svr':
            model = SVR(kernel='precomputed', C=candidate.c, epsilon=0.05)
        elif candidate.gain_model == 'krr':
            model = KernelRidge(alpha=candidate.alpha, kernel='precomputed')
        else:
            raise ValueError(f'unknown gain model {candidate.gain_model!r}')
        gain = model.fit(sub_kernel, target[rows]).predict(columns)
        if candidate.inclusion_model == 'ordinal':
            # Cumulative logits P(Label >= k); their sum is P(Label > 1).
            levels = np.array([bundle.labels[i] for i in fit_ids])
            probability = np.zeros(len(eval_ids), dtype=np.float64)
            for threshold in (2, 3, 4, 5):
                indicator = (levels[rows] >= threshold).astype(int)
                if indicator.sum() < 5 or indicator.sum() > len(indicator) - 5:
                    continue
                head = LogisticRegression(C=candidate.c, solver='newton-cg', tol=1e-6,
                                          max_iter=1000,
                                          fit_intercept=candidate.fit_intercept)
                probability += head.fit(sub_kernel, indicator).predict_proba(columns)[:, 1]
        elif candidate.inclusion_model == 'rkhs-logistic':
            from scipy.linalg import cholesky, solve_triangular
            # K = L L.T supplies RKHS features. Using K itself as features
            # instead regularizes in the squared-kernel geometry.
            regularized = np.array(sub_kernel, dtype=np.float64, copy=True)
            # Float32 Gram/RBF blocks can be slightly indefinite at duplicate
            # titles (measured min eigenvalue -2.44e-7); stabilize at their
            # input precision rather than float64 machine precision.
            jitter = 16 * np.finfo(np.float32).eps * np.diag(regularized).max()
            regularized.flat[::len(rows) + 1] += jitter
            fit_features = cholesky(regularized, lower=True)
            eval_features = solve_triangular(fit_features, columns.T, lower=True).T
            classifier = LogisticRegression(C=candidate.c, solver='newton-cg',
                                            tol=1e-6, max_iter=1000,
                                            fit_intercept=candidate.fit_intercept)
            probability = classifier.fit(fit_features, binary[rows]).predict_proba(
                eval_features)[:, 1]
        else:
            classifier = LogisticRegression(C=candidate.c, solver='newton-cg', tol=1e-6,
                                            max_iter=1000,
                                            fit_intercept=candidate.fit_intercept)
            probability = classifier.fit(sub_kernel, binary[rows]).predict_proba(columns)[:, 1]
        predictions.append((gain, probability))
    gain = np.mean([row[0] for row in predictions], axis=0)
    prob = np.mean([row[1] for row in predictions], axis=0)
    return ({pid: float(g) for pid, g in zip(eval_ids, gain)},
            {pid: float(p) for pid, p in zip(eval_ids, prob)})


def predict(candidate, bundle, split):
    return predict_ids(candidate, bundle, split.fit, split.evaluate)


@dataclass
class Result:
    candidate: str
    policy: policy.Policy
    rows: list
    mean: float = 0.0
    sd: float = 0.0
    q_mean: float = 0.0
    r_mean: float = 0.0
    selected_mean: float = 0.0

    def summary(self):
        scores = [row['score'] for row in self.rows]
        return {'candidate': self.candidate, 'policy': vars(self.policy),
                'repeats': len(self.rows), 'mean': float(np.mean(scores)),
                'sd': float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                'q_mean': self.q_mean, 'r_mean': self.r_mean,
                'selected_mean': self.selected_mean,
                'min': float(np.min(scores)), 'max': float(np.max(scores)),
                'rows': self.rows}


def _result(name, rows, chosen):
    scores = [row['score'] for row in rows]
    return Result(name, chosen, rows, float(np.mean(scores)),
                  float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                  float(np.mean([row['q'] for row in rows])),
                  float(np.mean([row['r'] for row in rows])),
                  float(np.mean([row['fraction'] for row in rows])))


def score_rows(name, gain, prob, evaluate_ids, labels, chosen):
    priorities = policy.apply(evaluate_ids, gain, prob, chosen)
    policy.validate(priorities)
    truth = [(pid, labels[pid]) for pid in evaluate_ids]
    evaluation = evaluate(truth, list(priorities.items()))
    return priorities, {'score': evaluation.score, 'q': evaluation.q, 'r': evaluation.r,
                        'selected': evaluation.n_selected,
                        'fraction': evaluation.selection_fraction}


def run_candidate(candidate, bundle, splits, chosen=policy.Policy()):
    rows = []
    for split in splits:
        gain, prob = predict(candidate, bundle, split)
        priorities, metrics = score_rows(candidate.name, gain, prob, split.evaluate,
                                         bundle.labels, chosen)
        rows.append({'seed': split.seed, **metrics, 'priorities': priorities})
    return _result(candidate.name, rows, chosen)


def score_predictions(name, splits, prediction_map, labels, chosen=policy.Policy()):
    rows = []
    for split in splits:
        cached = prediction_map[str(split.seed)]
        priorities, metrics = score_rows(name, cached['gain'], cached['prob'],
                                         split.evaluate, labels, chosen)
        rows.append({'seed': split.seed, **metrics, 'priorities': priorities})
    return _result(name, rows, chosen)


def deploy(candidate, bundle, test_ids, chosen=policy.Policy()):
    gain, prob = predict_ids(candidate, bundle, bundle.train_ids, test_ids)
    priorities = policy.apply(test_ids, gain, prob, chosen)
    policy.validate(priorities)
    return priorities, gain, prob


def paired(baseline, challenger, replicates=20000, seed=20261028):
    """Paired score differences with a t interval and a bootstrap interval."""
    a = np.array([row['score'] for row in baseline.rows])
    b = np.array([row['score'] for row in challenger.rows])
    if len(a) != len(b):
        raise ValueError('paired comparison requires equal repeat counts')
    diff = b - a
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    half = 1.96 * sd / math.sqrt(n)
    rng = np.random.default_rng(seed)
    draws = rng.choice(diff, size=(replicates, n), replace=True).mean(axis=1)
    return {'mean_delta': mean, 'sd_delta': sd, 't_ci_low': mean - half,
            't_ci_high': mean + half,
            'bootstrap_ci_low': float(np.percentile(draws, 2.5)),
            'bootstrap_ci_high': float(np.percentile(draws, 97.5)),
            'wins': int((diff > 0).sum()), 'losses': int((diff < 0).sum()),
            'worst': float(np.min(diff)), 'best': float(np.max(diff))}
