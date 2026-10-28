"""Label-free observable shift, grouped domain prediction and support summaries."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import re
import unicodedata
import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..inclusion_head.diagnostics import (brier_score, calibration_line, log_loss,
                                         reliability, roc_auc)
from ..splits import fingerprint, normalize_title
from .config import ReliabilityError, VENUES, defaults, read_json
from .io import emit
from .references import verify_references


def year_bucket(year):
    for index, (low, high) in enumerate(defaults()['partitions']['year_buckets']):
        if low <= year <= high:
            return index
    raise ReliabilityError(f'year outside predeclared buckets: {year}')


def author_tokens(authors):
    return frozenset(re.findall(r'\w+', unicodedata.normalize('NFKC', authors).casefold()))


def observable(papers, author_reference=()):
    papers = tuple(papers)
    if len({p.id for p in papers}) != len(papers):
        raise ReliabilityError('observable metadata requires unique IDs')
    vocabulary = set().union(*(author_tokens(p.authors) for p in author_reference)) if author_reference else set()
    rows = []
    for paper in papers:
        if paper.venue not in VENUES:
            raise ReliabilityError(f'undeclared venue: {paper.venue}')
        overlap = len(author_tokens(paper.authors) & vocabulary)
        rows.append({'id': paper.id, 'venue': paper.venue, 'year': paper.year,
                     'year_bucket': year_bucket(paper.year), 'title_length': len(paper.title),
                     'author_missing': int(not paper.authors.strip()),
                     'doi_missing': int(not paper.doi.strip()),
                     'author_overlap_any': int(overlap > 0), 'author_overlap_count': overlap})
    return rows


def normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ReliabilityError('finite two-dimensional accepted vectors required')
    lengths = np.linalg.norm(matrix, axis=1)
    if np.any(lengths == 0):
        raise ReliabilityError('zero-length accepted vector')
    return matrix / lengths[:, None]


def nearest_distances(left, right, left_titles, right_titles):
    left, right = normalize(left), normalize(right)
    if len(left) != len(left_titles) or len(right) != len(right_titles):
        raise ReliabilityError('nearest-neighbour title/vector alignment drift')
    distances = np.maximum(0.0, 1.0 - left @ right.T)
    excluded = np.equal(np.asarray(left_titles)[:, None], np.asarray(right_titles)[None, :])
    distances[excluded] = np.inf
    nearest = np.min(distances, axis=1)
    if not np.isfinite(nearest).all():
        raise ReliabilityError('no distinct-title neighbour available')
    return nearest


def quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ReliabilityError('nonempty finite quantile population required')
    return {'n': len(values), 'mean': float(values.mean()), 'min': float(values.min()),
            'max': float(values.max()), 'quantiles': {
                str(q): float(np.quantile(values, q)) for q in (0, .01, .1, .25, .5, .75, .9, .99, 1)}}


def semantic_summaries(development, test, papers, test_papers, settings):
    pooled = np.concatenate([normalize(development), normalize(test)])
    pca = PCA(n_components=settings['pca_components'], svd_solver=settings['pca_solver'])
    components = pca.fit_transform(pooled)
    clusters = KMeans(n_clusters=settings['clusters'], random_state=settings['seed'],
                      n_init=settings['kmeans_n_init']).fit_predict(pooled)
    groups = [normalize_title(p.title) for p in papers]
    test_groups = [normalize_title(p.title) for p in test_papers]
    dev_nearest = nearest_distances(development, development, groups, groups)
    test_nearest = nearest_distances(test, development, test_groups, groups)
    document = {'pca': components.tolist(), 'clusters': clusters.tolist(),
                'pca_components': pca.components_.tolist(), 'pca_mean': pca.mean_.tolist(),
                'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
                'cluster_centers': pca.transform(kmeans_centers(pooled, clusters, settings['clusters'])).tolist(),
                'development_nearest': dev_nearest.tolist(), 'test_nearest': test_nearest.tolist(),
                'development_support': quantiles(dev_nearest), 'test_support': quantiles(test_nearest)}
    document['identity'] = fingerprint(document)
    return document


def kmeans_centers(matrix, labels, count):
    return np.vstack([matrix[labels == index].mean(axis=0) for index in range(count)])


def domain_cv(papers, domain, coordinates, variant, C, settings):
    """All scaling/encoding is fold-fitted; rating labels are not an input."""
    papers = tuple(papers)
    y = np.asarray(domain, dtype=np.int64)
    if (len(papers) != len(y) or set(np.unique(y)) != {0, 1}
            or len({p.id for p in papers}) != len(papers)):
        raise ReliabilityError('domain CV needs aligned unique papers and both domain classes')
    if variant not in settings['variants'] or C not in (settings['C'], *settings['sensitivity_C']):
        raise ReliabilityError('undeclared domain diagnostic variant/C')
    rows = observable(papers)
    venue = np.asarray([[r['venue']] for r in rows])
    names = ['year', 'title_length', 'author_missing', 'doi_missing']
    numeric = np.asarray([[r[key] for key in names] for r in rows], dtype=np.float64)
    if variant == 'metadata-bge':
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if coordinates.shape != (len(papers), settings['pca_components']):
            raise ReliabilityError('domain semantic coordinates/IDs mismatch')
        numeric = np.column_stack([numeric, coordinates])
        names += [f'bge_pc{i}' for i in range(settings['pca_components'])]
    groups = np.asarray([normalize_title(p.title) for p in papers])
    splitter = StratifiedGroupKFold(n_splits=settings['folds'], shuffle=True,
                                    random_state=settings['seed'])
    predictions = np.full(len(y), np.nan)
    folds, effects = [], []
    for number, (train, validation) in enumerate(splitter.split(venue, y, groups)):
        if (set(y[train]) != {0, 1} or set(y[validation]) != {0, 1}
                or set(groups[train]) & set(groups[validation])):
            raise ReliabilityError('single-class domain fold or repeated-title leakage')
        encoder = OneHotEncoder(categories=[list(VENUES)], handle_unknown='error', sparse_output=False)
        train_matrix, validation_matrix = encoder.fit_transform(venue[train]), encoder.transform(venue[validation])
        feature_names = [f'venue={v}' for v in VENUES]
        if variant != 'venue':
            scaler = StandardScaler().fit(numeric[train])
            train_matrix = np.column_stack([train_matrix, scaler.transform(numeric[train])])
            validation_matrix = np.column_stack([validation_matrix, scaler.transform(numeric[validation])])
            feature_names += names
        model = LogisticRegression(C=C, class_weight=settings['class_weight'], solver=settings['solver'],
                                   max_iter=settings['max_iter'], tol=settings['tol'], l1_ratio=0.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(train_matrix, y[train])
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise ReliabilityError('domain classifier did not converge')
        probabilities = model.predict_proba(validation_matrix)[:, 1]
        predictions[validation] = probabilities
        folds.append({'fold': number, 'train_ids': [papers[i].id for i in train],
                      'validation_ids': [papers[i].id for i in validation],
                      'auc': roc_auc(y[validation], probabilities),
                      'log_loss': log_loss(y[validation], probabilities)})
        effects.append(dict(zip(feature_names, model.coef_[0].tolist())))
    if not np.isfinite(predictions).all():
        raise ReliabilityError('incomplete domain OOF stream')
    return {'variant': variant, 'C': C, 'auc': roc_auc(y, predictions),
            'log_loss': log_loss(y, predictions), 'brier': brier_score(y, predictions),
            'calibration': calibration_line(y, predictions), 'reliability': reliability(y, predictions),
            'folds': folds, 'probabilities': predictions.tolist(),
            'effects': {name: float(np.mean([e[name] for e in effects])) for name in effects[0]},
            'effect_units': 'log-odds per within-fold standardized numeric feature or venue indicator',
            'pca_scope': 'pooled label-free transductive summary, not supervised preprocessing'}


def density_weights(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (not len(probabilities) or not np.isfinite(probabilities).all()
            or np.any(probabilities <= 0) or np.any(probabilities >= 1)):
        raise ReliabilityError('density ratio requires finite probabilities strictly inside (0,1)')
    raw = probabilities / (1.0 - probabilities)
    threshold = float(np.quantile(raw, .99))
    clipped = np.minimum(raw, threshold)
    weights = clipped / clipped.mean()
    return {'values': weights.tolist(), 'clip_q99': threshold,
            'clipped_fraction': float(np.mean(raw > threshold)),
            'ess': float(weights.sum() ** 2 / np.square(weights).sum()),
            'summary': quantiles(weights), 'training_use': False}


def standardized_differences(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    denominator = np.sqrt((left.var(axis=0, ddof=1) + right.var(axis=0, ddof=1)) / 2)
    difference = left.mean(axis=0) - right.mean(axis=0)
    return [float(d / s) if s else (0.0 if d == 0 else None)
            for d, s in zip(np.atleast_1d(difference), np.atleast_1d(denominator))]


def compute_shift(bundle, config):
    papers, test = bundle.scope.papers, bundle.test
    if len(papers) != 2196 or len(test) != 596:
        raise ReliabilityError('shift requires exact development/test populations')
    development = bundle.vectors_for(bundle.scope.ids)
    semantic = semantic_summaries(development, bundle.test_vectors, papers, test, config['domain'])
    pooled = papers + test
    domains = [0] * len(papers) + [1] * len(test)
    coordinates = np.asarray(semantic['pca'])
    variants = {variant: domain_cv(pooled, domains, coordinates, variant, config['domain']['C'], config['domain'])
                for variant in config['domain']['variants']}
    sensitivity = {str(C): {v: domain_cv(pooled, domains, coordinates, v, C, config['domain'])
                            for v in config['domain']['variants']} for C in config['domain']['sensitivity_C']}
    density = density_weights(variants['metadata-bge']['probabilities'][:len(papers)])
    rows = observable(pooled, papers)
    distributions = {}
    for feature in ('venue', 'year', 'year_bucket', 'title_length', 'author_missing', 'doi_missing',
                    'author_overlap_any', 'author_overlap_count'):
        distributions[feature] = {
            name: dict(sorted(Counter(str(row[feature]) for row in part).items()))
            for name, part in [('development', rows[:len(papers)]), ('test', rows[len(papers):])]}
    region_counts = {str(k): {'development': semantic['clusters'][:2196].count(k),
                              'test': semantic['clusters'][2196:].count(k)} for k in range(8)}
    numeric_names = ['year', 'title_length', 'author_missing', 'doi_missing']
    numeric = np.asarray([[row[f] for f in numeric_names] for row in rows])
    smd = standardized_differences(numeric[:2196], numeric[2196:])
    return {'schema_version': 1, 'reference_identity': bundle.receipt['identity'],
            'development_ids': list(bundle.scope.ids), 'test_ids': [p.id for p in test],
            'metadata_sha256': fingerprint([asdict(p) for p in pooled]),
            'rows': rows, 'distributions': distributions, 'venue_year': {
                name: dict(sorted(Counter(f'{p.venue}:{year_bucket(p.year)}' for p in population).items()))
                for name, population in [('development', papers), ('test', test)]},
            'standardized_differences': dict(zip(numeric_names, smd)),
            'semantic': semantic, 'semantic_regions': region_counts, 'domain': variants,
            'domain_sensitivity': sensitivity, 'density': density,
            'weights': dict(zip(bundle.scope.ids, density['values'])),
            'weight_identity': fingerprint(list(zip(bundle.scope.ids, density['values']))),
            'reserved_final_analytical_rows': 0, 'rating_labels_read': 0, 'encodes': 0,
            'limitations': ['Observed covariate shift only; P(Label|X) is unmeasured.',
                            'Author overlap is test-side token overlap with development; development overlap includes self.',
                            'Pooled PCA/KMeans use visible test covariates; no hidden membership or ratings.',
                            'Balanced domain probabilities yield diagnostic odds, not calibrated population ratios.']}


def audit_shift(config, protocol, run, partitions):
    bundle = verify_references()
    document = {'protocol_identity': protocol['identity'], **compute_shift(bundle, config)}
    document['identity'] = fingerprint(document)
    emit(partitions / 'shift.json', document, partitions)
    return {'shift_identity': document['identity'], 'development': 2196, 'test': 596,
            'domain_auc': {k: v['auc'] for k, v in document['domain'].items()}, 'ess': document['density']['ess']}
