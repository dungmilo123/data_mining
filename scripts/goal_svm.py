"""Fixed-protocol SVC inclusion challenger on precomputed multi-kernels.

The gain head is the frozen ``multi-specter`` kernel-ridge head (BGE, Qwen3-0.6B
and SPECTER2 title kernels at gamma 4, char TF-IDF 0.5 and venue/year 0.3),
fit on all ``outer.fit`` exactly as registered. Only the inclusion head and,
optionally, the semantic bandwidths change:

* ``--variant single``: the SVC sees the unchanged frozen kernel basis.
* ``--variant multiscale``: each semantic view becomes the equal mixture of
  gammas 1, 4 and 16 (weight 1/3 each, so the per-view semantic weight stays
  1); the char 0.5 and meta 0.3 blocks are unchanged.

Inclusion probabilities come from ``SVC(C=1, kernel='precomputed')`` calibrated
inside ``outer.fit`` with three ``StratifiedGroupKFold`` partitions of
normalized-title groups (seed 20261029). For every calibration fold the Gram
matrices are rebuilt with ``runner.kernel_matrix`` on that fold's training rows
only, so the char TF-IDF vocabulary/IDF and the venue/year one-hot and year
scaling are fitted on the calibration-training partition rather than on all of
``outer.fit``. The fold-training Gram fits the SVC, the held-out rectangular
Gram fits the sigmoid, and the outer evaluation rows are scored with the same
fold-training basis. The three calibrated member probabilities are averaged.

Calibration uses the supported scikit-learn path
``CalibratedClassifierCV(FrozenEstimator(fitted_svc), method='sigmoid',
cv=[all held-out rows], ensemble=True)``. ``FrozenEstimator`` is documented for
calibrating an already-fitted estimator and is cloned to itself, so the SVC is
not refitted. ``ensemble=True`` must be explicit: with ``ensemble='auto'`` a
frozen estimator takes the ``cross_val_predict`` path, which rejects a
non-square kernel ("X should be a square kernel matrix") in the installed
scikit-learn 1.9.1. The single-fold iterable keeps exactly one sigmoid fitted
on every held-out decision score (the fold's "train" indices are ignored by the
frozen fit); the blocker was checked in the installed 1.9.1 source.

Predictions are cached per outer split with the fixed manifest digest, source
hashes, configuration and input checksums; rerunning a subset resumes from the
same cache. Usage::

    uv run --frozen python scripts/goal_svm.py --variant multiscale \
        --seeds 42 --out artifacts/goal3/svm/smoke.json
    uv run --frozen python scripts/goal_svm.py --variant multiscale \
        --out artifacts/goal3/svm/multiscale.json --save-predictions \
        artifacts/goal3/svm/multiscale-predictions.json
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from reading_priority import splits as split_rules
from reading_priority.goal import features, policy, protocol, runner
from reading_priority.goal.cli import CANDIDATES

SEMANTIC = ('bge', 'qwen', 'specter')
GAMMAS = (1.0, 4.0, 16.0)
LEXICAL_META = (('char', 0.5, 1.0), ('meta', 0.3, 1.0))
CALIBRATION_FOLDS = 3
CALIBRATION_SEED = 20261029
SVC_C = 1.0
THREADS = 2
SOFTWARE = ('numpy', 'scipy', 'scikit-learn', 'threadpoolctl')
EXPECTED_SELECTION_DIGEST = (
    'b72343caae17201b465c01c23cb08d40080a8dc7d364526ca533fc12a02b281a')

# The gain head must stay the frozen multi-specter head; fail loudly if the
# registered candidate drifts instead of silently scoring another head.
FROZEN = CANDIDATES['multi-specter']
FROZEN_SIGNATURE = (('bge', 1.0, 4.0), ('qwen', 1.0, 4.0), ('specter', 1.0, 4.0),
                    ('char', 0.5, 1.0), ('meta', 0.3, 1.0))

MULTISCALE = runner.Candidate(
    'multi-specter-multiscale',
    tuple(runner.Block(name, 1.0 / len(GAMMAS), gamma)
          for name in SEMANTIC for gamma in GAMMAS) +
    tuple(runner.Block(*block) for block in LEXICAL_META),
    alpha=1.0, c=1.0,
    notes='equal gamma 1/4/16 mixture per semantic view, total weight preserved')


def _frozen_blocks():
    blocks = tuple((block.name, block.weight, block.gamma) for block in FROZEN.blocks)
    if blocks != FROZEN_SIGNATURE:
        raise RuntimeError(f'the registered multi-specter head changed: {blocks!r}')
    return blocks


def _challenger_blocks(variant):
    if variant == 'single':
        return _frozen_blocks()
    if variant != 'multiscale':
        raise ValueError(f'unknown variant {variant!r}')
    blocks = tuple((block.name, block.weight, block.gamma) for block in MULTISCALE.blocks)
    semantic = sum(weight for name, weight, _ in blocks if name in SEMANTIC)
    views = {view: sum(weight for name, weight, _ in blocks if name == view)
             for view in SEMANTIC}
    if abs(semantic - len(SEMANTIC)) > 1e-12:
        raise RuntimeError(f'semantic weight not preserved: {blocks!r}')
    if any(abs(weight - 1.0) > 1e-12 for weight in views.values()):
        raise RuntimeError(f'semantic view weight not preserved: {views!r}')
    if blocks[-len(LEXICAL_META):] != LEXICAL_META:
        raise RuntimeError(f'lexical/metadata blocks changed: {blocks!r}')
    return blocks


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_sha256(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def _array_sha256(matrix):
    matrix = np.ascontiguousarray(matrix)
    body = matrix.dtype.str.encode() + repr(matrix.shape).encode() + matrix.tobytes()
    return hashlib.sha256(body).hexdigest()


def _source_hashes():
    modules = (runner, features, protocol, policy, split_rules)
    paths = [Path(__file__).resolve()] + [Path(module.__file__).resolve()
                                          for module in modules]
    return {str(path.relative_to(ROOT)): _file_sha256(path) for path in paths}


def _software_versions():
    return {name: version(name) for name in SOFTWARE}


def _input_checksums(bundle):
    """Title/metadata/vector identity; labels enter only per-fit-fold checksums."""
    return {'ids': _json_sha256(list(bundle.ids)),
            'titles': _json_sha256(bundle.titles),
            'venues': _json_sha256(bundle.venue),
            'years': _json_sha256(bundle.year),
            'dense': {name: _array_sha256(matrix)
                      for name, matrix in sorted(bundle.dense.items())}}


def _fold_digest(split, bundle):
    body = {'fit': list(split.fit), 'evaluate': list(split.evaluate),
            'source_titles': [[pid, bundle.titles[pid]]
                              for pid in split.fit + split.evaluate],
            'fit_labels': [[pid, bundle.labels[pid]] for pid in split.fit]}
    return _json_sha256(body)


def _write_json_atomic(path, payload, indent=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(payload, indent=indent), encoding='utf-8')
    os.replace(temporary, path)


def _calibration_folds(bundle, split):
    """Grouped binary-stratified folds; a normalized title never crosses sides."""
    binary = np.array([bundle.labels[pid] > 1 for pid in split.fit], dtype=np.int64)
    groups = np.array([split_rules.normalize_title(bundle.titles[pid])
                       for pid in split.fit], dtype=object)
    splitter = StratifiedGroupKFold(n_splits=CALIBRATION_FOLDS, shuffle=True,
                                    random_state=CALIBRATION_SEED)
    folds = []
    for index, (train, calibration) in enumerate(
            splitter.split(np.zeros((len(binary), 1)), binary, groups)):
        train = np.asarray(train, dtype=np.int64)
        calibration = np.asarray(calibration, dtype=np.int64)
        if set(groups[train]) & set(groups[calibration]):
            raise RuntimeError(f'seed {split.seed}: normalized title crosses calibration sides')
        for side in (train, calibration):
            if set(binary[side].tolist()) != {0, 1}:
                raise RuntimeError(f'seed {split.seed}: calibration fold {index} lacks a class')
        folds.append((train, calibration))
    return binary, folds


def _platt_parameters(member):
    """Record the fitted scikit-learn sigmoid; refuse an uncalibrated fallback."""
    if len(member.calibrated_classifiers_) != 1:
        raise RuntimeError('calibration produced more than one member')
    calibrators = member.calibrated_classifiers_[0].calibrators
    if len(calibrators) != 1:
        raise RuntimeError('sigmoid calibration did not produce exactly one calibrator')
    calibrator = calibrators[0]
    slope = getattr(calibrator, 'a_', None)
    intercept = getattr(calibrator, 'b_', None)
    if slope is None or intercept is None:
        raise RuntimeError('calibrator does not expose Platt parameters')
    if not np.isfinite([slope, intercept]).all():
        raise RuntimeError('calibrator parameters are not finite')
    return {'a': float(slope), 'b': float(intercept),
            'implementation': type(calibrator).__name__,
            'orientation': 'expit(-(a * score + b))'}


def _calibrated_inclusion(bundle, split, candidate, binary, folds):
    """Per-fold Gram basis, SVC and sigmoid calibration; average the members."""
    probabilities, parameters = [], []
    for index, (train, calibration) in enumerate(folds):
        train_ids = tuple(split.fit[row] for row in train)
        held_ids = tuple(split.fit[row] for row in calibration)
        rows_ids = held_ids + tuple(split.evaluate)
        # Rebuild the kernel on this fold's training rows so the char TF-IDF
        # vocabulary/IDF and the venue/year scaling never see held-out rows.
        fit_kernel, rows_kernel = runner.kernel_matrix(
            candidate, bundle, train_ids, rows_ids)
        model = SVC(C=SVC_C, kernel='precomputed')
        model.fit(fit_kernel, binary[train])
        held_kernel = rows_kernel[:len(held_ids)]
        evaluate_kernel = rows_kernel[len(held_ids):]
        if held_kernel.shape != (len(held_ids), len(train_ids)):
            raise RuntimeError(f'held-out Gram has shape {held_kernel.shape}')
        if evaluate_kernel.shape != (len(split.evaluate), len(train_ids)):
            raise RuntimeError(f'outer Gram has shape {evaluate_kernel.shape}')
        indices = np.arange(len(held_ids))
        member = CalibratedClassifierCV(FrozenEstimator(model), method='sigmoid',
                                        cv=[(indices, indices)],
                                        ensemble=True).fit(held_kernel,
                                                           binary[calibration])
        probability = member.predict_proba(evaluate_kernel)[:, 1]
        if probability.shape != (len(split.evaluate),):
            raise RuntimeError(f'member probabilities have shape {probability.shape}')
        probabilities.append(probability)
        entry = {'fold': index, 'n': int(len(calibration)),
                 'positive': int(binary[calibration].sum()),
                 'train': int(len(train))}
        entry.update(_platt_parameters(member))
        parameters.append(entry)
    stacked = np.mean(probabilities, axis=0)
    if stacked.shape != (len(split.evaluate),) or not np.isfinite(stacked).all():
        raise RuntimeError('calibrated probability map is not finite')
    if not np.all((stacked > 0.0) & (stacked < 1.0)):
        raise RuntimeError('calibrated probability map left the open unit interval')
    return stacked, parameters


def _fit_fold(bundle, split, variant, digest, identity, fold_digest):
    """Fit gain and calibrated inclusion from outer.fit only; return maps."""
    fit_ids, evaluate_ids = split.fit, split.evaluate
    frozen_fit, frozen_eval = runner.kernel_matrix(FROZEN, bundle, fit_ids, evaluate_ids)
    target = np.array([(bundle.labels[pid] - 1) / 4 for pid in fit_ids], dtype=np.float64)
    gain = KernelRidge(alpha=FROZEN.alpha, kernel='precomputed').fit(
        frozen_fit, target).predict(frozen_eval)
    del frozen_fit, frozen_eval
    if not np.isfinite(gain).all():
        raise RuntimeError(f'seed {split.seed}: gain map is not finite')
    binary, folds = _calibration_folds(bundle, split)
    candidate = FROZEN if variant == 'single' else MULTISCALE
    prob, parameters = _calibrated_inclusion(bundle, split, candidate, binary, folds)
    return {'digest': digest, 'identity': identity, 'variant': variant,
            'seed': split.seed, 'fold': fold_digest, 'calibration': parameters,
            'gain': {pid: float(value) for pid, value in zip(evaluate_ids, gain)},
            'prob': {pid: float(value) for pid, value in zip(evaluate_ids, prob)}}


def _cached_fold(path, digest, identity, split, fold_digest):
    """Return a validated cached fold or ``None`` when it must be recomputed."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if (payload.get('digest') != digest or payload.get('identity') != identity
            or payload.get('seed') != split.seed or payload.get('fold') != fold_digest):
        return None
    gain, prob = payload.get('gain'), payload.get('prob')
    if not isinstance(gain, dict) or not isinstance(prob, dict):
        return None
    expected = set(split.evaluate)
    if set(gain) != expected or set(prob) != expected:
        return None
    try:
        gains = np.array([gain[pid] for pid in split.evaluate], dtype=np.float64)
        probs = np.array([prob[pid] for pid in split.evaluate], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(gains).all() or not np.isfinite(probs).all():
        return None
    if not np.all((probs > 0.0) & (probs < 1.0)):
        return None
    if not isinstance(payload.get('calibration'), list) or not payload['calibration']:
        return None
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(prog='goal-svm', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variant', choices=('single', 'multiscale'), default='multiscale',
                        help='single: frozen semantic gamma 4 kernel; '
                             'multiscale: equal gamma 1/4/16 mixture per semantic view')
    parser.add_argument('--seeds', default=None,
                        help='comma separated subset of the fixed split seeds '
                             '(default: every seed of --protocol)')
    parser.add_argument('--protocol', choices=('selection', 'confirmation'),
                        default='selection',
                        help='fixed split manifest; selection is the unchanged 20-split protocol')
    parser.add_argument('--out', type=Path, required=True, help='summary JSON path')
    parser.add_argument('--save-predictions', type=Path, default=None,
                        help='optional gain/prob map bundle for paired comparisons')
    args = parser.parse_args(argv)
    if args.seeds is None:
        seeds = tuple(protocol.SEEDS if args.protocol == 'selection'
                      else protocol.CONFIRMATION_SEEDS)
    else:
        seeds = tuple(int(piece) for piece in args.seeds.split(',') if piece.strip())
    if not seeds:
        parser.error('--seeds must list at least one split seed')
    if len(set(seeds)) != len(seeds):
        parser.error('--seeds contains duplicates')

    chosen = policy.Policy(blend=0.75, fraction=0.66, order='gain')
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset, args.protocol)
    manifest = protocol.manifest_digest(built)
    if args.protocol == 'selection' and manifest != EXPECTED_SELECTION_DIGEST:
        raise SystemExit(f'selection manifest digest changed: {manifest}')
    selected = [split for split in built if split.seed in seeds]
    if set(seeds) != {split.seed for split in selected}:
        missing = sorted(set(seeds) - {split.seed for split in selected})
        raise SystemExit(f'seeds outside the fixed manifest: {missing}')

    bundle = runner.build_bundle(use=runner.dense_blocks(FROZEN))
    variant = args.variant
    spec = {'variant': variant,
            'protocol': args.protocol,
            'policy': {'blend': chosen.blend, 'fraction': chosen.fraction,
                       'order': chosen.order},
            'gain_head': {'candidate': FROZEN.name, 'model': 'kernel-ridge',
                          'alpha': FROZEN.alpha, 'kernel': 'precomputed',
                          'blocks': [list(block) for block in _frozen_blocks()],
                          'basis': 'all outer.fit'},
            'inclusion_head': {
                'estimator': 'SVC', 'C': SVC_C, 'kernel': 'precomputed',
                'calibration': {
                    'method': 'sigmoid',
                    'implementation': 'CalibratedClassifierCV(FrozenEstimator, '
                                      'ensemble=True)',
                    'folds': CALIBRATION_FOLDS,
                    'splitter': 'StratifiedGroupKFold(shuffle=True)',
                    'seed': CALIBRATION_SEED,
                    'grouping': 'normalized-title',
                    'stratification': 'binary-label',
                    'kernel_basis': 'rebuilt per calibration fold from its training rows',
                    'ensemble': 'mean of per-fold calibrated member probabilities'}},
            'challenger_blocks': [list(block) for block in _challenger_blocks(variant)],
            'threads': THREADS,
            'software': _software_versions()}
    source = _source_hashes()
    inputs = _input_checksums(bundle)
    identity = {'manifest': manifest, 'source': source, 'spec': spec,
                'inputs': inputs}
    digest = _json_sha256(identity)[:20]
    cache = ROOT / 'artifacts' / 'goal3' / 'svm' / digest
    cache.mkdir(parents=True, exist_ok=True)
    name = f'multi-specter-svm-{variant}'
    rows, splits, calibration = [], {}, {}
    with threadpool_limits(limits=THREADS):
        for split in selected:
            path = cache / f'fold-{split.seed}.json'
            fold_digest = _fold_digest(split, bundle)
            record = _cached_fold(path, digest, identity, split, fold_digest)
            if record is None:
                started = time.monotonic()
                record = _fit_fold(bundle, split, variant, digest, identity, fold_digest)
                record['protocol'] = args.protocol
                record['seconds'] = time.monotonic() - started
                _write_json_atomic(path, record)
            gain, prob = record['gain'], record['prob']
            _, metrics = runner.score_rows(name, gain, prob, split.evaluate,
                                           bundle.labels, chosen)
            truth = [bundle.labels[pid] > 1 for pid in split.evaluate]
            row = {'seed': split.seed, **metrics,
                   'auc': float(roc_auc_score(truth, [prob[pid] for pid in split.evaluate])),
                   'seconds': record.get('seconds')}
            rows.append(row)
            splits[str(split.seed)] = {'gain': gain, 'prob': prob}
            calibration[str(split.seed)] = record['calibration']
            print(json.dumps(row), flush=True)
    scores = [row['score'] for row in rows]
    selected_mean = float(np.mean([row['fraction'] for row in rows]))
    result = runner.Result(
        name, chosen, rows, float(np.mean(scores)),
        float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        float(np.mean([row['q'] for row in rows])),
        float(np.mean([row['r'] for row in rows])), selected_mean)
    payload = result.summary()
    payload.update({'variant': variant, 'protocol': args.protocol,
                    'protocol_digest': manifest,
                    'auc_mean': float(np.mean([row['auc'] for row in rows])),
                    'selected_percent_mean': 100.0 * selected_mean,
                    'input_digest': digest, 'identity': identity,
                    'source': source, 'source_digest': _json_sha256(source),
                    'spec': spec, 'calibration': calibration, 'splits': splits})
    _write_json_atomic(args.out, payload, indent=1)
    if args.save_predictions is not None:
        _write_json_atomic(args.save_predictions,
                           {'candidate': name, 'variant': variant, 'spec': spec,
                            'protocol_digest': manifest, 'splits': splits}, indent=1)
        print(f'wrote {args.save_predictions}')
    omitted = {'rows', 'splits', 'calibration', 'identity', 'source', 'spec'}
    print(json.dumps({key: value for key, value in payload.items()
                      if key not in omitted}, indent=1))
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
