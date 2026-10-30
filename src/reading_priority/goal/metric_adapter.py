"""Compact supervised multiview residual head on cached title vectors.

One CPU torch model per outer fold with two explicit outputs: expected gain
(``(Label-1)/4``, sigmoid + squared loss) and inclusion ``P(Label>1)``
(logit + binary cross-entropy). Each cached view (BGE, Qwen3-Embedding-0.6B,
SPECTER2) is standardized on the fitting rows only, projected to a small
latent, refined by a residual block, and fused into a shared residual trunk;
the raw concatenated views also feed a linear skip projection so the deep
branch learns a correction on top of a ridge-like linear term. This is not the
failed PCA-32 histogram-GBM path: inputs are full cached vectors, scaling is
fold-local, and the architecture is a compact regularized MLP.

Protocol invariants:
- Outer folds come from ``goal.protocol`` (identical splits and digest).
- The inner holdout is ``finetune.inner_split`` (same grouped venue mix).
  The inner model trains on inner-fit rows and selects the epoch by the
  inner canonical score only. The outer model is trained on the full outer
  fit rows and snapshots every epoch so later nested epoch/policy/blend
  searches can reuse them. Outer evaluation labels are used only after a
  prediction exists, for diagnostics; they never drive selection.
- Standardization statistics are fit on the fitting rows of each stage.
- Predictions are deterministic on CPU: fixed seeds, fixed thread count
  (bound into the digest), no nondeterministic ops.
- Per-fold JSON files are atomic and resumable. Their directory is bound to
  a digest of module/CLI source, protocol manifest, labels/titles/venues/
  years, cached vectors, spec and epoch policy; any change invalidates them.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version as _package_version
from pathlib import Path

import numpy as np

from ..metric import evaluate
from . import finetune, policy, protocol, runner

CACHE = protocol.CACHE / 'adapter'
VIEWS = ('bge', 'qwen', 'specter')
MIN_THREADS = 1
MAX_THREADS = 4


@dataclass(frozen=True)
class AdapterSpec:
    """Architecture, optimization and cache-binding configuration."""

    views: tuple[str, ...] = VIEWS
    hidden: int = 64
    dropout: float = 0.30
    epochs: int = 12
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    gain_weight: float = 1.0
    inclusion_weight: float = 1.0
    label_smoothing: float = 0.02
    grad_clip: float = 1.0
    linear_skip: bool = True
    model_seed: int = 20261029
    inner_size: int = 298
    threads: int = 2

    def __post_init__(self):
        if not self.views:
            raise ValueError('at least one view is required')
        unknown = [name for name in self.views if name not in VIEWS]
        if unknown:
            raise ValueError(f'unknown views {unknown}; available {list(VIEWS)}')
        if len(set(self.views)) != len(self.views):
            raise ValueError('views must be unique')
        if not 8 <= self.hidden <= 512:
            raise ValueError('hidden must be within [8, 512]')
        if not 0.0 <= self.dropout < 0.9:
            raise ValueError('dropout must be within [0, 0.9)')
        if self.epochs < 1:
            raise ValueError('epochs must be >= 1')
        if self.batch_size < 8:
            raise ValueError('batch_size must be >= 8')
        if self.lr <= 0:
            raise ValueError('lr must be > 0')
        if self.weight_decay < 0:
            raise ValueError('weight_decay must be >= 0')
        if self.gain_weight <= 0 or self.inclusion_weight <= 0:
            raise ValueError('both loss weights must be > 0')
        if not 0.0 <= self.label_smoothing < 0.45:
            raise ValueError('label_smoothing must be within [0, 0.45)')
        if self.grad_clip < 0:
            raise ValueError('grad_clip must be >= 0')
        if self.model_seed < 0:
            raise ValueError('model_seed must be >= 0')
        if self.inner_size < 50:
            raise ValueError('inner_size must be >= 50')
        if not MIN_THREADS <= self.threads <= MAX_THREADS:
            raise ValueError(f'threads must be within [{MIN_THREADS}, {MAX_THREADS}]')

    def as_dict(self):
        payload = asdict(self)
        payload['views'] = list(self.views)
        return payload


def candidate_name(spec):
    return f"adapter-{'-'.join(spec.views)}-h{spec.hidden}-e{spec.epochs}"


def _torch():
    import torch
    return torch


def configure_threads(threads):
    """CPU-only intra-op limit; inter-op is pinned to one thread."""
    if not MIN_THREADS <= threads <= MAX_THREADS:
        raise ValueError(f'threads must be within [{MIN_THREADS}, {MAX_THREADS}]')
    torch = _torch()
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def source_digest():
    """Module and CLI source hashes; editing either invalidates cached folds."""
    payload = {}
    candidates = (Path(__file__).resolve(),
                  (protocol.ROOT / 'scripts' / 'goal_adapter.py').resolve())
    for path in candidates:
        if path.exists():
            payload[str(path.relative_to(protocol.ROOT))] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    return payload


def _policy_dict(chosen):
    return {'blend': chosen.blend, 'fraction': chosen.fraction, 'order': chosen.order}


def _runtime_versions():
    """Installed versions without importing torch (keeps rescoring light)."""
    try:
        torch_version = _package_version('torch')
    except PackageNotFoundError:
        torch_version = 'absent'
    return {'torch': torch_version, 'numpy': np.__version__, 'device': 'cpu'}


def compute_input_digest(bundle, built, spec, protocol_name, epoch_policy):
    """Digest of everything that can change a fold's predictions or its pick."""
    titles = hashlib.sha256(json.dumps(bundle.titles, sort_keys=True,
                                       ensure_ascii=True).encode()).hexdigest()
    vectors = {name: hashlib.sha256(
        np.ascontiguousarray(bundle.dense[name], dtype=np.float32).tobytes()).hexdigest()
        for name in spec.views}
    payload = {
        'source': source_digest(),
        'runtime': _runtime_versions(),
        'protocol': protocol_name,
        'manifest': protocol.manifest_digest(built),
        'epoch_policy': _policy_dict(epoch_policy),
        'spec': spec.as_dict(),
        'ids': list(bundle.ids),
        'labels': {pid: int(value) for pid, value in bundle.labels.items()},
        'titles_sha256': titles,
        'venues': dict(bundle.venue),
        'years': {pid: int(value) for pid, value in bundle.year.items()},
        'vectors': vectors,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                     default=str).encode()).hexdigest()


def resolve_seeds(built, selection):
    """``full``/``smoke``/comma list (or iterable) mapped to manifest seeds."""
    seeds = [split.seed for split in built]
    if selection is None or selection == 'full':
        return tuple(seeds)
    if selection == 'smoke':
        return tuple(seeds[:2])
    if isinstance(selection, str):
        values = tuple(int(part) for part in selection.split(',') if part.strip())
    else:
        values = tuple(int(value) for value in selection)
    if not values:
        raise ValueError('no seeds selected')
    if len(set(values)) != len(values):
        raise ValueError('duplicate seeds requested')
    missing = [value for value in values if value not in set(seeds)]
    if missing:
        raise ValueError(f'seeds not in the {len(seeds)}-split manifest: {missing}')
    return values


def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with open(temporary, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_fold(path, digest, seed):
    """Resumable read; a corrupt or mismatched file is recomputed."""
    try:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get('input_digest') != digest or payload.get('seed') != seed:
        return None
    return payload


def _stage_inputs(torch, bundle, spec, fit_ids, eval_ids):
    """Fold-local standardization; only fit rows contribute mean and scale."""
    index = bundle.index()
    fit_rows = [index[pid] for pid in fit_ids]
    eval_rows = [index[pid] for pid in eval_ids]
    fit_views, eval_views, scalers = [], [], {}
    for name in spec.views:
        matrix = bundle.dense[name]
        fit_raw = np.ascontiguousarray(matrix[fit_rows], dtype=np.float32)
        eval_raw = np.ascontiguousarray(matrix[eval_rows], dtype=np.float32)
        mean = fit_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = fit_raw.std(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.where(scale < np.float32(1e-6), np.float32(1.0), scale).astype(np.float32)
        fit_views.append(torch.from_numpy(
            np.ascontiguousarray((fit_raw - mean) / scale, dtype=np.float32)))
        eval_views.append(torch.from_numpy(
            np.ascontiguousarray((eval_raw - mean) / scale, dtype=np.float32)))
        scalers[name] = hashlib.sha256(mean.tobytes() + scale.tobytes()).hexdigest()
    return fit_views, eval_views, scalers


def _net(torch, spec, dims):
    nn = torch.nn

    class ViewEncoder(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.project = nn.Linear(width, spec.hidden)
            self.norm = nn.LayerNorm(spec.hidden)
            self.refine = nn.Sequential(
                nn.Linear(spec.hidden, spec.hidden),
                nn.GELU(),
                nn.Dropout(spec.dropout),
                nn.Linear(spec.hidden, spec.hidden),
            )

        def forward(self, batch):
            latent = self.norm(self.project(batch))
            return latent + self.refine(latent)

    class ResidualHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders = nn.ModuleList([ViewEncoder(width) for width in dims])
            flat = int(sum(dims))
            latent = spec.hidden * len(dims)
            self.fuse_norm = nn.LayerNorm(latent)
            self.fuse = nn.Linear(latent, spec.hidden)
            self.refine = nn.Sequential(
                nn.LayerNorm(spec.hidden),
                nn.Linear(spec.hidden, spec.hidden),
                nn.GELU(),
                nn.Dropout(spec.dropout),
            )
            self.gain = nn.Linear(spec.hidden, 1)
            self.inclusion = nn.Linear(spec.hidden, 1)
            self.linear_skip = spec.linear_skip
            if self.linear_skip:
                self.skip_gain = nn.Linear(flat, 1)
                self.skip_inclusion = nn.Linear(flat, 1)

        def forward(self, views):
            encoded = torch.cat([encoder(view) for encoder, view in
                                 zip(self.encoders, views)], dim=1)
            hidden = self.fuse(self.fuse_norm(encoded))
            hidden = hidden + self.refine(hidden)
            gain_logit = self.gain(hidden).squeeze(1)
            include_logit = self.inclusion(hidden).squeeze(1)
            if self.linear_skip:
                flat = torch.cat(views, dim=1)
                gain_logit = gain_logit + self.skip_gain(flat).squeeze(1)
                include_logit = include_logit + self.skip_inclusion(flat).squeeze(1)
            return torch.sigmoid(gain_logit), include_logit

    return ResidualHead()


def _stage_metrics(eval_ids, gain, prob, labels, chosen):
    """Canonical score plus inclusion diagnostics for one epoch's predictions."""
    priorities = policy.apply(eval_ids, gain, prob, chosen)
    policy.validate(priorities)
    evaluation = evaluate([(pid, labels[pid]) for pid in eval_ids],
                          list(priorities.items()))
    truth = [labels[pid] > 1 for pid in eval_ids]
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(truth, [prob[pid] for pid in eval_ids]))
    except ValueError:
        auc = None
    gains = [(gain[pid] - (labels[pid] - 1) / 4) ** 2 for pid in eval_ids]
    return {'score': evaluation.score, 'q': evaluation.q, 'r': evaluation.r,
            'selected': evaluation.n_selected,
            'fraction': evaluation.selection_fraction,
            'auc': auc, 'gain_mse': float(np.mean(gains))}


def _train_stage(torch, bundle, spec, fit_ids, eval_ids, labels, seed, chosen, stage):
    """Train one stage and snapshot every epoch's eval predictions."""
    started = time.monotonic()
    torch.manual_seed(seed)
    fit_views, eval_views, scalers = _stage_inputs(torch, bundle, spec, fit_ids, eval_ids)
    dims = [bundle.dense[name].shape[1] for name in spec.views]
    model = _net(torch, spec, dims)
    optimiser = torch.optim.AdamW(model.parameters(), lr=spec.lr,
                                  weight_decay=spec.weight_decay)
    gain_target = torch.tensor([(labels[pid] - 1) / 4 for pid in fit_ids],
                               dtype=torch.float32)
    include_target = torch.tensor([1.0 if labels[pid] > 1 else 0.0 for pid in fit_ids],
                                  dtype=torch.float32)
    generator = torch.Generator()
    generator.manual_seed(seed)
    count = len(fit_ids)
    records, metrics, history = {}, {}, []
    for epoch in range(1, spec.epochs + 1):
        model.train()
        order = torch.randperm(count, generator=generator)
        running = 0.0
        for start in range(0, count, spec.batch_size):
            batch = order[start:start + spec.batch_size]
            views = [view[batch] for view in fit_views]
            optimiser.zero_grad(set_to_none=True)
            gain_out, include_logit = model(views)
            gain_loss = torch.nn.functional.mse_loss(gain_out, gain_target[batch])
            target = include_target[batch]
            if spec.label_smoothing:
                target = target * (1.0 - 2.0 * spec.label_smoothing) + spec.label_smoothing
            include_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                include_logit, target)
            loss = spec.gain_weight * gain_loss + spec.inclusion_weight * include_loss
            loss.backward()
            if spec.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
            optimiser.step()
            running += float(loss.detach()) * int(batch.numel())
        model.eval()
        with torch.no_grad():
            gain_out, include_logit = model(eval_views)
            gain_values = gain_out.detach().numpy().astype(np.float64)
            prob_values = torch.sigmoid(include_logit).detach().numpy().astype(np.float64)
        gain = {pid: float(value) for pid, value in zip(eval_ids, gain_values)}
        prob = {pid: float(value) for pid, value in zip(eval_ids, prob_values)}
        if not np.isfinite(gain_values).all() or not np.isfinite(prob_values).all():
            raise RuntimeError(f'{stage} epoch {epoch}: non-finite predictions')
        records[str(epoch)] = {'gain': gain, 'prob': prob}
        metrics[str(epoch)] = _stage_metrics(eval_ids, gain, prob, labels, chosen)
        history.append({'epoch': epoch, 'train_loss': running / count,
                        'eval_gain_mse': metrics[str(epoch)]['gain_mse'],
                        'eval_auc': metrics[str(epoch)]['auc'],
                        'eval_score': metrics[str(epoch)]['score']})
    del model, optimiser, fit_views, eval_views, gain_target, include_target
    return {'stage': stage, 'records': records, 'metrics': metrics,
            'history': history, 'scalers': scalers,
            'wall_seconds': time.monotonic() - started}


def pick_epoch(inner_metrics):
    """Highest inner canonical score; ties resolve to the earlier epoch."""
    best = None
    for key in sorted(inner_metrics, key=int):
        row = inner_metrics[key]
        candidate = (row['score'], -int(key), key)
        if best is None or candidate > best:
            best = candidate
    return int(best[2]), float(best[0])


def run_fold(dataset, bundle, split, spec, protocol_name, protocol_digest,
             epoch_policy, digest):
    """Train inner and outer stages for one outer fold; return its payload."""
    inner_fit, inner_evaluate = finetune.inner_split(dataset, split, spec.inner_size)
    if set(inner_fit) & set(inner_evaluate):
        raise ValueError(f'seed {split.seed}: inner split overlap')
    if set(inner_fit) | set(inner_evaluate) != set(split.fit):
        raise ValueError(f'seed {split.seed}: inner split does not cover outer fit rows')
    torch = _torch()
    inner = _train_stage(torch, bundle, spec, inner_fit, inner_evaluate,
                         dataset.labels, spec.model_seed + 2 * split.seed,
                         epoch_policy, 'inner')
    outer = _train_stage(torch, bundle, spec, split.fit, split.evaluate,
                         dataset.labels, spec.model_seed + 2 * split.seed + 1,
                         epoch_policy, 'outer')
    epoch, inner_score = pick_epoch(inner['metrics'])
    picked = outer['records'][str(epoch)]
    return {
        'seed': split.seed,
        'protocol': protocol_name,
        'protocol_digest': protocol_digest,
        'input_digest': digest,
        'source': source_digest(),
        'spec': spec.as_dict(),
        'epoch_policy': _policy_dict(epoch_policy),
        'selection': 'epoch picked by inner canonical score; outer metrics diagnostic only',
        'sizes': {'inner_fit': len(inner_fit), 'inner_evaluate': len(inner_evaluate),
                  'outer_fit': len(split.fit), 'outer_evaluate': len(split.evaluate)},
        'eval_ids': {'inner': list(inner_evaluate), 'outer': list(split.evaluate)},
        'all_epochs': {'inner': inner['records'], 'outer': outer['records']},
        'metrics': {'inner': inner['metrics'], 'outer': outer['metrics']},
        'history': {'inner': inner['history'], 'outer': outer['history']},
        'scalers': {'inner': inner['scalers'], 'outer': outer['scalers']},
        'picked': {'epoch': epoch, 'inner_score': inner_score,
                   'inner_metrics': inner['metrics'][str(epoch)],
                   'gain': picked['gain'], 'prob': picked['prob']},
        'wall_seconds': inner['wall_seconds'] + outer['wall_seconds'],
    }


def _score_fold(fold, labels, chosen):
    row = _stage_metrics(fold['eval_ids']['outer'], fold['picked']['gain'],
                         fold['picked']['prob'], labels, chosen)
    return {'seed': fold['seed'], 'epoch': fold['picked']['epoch'],
            'inner_score': fold['picked']['inner_score'], **row,
            'wall_seconds': fold.get('wall_seconds')}


def export_predictions(payloads, spec, digest, path):
    """Write a payload accepted by ``goal.py score-predictions``/nested tools.

    The ``inner`` block requires ``inner_size == 298`` to match those tools'
    membership check; the default satisfies this.
    """
    epochs, splits, inner, all_epochs = [], {}, {}, {}
    for fold in payloads:
        seed = str(fold['seed'])
        epochs.append({'seed': fold['seed'], 'epoch': fold['picked']['epoch'],
                       'inner_score': fold['picked']['inner_score']})
        splits[seed] = {'gain': fold['picked']['gain'], 'prob': fold['picked']['prob']}
        inner[seed] = {epoch: {'ids': fold['eval_ids']['inner'],
                               'gain': row['gain'], 'prob': row['prob']}
                       for epoch, row in fold['all_epochs']['inner'].items()}
        all_epochs[seed] = fold['all_epochs']['outer']
    payload = {'candidate': candidate_name(spec), 'digest': digest[:16],
               'hyper': spec.as_dict(), 'text': 'cached-bge-qwen-specter',
               'epochs': epochs, 'splits': splits, 'inner': inner,
               'all_epochs': all_epochs, 'input_digest': digest,
               'source': 'goal/metric_adapter.py'}
    _atomic_write(path, json.dumps(payload, indent=1) + '\n')
    return payload


def run(spec, protocol_name='selection', seeds='full', force=False,
        epoch_policy=None, out=None, export_predictions_path=None):
    """Resumable foldwise run; returns (summary, summary_path)."""
    from threadpoolctl import threadpool_limits

    epoch_policy = policy.Policy() if epoch_policy is None else epoch_policy
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset, protocol_name)
    selected_seeds = resolve_seeds(built, seeds)
    requested = set(selected_seeds)
    selected = [split for split in built if split.seed in requested]
    if len(selected) != len(selected_seeds):
        raise ValueError('manifest does not contain every requested seed')
    bundle = runner.build_bundle(use=spec.views)
    digest = compute_input_digest(bundle, built, spec, protocol_name, epoch_policy)
    protocol_digest = protocol.manifest_digest(built)
    directory = CACHE / digest
    folds_dir = directory / 'folds'
    payloads = []
    configured = False
    with threadpool_limits(limits=spec.threads):
        for split in selected:
            path = folds_dir / f'{split.seed}.json'
            payload = None if force else _load_fold(path, digest, split.seed)
            if payload is None:
                if not configured:
                    configure_threads(spec.threads)
                    configured = True
                payload = run_fold(dataset, bundle, split, spec, protocol_name,
                                   protocol_digest, epoch_policy, digest)
                _atomic_write(path, json.dumps(payload, sort_keys=True,
                                               separators=(',', ':')))
                gc.collect()
            payloads.append(payload)
    rows = [_score_fold(fold, bundle.labels, epoch_policy) for fold in payloads]
    scores = [row['score'] for row in rows]
    aucs = [row['auc'] for row in rows if row['auc'] is not None]
    summary = {
        'candidate': candidate_name(spec),
        'protocol': protocol_name,
        'protocol_digest': protocol_digest,
        'input_digest': digest,
        'source': source_digest(),
        'spec': spec.as_dict(),
        'epoch_policy': _policy_dict(epoch_policy),
        'seeds': [split.seed for split in selected],
        'repeats': len(rows),
        'mean': float(np.mean(scores)),
        'sd': float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        'q_mean': float(np.mean([row['q'] for row in rows])),
        'r_mean': float(np.mean([row['r'] for row in rows])),
        'selected_mean': float(np.mean([row['fraction'] for row in rows])),
        'auc_mean': float(np.mean(aucs)) if aucs else None,
        'picked_epochs': [{'seed': row['seed'], 'epoch': row['epoch'],
                           'inner_score': row['inner_score']} for row in rows],
        'rows': rows,
        'cache': str(directory.relative_to(protocol.ROOT)),
    }
    summary_path = Path(directory / 'summary.json' if out is None else out)
    _atomic_write(summary_path, json.dumps(summary, indent=1) + '\n')
    if export_predictions_path:
        export_predictions(payloads, spec, digest, export_predictions_path)
    return summary, summary_path
