"""Driver for the isolated binary-inclusion GPU encoder worker.

Each outer fold is trained on ``outer.fit`` minus a grouped inner holdout
(``finetune.inner_split``) with an explicit ``P(Label>1)`` BCE head and a
conditional gain head on the pinned BGE encoder. The worker returns every
epoch's inner and outer predictions; epoch choice here uses the inner rows only.
Outer metrics are reported for the chosen epoch and never feed the choice.

Per-fold caches are atomic and bound to the worker/driver source hash, the model
spec, the split manifest digest, the fold membership, the fold labels and the
fold texts. ``BinaryEncoder.export_embeddings`` additionally stores one atomic
``ids``/``vectors``/``metadata`` NPZ per fold and epoch, referenced by path from
the fold cache; it never changes the trained heads or predictions. The module
never imports torch and never trains in-process.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import data
from ..metric import evaluate
from . import features, finetune, policy, protocol

ROOT = data.ROOT
WORKER = ROOT / 'runtimes' / 'gpu' / 'binary_worker.py'
PYTHON = ROOT / 'runtimes' / 'gpu' / '.venv' / 'bin' / 'python'
CACHE = ROOT / 'artifacts' / 'goal-binary'
SCORING_POLICY = policy.Policy(blend=0.75, fraction=0.66)
LORA_TARGETS = ('q_proj', 'v_proj')
LORA_QUANTIZATION = {'load_in_4bit': True, 'bnb_4bit_quant_type': 'nf4',
                     'bnb_4bit_use_double_quant': True,
                     'bnb_4bit_compute_dtype': 'bfloat16'}
LORA_GRADIENT_CHECKPOINTING = {'enabled': True, 'use_reentrant': False}


@dataclass(frozen=True)
class BinaryEncoder:
    """Binary-inclusion fine-tune spec; hashes cover every modelling choice."""
    name: str
    model: str = features.BGE_MODEL
    revision: str = features.BGE_REVISION
    text: str = 'title'
    epochs: int = 6
    lr: float = 3e-5
    head_lr: float = 1e-3
    batch_size: int = 32
    max_length: int = 64
    freeze_layers: int = 6
    weight_decay: float = 0.01
    dropout: float = 0.1
    bce_weight: float = 1.0
    gain_weight: float = 0.5
    warmup_fraction: float = 0.1
    pooling: str = 'cls-raw'
    gain_head: str = 'ordinal'
    seed: int = 20261029
    inner_size: int = 298
    lora_rank: int = 0
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    instruction: str = ''
    normalize_pooling: bool = False
    export_embeddings: bool = False

    def __post_init__(self):
        if not self.name:
            raise ValueError('name is required')
        if self.epochs < 1:
            raise ValueError('epochs must be positive')
        if self.lr <= 0 or self.head_lr <= 0:
            raise ValueError('learning rates must be positive')
        if self.batch_size < 1 or self.max_length < 8:
            raise ValueError('invalid batch size or sequence length')
        if self.freeze_layers < 0:
            raise ValueError('freeze_layers must be nonnegative')
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError('dropout must be within [0, 1)')
        if self.bce_weight < 0 or self.gain_weight < 0:
            raise ValueError('loss weights must be nonnegative')
        if not 0.0 <= self.warmup_fraction < 1.0:
            raise ValueError('warmup_fraction must be within [0, 1)')
        if self.pooling not in ('cls-raw', 'cls', 'mean', 'last'):
            raise ValueError(f'unknown pooling mode {self.pooling!r}')
        if self.gain_head not in ('ordinal', 'regression'):
            raise ValueError(f'unknown gain head {self.gain_head!r}')
        if self.inner_size < 1:
            raise ValueError('inner_size must be positive')
        if (not isinstance(self.lora_rank, int) or isinstance(self.lora_rank, bool)
                or self.lora_rank < 0):
            raise ValueError('lora_rank must be a nonnegative integer')
        if (not isinstance(self.lora_alpha, int)
                or isinstance(self.lora_alpha, bool) or self.lora_alpha <= 0):
            raise ValueError('lora_alpha must be a positive integer')
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError('lora_dropout must be within [0, 1)')
        if not isinstance(self.instruction, str):
            raise ValueError('instruction must be a string')
        if not isinstance(self.export_embeddings, bool):
            raise ValueError('export_embeddings must be a boolean')
        if self.lora_rank > 0:
            if self.freeze_layers != 0:
                raise ValueError('LoRA requires freeze_layers == 0')
            if self.pooling != 'last':
                raise ValueError("LoRA requires pooling == 'last'")

    def hyper(self):
        hyper = {'epochs': self.epochs, 'lr': self.lr, 'head_lr': self.head_lr,
                 'batch_size': self.batch_size, 'max_length': self.max_length,
                 'freeze_layers': self.freeze_layers,
                 'weight_decay': self.weight_decay, 'dropout': self.dropout,
                 'bce_weight': self.bce_weight, 'gain_weight': self.gain_weight,
                 'warmup_fraction': self.warmup_fraction, 'pooling': self.pooling,
                 'gain_head': self.gain_head, 'lora_rank': self.lora_rank,
                 'lora_alpha': self.lora_alpha, 'lora_dropout': self.lora_dropout,
                 'normalize_pooling': self.normalize_pooling}
        if self.export_embeddings:
            hyper['export_embeddings'] = True
        if self.lora_rank > 0:
            hyper['lora_targets'] = list(LORA_TARGETS)
        return hyper

    def spec(self):
        spec = {'model': self.model, 'revision': self.revision,
                'text': self.text, 'instruction': self.instruction,
                'seed': self.seed, 'inner_size': self.inner_size,
                'hyper': self.hyper()}
        if self.lora_rank > 0:
            spec['quantization'] = dict(LORA_QUANTIZATION)
            spec['gradient_checkpointing'] = dict(LORA_GRADIENT_CHECKPOINTING)
        return spec


@dataclass(frozen=True)
class Fold:
    seed: int
    fit: tuple
    inner_evaluate: tuple
    evaluate: tuple
    labels: dict
    digest: str


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@functools.lru_cache(maxsize=1)
def source_sha256():
    """Bind source and pinned GPU/add-on runtimes before reusing fitted folds."""
    payload = {'worker': _file_sha256(WORKER), 'driver': _file_sha256(Path(__file__)),
               'gpu_lock': _file_sha256(ROOT / 'runtimes/gpu/uv.lock')}
    vendor = ROOT / 'artifacts/goal3/vendor'
    payload['addons'] = {
        str(path.relative_to(ROOT)): _file_sha256(path)
        for name in ('peft', 'accelerate', 'bitsandbytes')
        for path in sorted(vendor.glob(f'{name}-*.dist-info/METADATA'))}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _fold_digest(encoder, split, fit, inner_evaluate, texts, labels):
    text_hash = hashlib.sha256(json.dumps(
        {pid: texts[pid] for pid in list(fit) + list(inner_evaluate) +
         list(split.evaluate)}, sort_keys=True).encode()).hexdigest()
    body = {'spec': encoder.spec(), 'seed': split.seed,
            'fit': list(fit), 'inner_evaluate': list(inner_evaluate),
            'evaluate': list(split.evaluate),
            'labels': {pid: int(labels[pid]) for pid in fit},
            'texts': text_hash}
    return hashlib.sha256(json.dumps(body, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()[:16]


def _cache_digest(encoder, protocol_digest, folds):
    body = {'source': source_sha256(), 'protocol': protocol_digest,
            'folds': [[fold.seed, fold.digest] for fold in folds]}
    return hashlib.sha256(json.dumps(body, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()[:16]


def _slug(name):
    return ''.join(char if char.isalnum() or char in '-_.' else '-'
                   for char in name)


def _apply_instruction(texts, instruction):
    """Apply the fixed instruction prompt once, before digests and requests."""
    if not instruction:
        return texts
    return {pid: f'Instruct: {instruction}\nQuery:{text}'
            for pid, text in texts.items()}


def build_folds(encoder, dataset, built, texts):
    """Grouped inner holdout per outer split; labels stay inside each fold."""
    folds = []
    for split in built:
        inner_fit, inner_evaluate = finetune.inner_split(dataset, split,
                                                         encoder.inner_size)
        inner_fit, inner_evaluate = tuple(inner_fit), tuple(inner_evaluate)
        if set(inner_fit) & set(inner_evaluate):
            raise ValueError(f'seed {split.seed}: inner split overlap')
        if set(inner_fit) | set(inner_evaluate) != set(split.fit):
            raise ValueError(f'seed {split.seed}: inner split does not cover '
                             'the outer training rows')
        missing = [pid for pid in inner_fit + inner_evaluate + split.evaluate
                   if pid not in texts]
        if missing:
            raise ValueError(f'seed {split.seed}: missing text for {missing[:3]}')
        labels = {pid: int(dataset.labels[pid]) for pid in inner_fit}
        digest = _fold_digest(encoder, split, inner_fit, inner_evaluate, texts,
                              labels)
        folds.append(Fold(split.seed, inner_fit, inner_evaluate,
                          tuple(split.evaluate), labels, digest))
    return folds


def _fold_path(cache, seed):
    return Path(cache) / f'fold-{seed}.json'


EXPORT_KEYS = ('ids', 'vectors', 'metadata')


def _export_ids(fold):
    """Fold rows whose encoder vectors are exported, each exactly once."""
    ids = list(dict.fromkeys(fold.fit))
    seen = set(ids)
    for pid in list(fold.inner_evaluate) + list(fold.evaluate):
        if pid not in seen:
            seen.add(pid)
            ids.append(pid)
    return ids


def _valid_embedding(cache, fold, row, encoder):
    """Validate one optional export against its fold, source and spec identity."""
    reference = row.get('embedding_path')
    if not isinstance(reference, str) or not reference:
        return False
    relative = Path(reference)
    if relative.is_absolute() or relative.name != reference:
        return False
    path = Path(cache) / relative
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(EXPORT_KEYS):
                return False
            ids = [str(pid) for pid in archive['ids'].tolist()]
            vectors = archive['vectors']
            metadata = json.loads(str(archive['metadata'].item()))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False
    if not isinstance(metadata, dict):
        return False
    expected = {'source_sha256': source_sha256(), 'fold_digest': fold.digest,
                'seed': fold.seed, 'epoch': row.get('epoch'),
                'model': encoder.model, 'revision': encoder.revision,
                'hyper': encoder.hyper()}
    for key, value in expected.items():
        if metadata.get(key) != value:
            return False
    if ids != _export_ids(fold):
        return False
    if vectors.dtype != np.float32 or vectors.ndim != 2:
        return False
    if vectors.shape[0] != len(ids) or vectors.shape[1] < 1:
        return False
    if not np.isfinite(vectors).all():
        return False
    return True


def embedding_paths(cache, entry):
    """Per-epoch repo-relative NPZ paths recorded in one fold cache entry."""
    root = Path(ROOT).resolve()
    paths = {}
    for row in entry['epochs']:
        reference = row.get('embedding_path')
        if reference is None:
            continue
        path = (Path(cache) / reference).resolve()
        paths[str(row['epoch'])] = str(path.relative_to(root))
    return paths


def _cached_fold(cache, fold, force=False, encoder=None):
    """Load and validate one fold cache; ``None`` means it must be recomputed.

    With ``encoder.export_embeddings`` the cache is reusable only when every
    epoch carries an export whose identity and membership match this fold.
    """
    if force:
        return None
    path = _fold_path(cache, fold.seed)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get('digest') != fold.digest or payload.get('seed') != fold.seed:
        return None
    if payload.get('source') != source_sha256():
        return None
    epochs = payload.get('epochs')
    if not isinstance(epochs, list) or not epochs:
        return None
    for row in epochs:
        if not isinstance(row, dict):
            return None
        inner = row.get('inner')
        outer = row.get('outer')
        if not isinstance(inner, dict) or not isinstance(outer, dict):
            return None
        if set(inner.get('ids', [])) != set(fold.inner_evaluate):
            return None
        if set(outer.get('ids', [])) != set(fold.evaluate):
            return None
        for block in (inner, outer):
            ids = block['ids']
            for key in ('gain', 'prob'):
                values = block.get(key)
                if not isinstance(values, list) or len(values) != len(ids):
                    return None
        if encoder is not None and encoder.export_embeddings:
            if not _valid_embedding(cache, fold, row, encoder):
                return None
    return payload


def _request_fold(fold):
    return {'seed': fold.seed, 'fit': list(fold.fit),
            'inner_evaluate': list(fold.inner_evaluate),
            'evaluate': list(fold.evaluate), 'labels': dict(fold.labels),
            'digest': fold.digest}


def _select_splits(built, seeds):
    if seeds is None:
        return tuple(built)
    wanted = {int(seed) for seed in seeds}
    selected = tuple(split for split in built if split.seed in wanted)
    missing = wanted - {split.seed for split in selected}
    if missing:
        raise ValueError(f'seeds outside the fixed protocol: {sorted(missing)}')
    if not selected:
        raise ValueError('no split seeds selected')
    return selected


def _auc(truth, scores):
    """Rank AUC of ``P(Label>1)``; diagnostic only, never used for selection."""
    labels = np.asarray([1.0 if label > 1 else 0.0 for label in truth],
                        dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if labels.shape != values.shape:
        raise ValueError('AUC inputs differ in length')
    positives = float(labels.sum())
    negatives = float(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return float('nan')
    order = np.argsort(values, kind='mergesort')
    ordered = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(ordered):
        stop = start
        while stop + 1 < len(ordered) and ordered[stop + 1] == ordered[start]:
            stop += 1
        ranks[order[start:stop + 1]] = (start + stop) / 2.0 + 1.0
        start = stop + 1
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2.0)
                 / (positives * negatives))


def _write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(payload), encoding='utf-8')
    os.replace(temporary, path)


def _epoch_maps(folds, entries):
    """Per-epoch maps in the fine-tune prediction schema for nested tooling."""
    inner_map, outer_map = {}, {}
    for fold, entry in zip(folds, entries):
        inner_epochs, outer_epochs = {}, {}
        for row in entry['epochs']:
            key = str(row['epoch'])
            ids = row['inner']['ids']
            inner_epochs[key] = {
                'ids': ids,
                'gain': dict(zip(ids, row['inner']['gain'])),
                'prob': dict(zip(ids, row['inner']['prob']))}
            if 'cond_gain' in row['inner']:
                inner_epochs[key]['cond_gain'] = dict(
                    zip(ids, row['inner']['cond_gain']))
            ids = row['outer']['ids']
            outer_epochs[key] = {
                'gain': dict(zip(ids, row['outer']['gain'])),
                'prob': dict(zip(ids, row['outer']['prob']))}
            if 'cond_gain' in row['outer']:
                outer_epochs[key]['cond_gain'] = dict(
                    zip(ids, row['outer']['cond_gain']))
        inner_map[str(fold.seed)] = inner_epochs
        outer_map[str(fold.seed)] = outer_epochs
    return inner_map, outer_map


def _summarize(folds, entries, labels, chosen):
    """Inner-only epoch choice, then honest outer scoring of that choice."""
    rows = []
    selected = {}
    for fold, entry in zip(folds, entries):
        best = None
        for row in entry['epochs']:
            ids = row['inner']['ids']
            gain = dict(zip(ids, row['inner']['gain']))
            prob = dict(zip(ids, row['inner']['prob']))
            priorities = policy.apply(ids, gain, prob, chosen)
            evaluation = evaluate([(pid, labels[pid]) for pid in ids],
                                  list(priorities.items()))
            key = (evaluation.score, -int(row['epoch']))
            if best is None or key > best[0]:
                best = (key, row, evaluation)
        _, row, inner_evaluation = best
        ids = row['outer']['ids']
        gain = dict(zip(ids, row['outer']['gain']))
        prob = dict(zip(ids, row['outer']['prob']))
        priorities = policy.apply(ids, gain, prob, chosen)
        policy.validate(priorities)
        selected[str(fold.seed)] = {'gain': gain, 'prob': prob}
        if 'cond_gain' in row['outer']:
            selected[str(fold.seed)]['cond_gain'] = dict(
                zip(ids, row['outer']['cond_gain']))
        outer_evaluation = evaluate([(pid, labels[pid]) for pid in ids],
                                    list(priorities.items()))
        rows.append({
            'seed': fold.seed, 'epoch': int(row['epoch']),
            'score': outer_evaluation.score, 'q': outer_evaluation.q,
            'r': outer_evaluation.r, 'selected': outer_evaluation.n_selected,
            'fraction': outer_evaluation.selection_fraction,
            'inner_score': inner_evaluation.score,
            'inner_q': inner_evaluation.q, 'inner_r': inner_evaluation.r,
            'inner_auc': _auc([labels[pid] for pid in row['inner']['ids']],
                              row['inner']['prob']),
            'outer_auc': _auc([labels[pid] for pid in ids], row['outer']['prob'])})
    scores = [row['score'] for row in rows]
    summary = {
        'rows': rows,
        'mean': float(np.mean(scores)),
        'sd': float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        'q_mean': float(np.mean([row['q'] for row in rows])),
        'r_mean': float(np.mean([row['r'] for row in rows])),
        'selected_mean': float(np.mean([row['fraction'] for row in rows])),
        'inner_mean': float(np.mean([row['inner_score'] for row in rows])),
        'inner_auc_mean': float(np.nanmean([row['inner_auc'] for row in rows])),
        'outer_auc_mean': float(np.nanmean([row['outer_auc'] for row in rows])),
        'min': float(np.min(scores)), 'max': float(np.max(scores))}
    return summary, selected


def run(encoder, dataset=None, built=None, seeds=None, protocol_name='selection',
        force=False, memory_fraction=0.6, threads=2, chosen=None, out=None):
    """Fit every requested fold, resume valid caches, and summarize the run."""
    dataset = protocol.load_training() if dataset is None else dataset
    all_splits = (protocol.ensure_splits(dataset, protocol_name)
                  if built is None else tuple(built))
    selected = _select_splits(all_splits, seeds)
    protocol_digest = protocol.manifest_digest(all_splits)
    memory_fraction = float(memory_fraction)
    if not 0.0 < memory_fraction <= 1.0:
        raise ValueError('memory_fraction must be within (0, 1]')
    threads = int(threads)
    if not 1 <= threads <= 2:
        raise ValueError('threads must be 1 or 2')
    chosen = SCORING_POLICY if chosen is None else chosen
    texts = finetune.training_texts(dataset, encoder.text)
    texts = _apply_instruction(texts, encoder.instruction)
    folds = build_folds(encoder, dataset, selected, texts)
    digest = _cache_digest(encoder, protocol_digest, folds)
    cache = CACHE / f'{_slug(encoder.name)}-{digest}'
    cache.mkdir(parents=True, exist_ok=True)
    cached = {fold.seed: _cached_fold(cache, fold, force=force, encoder=encoder)
              for fold in folds}
    missing = [fold for fold in folds if cached[fold.seed] is None]
    if missing:
        if not PYTHON.exists():
            raise SystemExit('GPU runtime missing; run '
                             '`uv sync --project runtimes/gpu` first')
        seeds_tag = f'{min(fold.seed for fold in missing)}-{max(fold.seed for fold in missing)}'
        request_path = cache / f'request-{seeds_tag}.json'
        result_path = cache / f'result-{seeds_tag}.json'
        needed = sorted({pid for fold in missing
                         for pid in list(fold.fit) + list(fold.inner_evaluate) +
                         list(fold.evaluate)})
        request = {'model': encoder.model, 'revision': encoder.revision,
                   'seed': encoder.seed, 'hyper': encoder.hyper(),
                   'source_sha256': source_sha256(),
                   'texts': {pid: texts[pid] for pid in needed},
                   'local_files_only': False,
                   'memory_fraction': memory_fraction,
                   'folds': [_request_fold(fold) for fold in missing]}
        _write_json_atomic(request_path, request)
        print(json.dumps({'cache': str(cache.relative_to(ROOT)),
                          'missing_folds': [fold.seed for fold in missing]}),
              flush=True)
        completion = subprocess.run(
            [str(PYTHON), str(WORKER), '--request', str(request_path),
             '--result', str(result_path), '--fold-dir', str(cache),
             '--threads', str(threads)],
            check=False, text=True, stderr=subprocess.PIPE)
        if completion.returncode != 0:
            raise RuntimeError(f'worker failed: {completion.stderr[-2000:]}')
        for fold in missing:
            cached[fold.seed] = _cached_fold(cache, fold, encoder=encoder)
            if cached[fold.seed] is None:
                raise RuntimeError(
                    f'worker did not produce a valid cache for seed {fold.seed}: '
                    f'{result_path}')
    entries = [cached[fold.seed] for fold in folds]
    summary, selected = _summarize(folds, entries, dataset.labels, chosen)
    inner_map, outer_map = _epoch_maps(folds, entries)
    embeddings = {str(fold.seed): embedding_paths(cache, entry)
                  for fold, entry in zip(folds, entries)}
    embeddings = {seed: paths for seed, paths in embeddings.items() if paths}
    payload = {
        'candidate': encoder.name,
        'spec': encoder.spec(),
        'hyper': encoder.hyper(),
        'source_sha256': source_sha256(),
        'cache_digest': digest,
        'protocol': protocol_name,
        'protocol_digest': protocol_digest,
        'seeds': [fold.seed for fold in folds],
        'fold_digests': {str(fold.seed): fold.digest for fold in folds},
        'cache': str(cache.relative_to(ROOT)),
        'embeddings': embeddings,
        'policy': vars(chosen),
        'wall_seconds': round(sum(entry.get('wall_seconds') or 0.0
                                  for entry in entries), 2),
        'folds': [{'seed': fold.seed, 'digest': fold.digest,
                   'wall_seconds': entry.get('wall_seconds'),
                   'epochs': entry['epochs']}
                  for fold, entry in zip(folds, entries)],
        'splits': selected,
        'inner': inner_map,
        'all_epochs': outer_map,
        'epochs': [{'seed': row['seed'], 'epoch': row['epoch'],
                    'inner_score': row['inner_score']}
                   for row in summary['rows']],
        **summary,
    }
    summary_path = Path(out) if out else cache / 'summary.json'
    _write_json_atomic(summary_path, payload)
    return payload, summary_path
