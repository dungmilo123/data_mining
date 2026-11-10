"""Drivers for the isolated GPU supervised fine-tuning worker."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import data, splits as split_module
from ..metric import evaluate
from . import features, policy, protocol

ROOT = data.ROOT
WORKER = ROOT / 'runtimes' / 'gpu' / 'worker.py'
PYTHON = ROOT / 'runtimes' / 'gpu' / '.venv' / 'bin' / 'python'
CACHE = ROOT / 'artifacts' / 'goal' / 'finetune'


@dataclass(frozen=True)
class FineTune:
    name: str
    model: str = features.BGE_MODEL
    revision: str = features.BGE_REVISION
    text: str = 'title'
    epochs: int = 6
    lr: float = 3e-5
    batch_size: int = 32
    max_length: int = 64
    freeze_layers: int = 6
    weight_decay: float = 0.01
    dropout: float = 0.1
    label_smoothing: float = 0.05
    pooling: str = 'cls'
    seed: int = 20261028
    inner_size: int = 298

    def hyper(self):
        return {'epochs': self.epochs, 'lr': self.lr, 'batch_size': self.batch_size,
                'max_length': self.max_length, 'freeze_layers': self.freeze_layers,
                'weight_decay': self.weight_decay, 'dropout': self.dropout,
                'label_smoothing': self.label_smoothing, 'pooling': self.pooling}

    def digest(self, protocol_name='selection'):
        payload = {'model': self.model, 'revision': self.revision, 'text': self.text,
                   'hyper': self.hyper(), 'seed': self.seed, 'inner_size': self.inner_size,
                   'protocol': protocol_name,
                   'manifest': protocol.manifest_digest(protocol.ensure_splits(
                       protocol.load_training(), protocol_name))}
        import hashlib
        return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                         separators=(',', ':')).encode()).hexdigest()[:16]


def training_texts(dataset, mode, test=None):
    papers = list(dataset.papers) + (list(test.papers) if test is not None else [])
    titles = {p.id: p.title for p in papers}
    if mode == 'title':
        return titles
    if mode == 'title-abstract':
        abstracts = features.abstract_texts()
        split_name = {p.id: 'train' for p in dataset.papers}
        if test is not None:
            split_name.update({p.id: 'test' for p in test.papers})
        out = {}
        for paper in papers:
            abstract = abstracts.get((split_name[paper.id], paper.id), '')
            out[paper.id] = f'{paper.title}\n{abstract}'.strip() if abstract else paper.title
        return out
    raise ValueError(f'unknown text mode {mode!r}')


def inner_split(dataset, outer, size):
    """Grouped inner holdout inside the outer training rows, same venue mix."""
    fit_ids = set(outer.fit)
    subset = [p for p in dataset.papers if p.id in fit_ids]
    inner_fit, inner_evaluate = split_module.assign(subset, size, outer.seed + 1000,
                                                    quotas=protocol.QUOTAS)
    return tuple(inner_fit), tuple(inner_evaluate)


def build_request(candidate, dataset, built, texts):
    folds = []
    for outer in built:
        inner_fit, inner_evaluate = inner_split(dataset, outer, candidate.inner_size)
        overlapped = set(inner_fit) & set(inner_evaluate)
        if overlapped:
            raise ValueError('inner split overlap')
        if set(inner_fit) | set(inner_evaluate) != set(outer.fit):
            raise ValueError('inner split does not cover the outer training rows')
        folds.append({'seed': outer.seed, 'fit': list(inner_fit),
                      'inner_evaluate': list(inner_evaluate),
                      'evaluate': list(outer.evaluate)})
    fit_labels = {}
    for fold in folds:
        for pid in fold['fit']:
            fit_labels[pid] = dataset.labels[pid]
    return {'model': candidate.model, 'revision': candidate.revision,
            'seed': candidate.seed, 'hyper': candidate.hyper(),
            'texts': texts, 'labels': fit_labels,
            'local_files_only': False, 'folds': folds}


def run(candidate, dataset=None, built=None, force=False, protocol_name='selection'):
    dataset = protocol.load_training() if dataset is None else dataset
    built = protocol.ensure_splits(dataset, protocol_name) if built is None else built
    digest = candidate.digest(protocol_name)
    result_path = CACHE / f'{candidate.name}-{digest}.json'
    if result_path.exists() and not force:
        return json.loads(result_path.read_text(encoding='utf-8')), result_path
    texts = training_texts(dataset, candidate.text)
    request = build_request(candidate, dataset, built, texts)
    request_path = CACHE / f'{candidate.name}-{digest}-request.json'
    request_path.parent.mkdir(parents=True, exist_ok=True)
    request_path.write_text(json.dumps(request), encoding='utf-8')
    completion = subprocess.run([str(PYTHON), str(WORKER), '--request', str(request_path),
                                 '--result', str(result_path)], check=False,
                                capture_output=True, text=True)
    if completion.returncode != 0:
        raise RuntimeError(f'worker failed: {completion.stderr[-2000:]}')
    result = json.loads(result_path.read_text(encoding='utf-8'))
    result['request'] = str(request_path.relative_to(ROOT))
    result['candidate'] = candidate.name
    result_path.write_text(json.dumps(result), encoding='utf-8')
    return result, result_path


def choose_epochs(result, labels, chosen=policy.Policy()):
    """Per outer fold pick the epoch with the best inner canonical score."""
    picks = []
    for fold in result['folds']:
        best = None
        for row in fold['epochs']:
            inner_ids = row['inner']['ids']
            gain = dict(zip(inner_ids, row['inner']['gain']))
            prob = dict(zip(inner_ids, row['inner']['prob']))
            priorities = policy.apply(inner_ids, gain, prob, chosen)
            truth = [(pid, labels[pid]) for pid in inner_ids]
            ev = evaluate(truth, list(priorities.items()))
            key = (ev.score, -row['epoch'])
            if best is None or key > best[0]:
                best = (key, row, ev)
        picks.append({'seed': fold['seed'], 'epoch': best[1]['epoch'],
                      'inner_score': best[2].score, 'outer': best[1]['outer']})
    return picks


def run_deploy(candidate, epoch, dataset=None, force=False):
    """Fine-tune on all labelled rows and predict the supplied test titles."""
    dataset = protocol.load_training() if dataset is None else dataset
    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    digest = candidate.digest()
    result_path = CACHE / f'{candidate.name}-deploy-{epoch}-{digest}.json'
    if result_path.exists() and not force:
        return json.loads(result_path.read_text(encoding='utf-8')), result_path
    texts = training_texts(dataset, candidate.text, test)
    request = {'model': candidate.model, 'revision': candidate.revision,
               'seed': candidate.seed,
               'hyper': {**candidate.hyper(), 'epochs': epoch},
               'texts': texts, 'labels': dict(dataset.labels), 'local_files_only': False,
               'folds': [{'seed': 0, 'fit': [p.id for p in dataset.papers],
                          'inner_evaluate': [], 'evaluate': [p.id for p in test.papers]}]}
    request_path = CACHE / f'{candidate.name}-deploy-{epoch}-{digest}-request.json'
    request_path.parent.mkdir(parents=True, exist_ok=True)
    request_path.write_text(json.dumps(request), encoding='utf-8')
    completion = subprocess.run([str(PYTHON), str(WORKER), '--request', str(request_path),
                                 '--result', str(result_path)], check=False,
                                capture_output=True, text=True)
    if completion.returncode != 0:
        raise RuntimeError(f'worker failed: {completion.stderr[-2000:]}')
    payload = json.loads(result_path.read_text(encoding='utf-8'))
    row = payload['folds'][0]['epochs'][-1]
    payload = {'candidate': candidate.name, 'digest': digest, 'epoch': epoch,
               'text': candidate.text, 'hyper': candidate.hyper(),
               'wall_seconds': payload['wall_seconds'],
               'test': {'gain': dict(zip(row['outer']['ids'], row['outer']['gain'])),
                        'prob': dict(zip(row['outer']['ids'], row['outer']['prob']))}}
    result_path.write_text(json.dumps(payload), encoding='utf-8')
    return payload, result_path


def predictions(result, labels, chosen=policy.Policy()):
    picks = choose_epochs(result, labels, chosen)
    return {pick['seed']: {'gain': dict(zip(pick['outer']['ids'], pick['outer']['gain'])),
                           'prob': dict(zip(pick['outer']['ids'], pick['outer']['prob'])),
                           'epoch': pick['epoch'], 'inner_score': pick['inner_score']}
            for pick in picks}


def policy_grid(blends=(0.5, 0.75, 0.9, 1.0), fractions=(0.58, 0.62, 0.66, 0.70, 0.74)):
    return [policy.Policy(blend=b, fraction=f) for b in blends for f in fractions]


def tune_from_inner(payload, labels, grid=None):
    """Choose one policy and, under it, one epoch per fold using inner rows only."""
    grid = policy_grid() if grid is None else grid
    inner = payload['inner']
    scored = []
    for point in grid:
        per_fold = []
        for seed, epochs in sorted(inner.items()):
            best = None
            for epoch, preds in sorted(epochs.items(), key=lambda kv: int(kv[0])):
                ids = preds['ids']
                priorities = policy.apply(ids, preds['gain'], preds['prob'], point)
                ev = evaluate([(pid, labels[pid]) for pid in ids],
                              list(priorities.items()))
                if best is None or ev.score > best[0]:
                    best = (ev.score, int(epoch))
            per_fold.append(best)
        scored.append((float(np.mean([s for s, _ in per_fold])), point, per_fold))
    scored.sort(key=lambda row: -row[0])
    best_mean, best_point, per_fold = scored[0]
    selections = {seed: {'epoch': epoch, 'inner_score': score}
                  for seed, (score, epoch) in zip(sorted(inner), per_fold)}
    return best_point, best_mean, selections


def save_predictions(candidate, result, labels, path, chosen=policy.Policy(),
                     protocol_name='selection'):
    picked = predictions(result, labels, chosen)
    payload = {'candidate': candidate.name, 'digest': candidate.digest(protocol_name),
               'protocol': protocol_name,
               'hyper': candidate.hyper(), 'text': candidate.text,
               'epochs': [{'seed': k, 'epoch': v['epoch'],
                           'inner_score': v['inner_score']} for k, v in
                          sorted(picked.items())],
               'splits': {str(k): {'gain': v['gain'], 'prob': v['prob']}
                          for k, v in picked.items()},
               'inner': {str(fold['seed']): {str(row['epoch']): {
                   'ids': row['inner']['ids'],
                   'gain': dict(zip(row['inner']['ids'], row['inner']['gain'])),
                   'prob': dict(zip(row['inner']['ids'], row['inner']['prob']))}
                   for row in fold['epochs']} for fold in result['folds']},
               'all_epochs': {str(fold['seed']): {str(row['epoch']): {
                   'gain': dict(zip(row['outer']['ids'], row['outer']['gain'])),
                   'prob': dict(zip(row['outer']['ids'], row['outer']['prob']))}
                   for row in fold['epochs']} for fold in result['folds']}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload), encoding='utf-8')
    return payload
