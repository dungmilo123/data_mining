"""Replace frozen BGE with honestly fine-tuned vectors, retaining the other kernels.

Inner encoder features choose the epoch using inner kernel predictions only.
The outer kernel uses an independently full-outer-fit encoder at that epoch.
No outer label is available to either encoder or kernel fit.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
from reading_priority import data
from sklearn.metrics import roc_auc_score
from reading_priority.goal import binary_encoder as binary, finetune, policy, protocol, runner
from reading_priority.goal.cli import CANDIDATES


def load_features(path, ids, source, fold_digest, seed, epoch):
    """Reject another fold's supervised features before any head is fitted."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with np.load(path, allow_pickle=False) as cached:
        cached_ids = list(map(str, cached['ids']))
        vectors = np.asarray(cached['vectors'], dtype=np.float32)
        metadata = json.loads(str(cached['metadata']))
    expected = {'source_sha256': source['source_sha256'], 'fold_digest': fold_digest,
                'seed': seed, 'epoch': epoch, 'model': source['spec']['model'],
                'revision': source['spec']['revision'], 'hyper': source['hyper']}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f'{path}: supervised feature {key} mismatch')
    if len(cached_ids) != len(set(cached_ids)) or set(cached_ids) != set(ids):
        raise ValueError(f'{path}: feature population mismatch')
    if vectors.ndim != 2 or vectors.shape[0] != len(cached_ids) or not np.isfinite(vectors).all():
        raise ValueError(f'{path}: invalid feature matrix')
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=5e-5, rtol=0):
        raise ValueError(f'{path}: expected normalized encoder features')
    where = {pid: row for row, pid in enumerate(cached_ids)}
    return vectors[[where[pid] for pid in ids]]


def _file_identity(paths):
    result = {}
    for epoch, filename in paths.items():
        path = Path(filename)
        result[epoch] = binary._file_sha256(path if path.is_absolute() else ROOT / path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inner-predictions', type=Path, required=True)
    parser.add_argument('--refit-predictions', type=Path, required=True)
    parser.add_argument('--seeds', default=','.join(map(str, protocol.SEEDS)))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    inner = json.loads(args.inner_predictions.read_text())
    refit = json.loads(args.refit_predictions.read_text())
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset)
    manifest = protocol.manifest_digest(built)
    if any(payload['protocol_digest'] != manifest for payload in (inner, refit)):
        raise ValueError('prediction bundle differs from fixed selection manifest')
    if inner['spec'] != refit['spec'] or inner['hyper'] != refit['hyper']:
        raise ValueError('inner and full-fit encoders must have identical settings')
    seeds = set(map(int, args.seeds.split(',')))
    selected = [split for split in built if split.seed in seeds]
    if seeds != {split.seed for split in selected}:
        raise ValueError('seed is outside fixed manifest')
    allowed = {field.name for field in fields(binary.BinaryEncoder)} - {'name'}
    values = {**inner['spec'], **inner['hyper']}
    encoder = binary.BinaryEncoder(name='feature-source',
                                  **{key: value for key, value in values.items() if key in allowed})
    texts = binary._apply_instruction(finetune.training_texts(dataset, encoder.text), encoder.instruction)
    expected_inner = {fold.seed: fold for fold in binary.build_folds(encoder, dataset, selected, texts)}
    candidate = CANDIDATES['multi-specter']
    chosen = policy.Policy(blend=.75, fraction=.66)
    bundle = runner.build_bundle(runner.dense_blocks(candidate))
    identity = {'inner_sha256': binary._file_sha256(args.inner_predictions),
                'refit_sha256': binary._file_sha256(args.refit_predictions),
                'manifest': manifest, 'policy': vars(chosen),
                'source': binary._file_sha256(Path(__file__)),
                'runner': binary._file_sha256(Path(runner.__file__)),
                'training_sha256': binary._file_sha256(data.INPUTS['train.csv']),
                'candidate': asdict(candidate),
                'frozen_vectors': {key: hashlib.sha256(value.tobytes()).hexdigest()
                                   for key, value in bundle.dense.items()}}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache = ROOT / 'artifacts/goal3/encoder-kernel' / digest
    cache.mkdir(parents=True, exist_ok=True)
    rows, predictions, picks, all_inner = [], {}, [], {}
    for split in selected:
        seed = str(split.seed)
        inner_fold = expected_inner[split.seed]
        full_digest = binary._fold_digest(encoder, split, split.fit, (), texts,
                                         {pid: dataset.labels[pid] for pid in split.fit})
        if (inner['fold_digests'][seed] != inner_fold.digest or
                refit['fold_digests'][seed] != full_digest):
            raise ValueError('encoder features do not match current fitting data')
        inner_files, full_files = inner['embeddings'][seed], refit['embeddings'][seed]
        if set(inner_files) != set(full_files) or not inner_files:
            raise ValueError('inner/full-fit feature epochs differ')
        files = {'inner': _file_identity(inner_files), 'full': _file_identity(full_files)}
        path = cache / f'fold-{seed}.json'
        cached = json.loads(path.read_text()) if path.exists() else None
        if cached is None or cached['files'] != files:
            inner_predictions, best = {}, None
            for epoch in sorted(inner_files, key=int):
                vectors = load_features(inner_files[epoch], bundle.ids, inner,
                                        inner_fold.digest, split.seed, int(epoch))
                local = replace(bundle, dense={**bundle.dense, 'bge': vectors})
                gain, prob = runner.predict_ids(candidate, local, inner_fold.fit,
                                                inner_fold.inner_evaluate)
                _, measured = runner.score_rows('inner', gain, prob, inner_fold.inner_evaluate,
                                               dataset.labels, chosen)
                inner_predictions[epoch] = {'ids': list(inner_fold.inner_evaluate),
                                            'gain': gain, 'prob': prob}
                key = (measured['score'], -int(epoch))
                if best is None or key > best[0]:
                    best = (key, epoch)
            epoch = best[1]
            # The choice is frozen before any full-fit outer predictions exist.
            vectors = load_features(full_files[epoch], bundle.ids, refit, full_digest,
                                    split.seed, int(epoch))
            local = replace(bundle, dense={**bundle.dense, 'bge': vectors})
            gain, prob = runner.predict_ids(candidate, local, split.fit, split.evaluate)
            cached = {'files': files, 'epoch': int(epoch), 'inner_score': best[0][0],
                      'inner': inner_predictions, 'prediction': {'gain': gain, 'prob': prob}}
            binary._write_json_atomic(path, cached)
        prediction = cached['prediction']
        _, measured = runner.score_rows('outer', prediction['gain'], prediction['prob'],
                                        split.evaluate, dataset.labels, chosen)
        measured['auc'] = roc_auc_score([dataset.labels[pid] > 1 for pid in split.evaluate],
                                        [prediction['prob'][pid] for pid in split.evaluate])
        row = {'seed': split.seed, **measured}
        rows.append(row)
        picks.append({'seed': split.seed, 'epoch': cached['epoch'],
                      'inner_score': cached['inner_score']})
        predictions[seed], all_inner[seed] = prediction, cached['inner']
        print(json.dumps(row), flush=True)
    result = runner._result('finetuned-title-kernel', rows, chosen)
    output = {**result.summary(), 'auc': float(np.mean([row['auc'] for row in rows])),
              'identity': identity, 'encoder': encoder.spec(),
              'protocol_digest': manifest, 'picks': picks,
              'splits': predictions, 'inner': all_inner}
    binary._write_json_atomic(args.out, output)
    print(json.dumps({key: output[key] for key in ('mean', 'sd', 'q_mean', 'r_mean', 'auc')}))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
