"""Refit a local binary encoder on all outer.fit after inner epoch selection.

The supplied predictions must come from goal_binary.py. Inner predictions stay
out-of-training from that run. A fresh model per fold fits only outer.fit and
emits outer predictions for the same epochs; no outer truth selects an epoch.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority.goal import binary_encoder as binary, finetune, policy, protocol, runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--seeds', help='subset of seeds present in the supplied local run')
    parser.add_argument('--protocol', choices=('selection', 'confirmation'), default='selection')
    parser.add_argument('--memory-fraction', type=float, default=.6)
    parser.add_argument('--fraction', type=float, default=.66)
    parser.add_argument('--blend', type=float, default=.75)
    parser.add_argument('--export-embeddings', action='store_true',
                        help='export pooled vectors per epoch; also inherited from the source')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.predictions.read_text())
    if 'spec' not in source or 'gain_head' not in source.get('hyper', {}):
        raise ValueError('refit requires a local goal_binary.py prediction bundle')
    dataset = protocol.load_training()
    built = protocol.ensure_splits(dataset, args.protocol)
    manifest = protocol.manifest_digest(built)
    if source['protocol_digest'] != manifest:
        raise ValueError('input prediction manifest differs from requested protocol')
    allowed = {field.name for field in fields(binary.BinaryEncoder)}
    values = {**source['spec'], **source['hyper']}
    values['export_embeddings'] = bool(
        args.export_embeddings or source.get('hyper', {}).get('export_embeddings', False))
    encoder = binary.BinaryEncoder(
        name=source['candidate'] + '-fullfit',
        **{name: value for name, value in values.items() if name in allowed and name != 'name'})
    seeds = set(map(int, args.seeds.split(','))) if args.seeds else set(map(int, source['inner']))
    selected = [split for split in built if split.seed in seeds]
    if seeds != {split.seed for split in selected}:
        raise ValueError('seed is outside fixed manifest')
    chosen = policy.Policy(blend=args.blend, fraction=args.fraction)
    texts = binary._apply_instruction(finetune.training_texts(dataset, encoder.text), encoder.instruction)
    picks, folds = {}, []
    # Freeze each epoch choice before invoking any full-fit worker.
    for split in selected:
        seed = str(split.seed)
        _, inner_ids = finetune.inner_split(dataset, split, encoder.inner_size)
        best = None
        epochs = source['inner'][seed]
        for epoch, prediction in epochs.items():
            if set(prediction['ids']) != set(inner_ids):
                raise ValueError('inner membership mismatch')
            _, scored = runner.score_rows('inner', prediction['gain'], prediction['prob'],
                                           inner_ids, dataset.labels, chosen)
            key = (scored['score'], -int(epoch))
            if best is None or key > best[0]:
                best = (key, int(epoch))
        picks[seed] = {'epoch': best[1], 'inner_score': best[0][0]}
        labels = {pid: int(dataset.labels[pid]) for pid in split.fit}
        digest = binary._fold_digest(encoder, split, split.fit, (), texts, labels)
        folds.append(binary.Fold(split.seed, tuple(split.fit), (), tuple(split.evaluate), labels, digest))
    source_sha = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    identity = {'source_predictions_sha256': source_sha, 'manifest': manifest,
                'encoder': encoder.spec(), 'binary_source': binary.source_sha256(),
                'refit_source': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache = ROOT / 'artifacts/goal3/refit' / digest
    cache.mkdir(parents=True, exist_ok=True)
    existing = {fold.seed: binary._cached_fold(cache, fold, encoder=encoder)
                for fold in folds}
    missing = [fold for fold in folds if existing[fold.seed] is None]
    if missing:
        request = {'model': encoder.model, 'revision': encoder.revision,
                   'seed': encoder.seed, 'hyper': encoder.hyper(),
                   'source_sha256': binary.source_sha256(), 'texts': texts,
                   'local_files_only': True, 'memory_fraction': args.memory_fraction,
                   'folds': [binary._request_fold(fold) for fold in missing]}
        request_tag = hashlib.sha256(
            json.dumps([fold.digest for fold in missing]).encode()).hexdigest()[:12]
        request_path = cache / f'request-{request_tag}.json'
        binary._write_json_atomic(request_path, request)
        subprocess.run([str(binary.PYTHON), str(binary.WORKER), '--request', str(request_path),
                        '--result', str(cache / f'result-{request_tag}.json'), '--fold-dir', str(cache),
                        '--threads', '2'], check=True)
    prediction_map, all_epochs, embeddings = {}, {}, {}
    for fold in folds:
        entry = binary._cached_fold(cache, fold, encoder=encoder)
        if entry is None:
            raise RuntimeError(f'invalid full-fit cache for seed {fold.seed}')
        seed = str(fold.seed)
        paths = binary.embedding_paths(cache, entry)
        if paths:
            embeddings[seed] = paths
        all_epochs[seed] = {}
        for row in entry['epochs']:
            outer = row['outer']
            if set(outer['ids']) != set(fold.evaluate):
                raise ValueError('outer membership mismatch')
            all_epochs[seed][str(row['epoch'])] = {
                'gain': dict(zip(outer['ids'], outer['gain'])),
                'prob': dict(zip(outer['ids'], outer['prob']))}
        prediction_map[seed] = all_epochs[seed][str(picks[seed]['epoch'])]
    result = runner.score_predictions(encoder.name, selected, prediction_map,
                                      dataset.labels, chosen)
    output = {**result.summary(), 'protocol': args.protocol, 'protocol_digest': manifest,
              'spec': encoder.spec(), 'hyper': encoder.hyper(), 'identity': identity,
              'source_sha256': binary.source_sha256(),
              'fold_digests': {str(fold.seed): fold.digest for fold in folds},
              'embeddings': embeddings,
              'source_predictions': str(args.predictions), 'refit_cache': str(cache),
              'epochs': [{'seed': int(seed), **pick} for seed, pick in picks.items()],
              'inner': {str(split.seed): source['inner'][str(split.seed)] for split in selected},
              'all_epochs': all_epochs, 'splits': prediction_map}
    binary._write_json_atomic(args.out, output)
    print(json.dumps({key: value for key, value in output.items()
                      if key in ('candidate', 'mean', 'sd', 'q_mean', 'r_mean', 'selected_mean')}, indent=1))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
