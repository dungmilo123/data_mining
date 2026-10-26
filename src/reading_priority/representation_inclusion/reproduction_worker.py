"""Clean extraction/fits, real commit-boundary interruptions, and guarded replay."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ..data import ROOT, sha256
from ..splits import fingerprint
from . import cache, predictions
from .cache import verify_source
from .comparison import compare
from .config import RepresentationError, read_json
from .development import encode_candidate
from .diagnostic_summary import summarize
from .diagnostics import diagnose
from .guards import cache_only
from .io import inventory, verify_inventory, write_json
from .protocol import seal
from .report import main as report
from .reproduce import rebase_reference_locators
from .selection import choose, publish_equal


class PlannedInterruption(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run)
    seed = read_json(args.input)
    verify_source(seed['reproduction_source'])
    # Every registered reference is validated at this physical checkout first.
    actual_verify = predictions.verify_references
    def verified_logical_receipt():
        accepted, units, physical = actual_verify()
        material = {k: v for k, v in physical.items() if k != 'identity'}
        logical = rebase_reference_locators(material, ROOT, seed['logical_origin'])
        logical = seal(logical)
        if logical != seed['references']:
            # JSON list/tuple serialization is normalized by the canonical hash.
            if fingerprint(logical) != fingerprint(seed['references']):
                raise RepresentationError('relocated accepted-reference receipt differs beyond path locators')
        return accepted, units, logical
    predictions.verify_references = verified_logical_receipt
    verified_logical_receipt()
    before = inventory()
    if before != seed['preservation']:
        raise RepresentationError('restored historical preservation inventory differs')
    for name, value in [('execution-protocol', seed['execution_protocol']), ('references', seed['references']),
                         ('preservation', before), ('prior-evidence', seed['prior_evidence'])]:
        write_json(run / f'{name}.json', value, run)
    if any((run / name).exists() for name in ('embeddings', 'predictions', 'choices.json', 'comparison.json')):
        raise RepresentationError('clean run contains copied new caches or choices')
    stopped = encode_candidate(run, 'B', stop_after=1)
    first_shard = run / 'embeddings/B/shard-00000-00128.npz'
    shard_digest = sha256(first_shard)
    if stopped['fresh_shards'] != 1 or (run / 'embeddings/B/index.json').exists():
        raise RepresentationError('planned one-shard interruption did not occur')
    encode_candidate(run, 'B')
    if sha256(first_shard) != shard_digest:
        raise RepresentationError('completed native shard changed on resume')
    for candidate in 'CD':
        encode_candidate(run, candidate)
    committed, counts = [], {'new_fits': 0}
    actual_publish, actual_fit = cache.publish_probability_unit, predictions.fit_native
    def track_fit(*args, **kwargs):
        result = actual_fit(*args, **kwargs)
        counts['new_fits'] += 1
        return result
    def interrupt_after_ten(path, material, payload, target_run):
        actual_publish(path, material, payload, target_run)
        if material['candidate'] != 'A':
            committed.append((str(Path(path).relative_to(run)), sha256(path)))
            if len(committed) == 10:
                raise PlannedInterruption('ten newly fitted inclusion units committed')
    delivered = False
    with patch.object(predictions, 'fit_native', side_effect=track_fit):
        with patch.object(cache, 'publish_probability_unit', side_effect=interrupt_after_ten):
            try:
                predictions.fit_inclusion(run)
            except PlannedInterruption:
                delivered = True
        if not delivered or len(committed) != 10 or (run / 'predictions/index.json').exists():
            raise RepresentationError('planned ten-unit inclusion interruption did not occur')
        predictions.fit_inclusion(run)
    if counts['new_fits'] != 120 or not all(sha256(run / path) == digest for path, digest in committed):
        raise RepresentationError('inclusion resume duplicated fitting or mutated completed units')
    choose(run)
    compare(run)
    diagnose(run)
    publish_equal(run / 'diagnostic-summary.json', summarize(run), run)
    report(SimpleNamespace(run=str(run)))
    stable = ['predictions/index.json', 'choices.json', 'comparison.json', 'comparison.md',
              'classification.json', 'representation-diagnostics.json', 'selection-disagreements.json']
    hashes = {name: sha256(run / name) for name in stable}
    with cache_only():
        predictions.fit_inclusion(run)
        choose(run)
        compare(run)
        diagnose(run)
        report(SimpleNamespace(run=str(run)))
    after = {name: sha256(run / name) for name in stable}
    verify_inventory(before)
    proof = seal({'schema_version': 1, 'passed': hashes == after,
                  'first_native_shard_sha256': shard_digest, 'preserved_one_native_shard': sha256(first_shard) == shard_digest,
                  'committed_new_inclusion_units': committed,
                  'preserved_ten_new_inclusion_units': all(sha256(run / path) == digest for path, digest in committed),
                  'total_fresh_inclusion_fits': counts['new_fits'], 'fresh_gain_fits': 0,
                  'predictive_calibration_fits': 0, 'guarded_unchanged_replay': hashes == after,
                  'stable_before': hashes, 'stable_after': after,
                  'no_copied_new_vectors_predictions_choices': True, 'smoke_rows': 0,
                  'new_final_evaluations': 0})
    if not proof['passed']:
        raise RepresentationError('unchanged replay altered completed artifacts')
    write_json(run / 'integration-proofs.json', proof, run)
    print('clean extraction/fits/interruption/resume/guarded replay complete')


if __name__ == '__main__':
    main()
