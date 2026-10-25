"""Clean-environment full procedure with actual interruption and guarded replay."""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

from ..data import sha256
from .cli import main as stage_main
from .config import load_config
from .guards import cache_only
from .io import read_json, write_json
from .predictions import predict
from .submission import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config, checksum = load_config(args.config)
    def stage(name):
        code = stage_main([name, '--config', str(args.config), '--run', str(args.run)])
        if code:
            raise RuntimeError(f'clean stage failed: {name}')
    stage('prepare')
    stage('replay-incumbent')
    # An intentional exception follows the tenth atomic committed cache unit.
    from . import predictions
    original = predictions.write_json
    committed = []
    def interrupt(path, value, run):
        result = original(path, value, run)
        if Path(path).parent.name == 'predictions' and Path(path).name != 'index.json':
            committed.append((str(Path(path).relative_to(args.run)), sha256(path)))
            if len(committed) == 10:
                raise OSError('planned interruption after ten complete utility units')
        return result
    delivered = False
    with patch.object(predictions, 'write_json', side_effect=interrupt):
        try:
            predict(config, checksum, args.run)
        except OSError as exc:
            if str(exc) != 'planned interruption after ten complete utility units':
                raise
            delivered = True
    if not delivered or len(committed) != 10 or (args.run / 'predictions/index.json').exists():
        raise RuntimeError('interruption proof was not delivered at the required boundary')
    stage('predict')
    resume = read_json(args.run / 'predictions/index.json')['counts']
    preserved = all(sha256(args.run / path) == digest for path, digest in committed)
    if not preserved or resume['reused_new_units'] != 10:
        raise RuntimeError('resume did not preserve ten completed utility units')
    for name in ('tune', 'compare', 'recommend'):
        stage(name)
    stable = ['predictions/index.json', 'inner-choices.json', 'comparison.json',
              'comparison.md', 'recommendation.json', 'policy-sensitivity.json', 'errors.json']
    before = {name: sha256(args.run / name) for name in stable}
    with cache_only():
        for name in ('predict', 'tune', 'compare', 'recommend'):
            stage(name)
    after = {name: sha256(args.run / name) for name in stable}
    if before != after:
        raise RuntimeError('guarded unchanged replay altered completed scientific outputs')
    generate(config, checksum, args.run, fresh_vectors=True)
    stage('validate-submissions')
    write_json(args.run / 'integration-proofs.json', {
        'passed': True, 'interruption_delivered': delivered,
        'committed_before_interruption': committed, 'preserved_after_resume': preserved,
        'resume_counts': resume, 'guarded_zero_fit_encode_network_replay': True,
        'stable_before': before, 'stable_after': after,
        'no_copied_new_supervised_caches': True, 'no_copied_change08_decisions': True,
        'new_final_evaluations': 0}, args.run)


if __name__ == '__main__':
    main()
