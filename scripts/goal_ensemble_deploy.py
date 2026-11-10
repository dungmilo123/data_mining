"""Build the 4-member averaged submission from frozen per-member test bundles.

Members (fixed before the 20-split comparison, see ``artifacts/goal3/ensemble4-raw-selection.json``):

* ``frozen-kernel``   - multi-specter kernel ridge gain + kernel logistic inclusion
* ``tabicl-binary``   - in-context TabICL binary inclusion, frozen kernel gain
* ``tabicl-five``     - in-context TabICL five-class expectation and P(Label>1)
* ``bge-finetune``    - fine-tuned BGE title encoder, deployment epoch 4

Combination: equal-weight arithmetic mean of the members' raw ``gain`` and raw
``prob`` columns, then the unchanged control policy (select the top 66% by
``0.75*clip(gain) + 0.25*prob``, order the selection by the averaged gain).
No query-pool statistic is used, so the recipe stays inductive.

Test metadata, its embeddings and the visible test ids are label-free; every
member is fit on all 2,494 labelled rows. Nothing here reads a test label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from reading_priority import data  # noqa: E402
from reading_priority.goal import finetune, policy, protocol, runner  # noqa: E402
from reading_priority.goal.cli import CANDIDATES  # noqa: E402

BUNDLES = {
    'tabicl-binary': 'artifacts/goal3/deploy/tabicl-binary.json',
    'tabicl-five': 'artifacts/goal3/deploy/tabicl-five.json',
}
MEMBER_ORDER = ('frozen-kernel', 'tabicl-binary', 'tabicl-five', 'bge-finetune')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--epoch', type=int, default=4,
                        help='BGE fine-tune deployment epoch (frozen historical recipe)')
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'artifacts' / 'goal3' / 'submission-ensemble4.csv')
    parser.add_argument('--bundle-out', type=Path,
                        default=ROOT / 'artifacts' / 'goal3' / 'deploy' / 'ensemble4-test.json')
    args = parser.parse_args(argv)

    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    test_ids = [p.id for p in test.papers]
    chosen = policy.Policy(blend=0.75, fraction=0.66)
    members = {}

    bundle = runner.build_bundle(('bge', 'qwen', 'specter'), include_test=True)
    _, frozen_gain, frozen_prob = runner.deploy(CANDIDATES['multi-specter'], bundle,
                                               test_ids, chosen)
    members['frozen-kernel'] = (frozen_gain, frozen_prob)

    payload, _ = finetune.run_deploy(finetune.FineTune('ft-title', text='title',
                                                       epochs=args.epoch), args.epoch)
    members['bge-finetune'] = (payload['test']['gain'], payload['test']['prob'])

    for name, path in BUNDLES.items():
        loaded = json.loads(Path(path).read_text(encoding='utf-8'))
        missing = [i for i in test_ids if i not in loaded['gain']]
        if missing:
            raise SystemExit(f'{name}: {len(missing)} test ids missing from the bundle')
        members[name] = (loaded['gain'], loaded['prob'])

    gain = {i: float(np.mean([members[m][0][i] for m in MEMBER_ORDER])) for i in test_ids}
    prob = {i: float(np.mean([members[m][1][i] for m in MEMBER_ORDER])) for i in test_ids}
    priorities = policy.apply(test_ids, gain, prob, chosen)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    body = ['id,priority']
    for pid in sorted(test_ids):
        value = priorities[pid]
        body.append(f'{pid},{int(value) if float(value).is_integer() else value}')
    args.out.write_text('\n'.join(body) + '\n', encoding='utf-8')

    args.bundle_out.parent.mkdir(parents=True, exist_ok=True)
    args.bundle_out.write_text(json.dumps({
        'candidate': 'ensemble4-raw-average',
        'members': list(MEMBER_ORDER),
        'policy': vars(chosen),
        'fit_rows': len(bundle.train_ids),
        'test_rows': len(test_ids),
        'gain': gain,
        'prob': prob,
        'member_sha256': {m: hashlib.sha256(json.dumps(
            [members[m][0], members[m][1]], sort_keys=True).encode()).hexdigest()
            for m in MEMBER_ORDER},
    }, indent=1) + '\n', encoding='utf-8')

    csv_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    selected = sum(1 for value in priorities.values() if value > 0)
    print(json.dumps({'csv': str(args.out), 'sha256': csv_sha,
                      'rows': len(test_ids), 'selected': selected,
                      'members': list(MEMBER_ORDER)}, indent=1))
    from types import SimpleNamespace
    from reading_priority.goal.cli import command_validate_submission
    return command_validate_submission(SimpleNamespace(csv=str(args.out)))


if __name__ == '__main__':
    raise SystemExit(main())
