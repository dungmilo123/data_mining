"""Receipt-only qualification/recommendation narrative."""
from pathlib import Path

from ..data import sha256
from .config import RepresentationError, read_json
from .guards import cache_only
from .io import publish
from .protocol import verify_seal
from .qualification import recommend


def render(run):
    run = Path(run)
    qualification = read_json(run / 'qualification.json')
    recommendation = read_json(run / 'recommendation.json')
    choices = read_json(run / 'choices.json')
    for document in (qualification, recommendation, choices):
        verify_seal(document)
    expected = recommend(qualification['outcomes'], choices['deployment_preference'])
    if any(recommendation.get(key) != value for key, value in expected.items()):
        raise RepresentationError('recommendation cannot be reproduced from qualified outcomes and inner preference')
    lines = ['# Change 10 qualification and recommendation', '',
             f'Recommendation: **{recommendation["action"]} / {recommendation["recommended_representation"]}**.',
             'Deployment publication requires separate matching explicit human representation authorization.',
             'The corrective preflight approval does not grant that authority.', '',
             '## Outcomes', '', '| Procedure | Outcome | Role / failing criteria |', '|---|---|---|']
    for name, outcome in qualification['outcomes'].items():
        reason = 'reference only; never a challenger' if outcome['reference_only'] else ', '.join(
            outcome.get('failed_criteria', []) + outcome.get('unresolved_criteria', [])) or 'all frozen criteria passed'
        lines.append(f'| {name} | {outcome["outcome"]} | {reason} |')
    lines += ['', 'Sealed inner preference: ' + ' → '.join(choices['deployment_preference']) + '.',
              'The recommendation is the first individually qualified challenger in this order, provided the nested selector passes.',
              'It is not selected by maximum outer mean.', '', '## Criterion evidence', '']
    for name, outcome in qualification['outcomes'].items():
        if name == 'A':
            continue
        lines += [f'### {name}', '', '| Criterion | Observed | Required | Pass |', '|---|---:|---|---|']
        for criterion, value in outcome['criteria'].items():
            required = str(value.get('relation', '')) + ' ' + str(value.get('threshold', 'complete verified evidence'))
            lines.append(f'| {criterion} | {value.get("observed", "see clean receipt")} | {required} | {value["passed"]} |')
    lines += ['', '## Interpretation and limits', '',
              'Fixed-head singleton and fixed-deployment results are the same predictions; the nested representation selector is separate.',
              'Holdouts overlap and were historically reused; these are engineering qualification rules, not independent significance tests.',
              'Clean source/environment reproduction freshly extracted all three challenger representations and freshly fitted all inclusion heads.',
              'Stable native/feature content, probabilities, choices, masks/order, comparisons and diagnostics matched exactly.',
              'Reproduction used cached locked packages/assets on the same host, not a cold-network or cross-hardware guarantee.',
              'Legacy receipt path fields were logically rebased only after registered file hashes passed at the relocated physical root.',
              'Public leaderboard observations are historical context only. Changed-representation final and Private performance are unknown.',
              'Retain the accepted incumbent unless a separately authorized challenger is published and reviewed.', '']
    return '\n'.join(lines).encode('utf-8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    with cache_only():
        payload = render(args.run)
        path = Path(args.run) / 'qualification.md'
        if path.exists():
            if path.read_bytes() != payload:
                raise RepresentationError('immutable qualification report drift')
        else:
            publish(path, payload, args.run)
    print(f'qualification report: {path}; sha256={sha256(path)}')
