"""Receipt-only human-review handoff."""
from pathlib import Path

from .comparison import render
from .io import publish, read_json
from .submission import validate_submissions


def report(config, checksum, run):
    run = Path(run)
    validation = validate_submissions(config, checksum, run)
    acceptance = read_json(run / 'acceptance.json')
    recommendation = read_json(run / 'recommendation.json')
    text = render(read_json(run / 'comparison.json'))
    text += '\n## Human-review handoff\n\n'
    text += (f"Acceptance: **{acceptance['state']}**. Recommended inclusion head: "
             f"`{recommendation['recommended_config']}` "
             f"({recommendation['recommended_family']}).\n\n")
    if recommendation['promotion_recommendation']:
        text += (f"Sealed promotion recommendation: `{recommendation['recommended_config']}`. "
                 f"Deployment status: `{recommendation['deployment_status']}`.\n\n")
    else:
        text += ('No candidate qualifies for promotion. Retain the accepted Change 07 '
                 'incumbent inclusion head.\n\n')
    if validation['mode'] == 'refusal':
        text += f"Publication refusal: {validation['reason']}\n\n"
    else:
        text += f"Published {validation['candidates']} independently validated CSV candidate(s).\n\n"
    text += ('Reused development complements overlap; these are not independent final '
             'estimates. Historical Public feedback was not a selection input. Private '
             'performance remains unknown. No upload or automatic replacement is performed.\n')
    path = run / 'report.md'
    if path.exists():
        if path.read_text() != text:
            raise ValueError('completed report drift')
    else:
        publish(path, text.encode(), run)
    return acceptance
