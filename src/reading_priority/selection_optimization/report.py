"""Receipt-only local human-review handoff."""
from pathlib import Path

from .comparison import render
from .io import publish, read_json
from .submission import validate_submissions


def report(config, checksum, run):
    run = Path(run)
    validate_submissions(config, checksum, run)
    acceptance = read_json(run / 'acceptance.json')
    recommendation = read_json(run / 'recommendation.json')
    manifest = read_json(run / 'submission-manifest.json')
    text = render(read_json(run / 'comparison.json'))
    text += '\n## Human-review handoff\n\n'
    text += f"Acceptance: **{acceptance['state']}**. Recommended policy: `{recommendation['recommended_policy']}`.\n\n"
    for entry in manifest['entries']:
        text += f"- `{entry['csv_path']}` — {entry['classification']}; {entry['retained_count']} selected; SHA-256 `{entry['csv_sha256']}`.\n"
    text += ('\nNo challenger qualifies. Retain the accepted Change 07 incumbent.\n' if not recommendation['candidates'] else
             '\nSee sealed qualification evidence before any human upload choice.\n')
    text += ('\nThe original predictor audit does not validate new policies. Reused development complements overlap; '
             'these are not independent final estimates. Historical Public feedback was not a selection input. '
             'Private performance remains unknown. No upload or automatic replacement is performed.\n')
    path = run / 'report.md'
    if path.exists():
        if path.read_text() != text:
            raise ValueError('completed report drift')
    else:
        publish(path, text.encode(), run)
    return acceptance
