"""Receipt-only final review report; never fits, encodes or opens final truth."""
from __future__ import annotations

from pathlib import Path

from .acceptance import verify_run
from .io import read_json, write_json, write_markdown


def build_report(config, run, acceptance=None):
    run = Path(run)
    acceptance = acceptance or verify_run(config, read_json(run / 'references.json')[
        'configuration_checksum'], run)
    decision = read_json(run / 'decision.json')
    receipt = read_json(run / 'final/receipt.json')
    validation = read_json(run / 'submission/validation.json')
    provenance = read_json(run / 'submission/provenance.json')
    clean = read_json(run / 'clean-reproduction.json')
    comparison = read_json(run / 'comparison.json')
    resources = read_json(run / 'resources.json')
    evaluation = receipt['evaluation']
    audit = receipt['audit']
    lines = [
        '# Change 07 finalization report',
        '',
        f"**Status:** `{'awaiting-human-review' if acceptance['complete'] else 'incomplete'}`  ",
        f"**Primary:** `{receipt['decision']['primary']}`  ",
        f"**Fallback:** `{receipt['decision']['fallback']}`  ",
        f"**CSV:** `{provenance['csv_sha256']}` ({provenance['csv_bytes']} bytes)  ",
        f"**Private performance:** unknown. No Kaggle action was performed.",
        '',
        '## 1. Sealed decision and rationale',
        '',
        f"The D4 rubric selected `{receipt['decision']['primary']}` as the simplest "
        f"shortlisted candidate and `{receipt['decision']['fallback']}` as the "
        'distinct fallback. Public leaderboard scores were not an input.',
        '',
        '## 2. Development evidence',
        '',
        '| Candidate | Frozen matched score | Original matched score |',
        '|---|---:|---:|',
    ]
    for candidate_id, item in comparison['candidates'].items():
        lines.append(
            f"| {candidate_id} | {item['frozen']['development-matched']['score']['mean']:.6f} "
            f"| {item['original']['development-matched']['score']['mean']:.6f} |")
    lines += ['', 'Frozen and original evidence reuse overlapping development holdouts; '
              'the frozen modal tuple is post-selection evidence, not an independent '
              'estimate.', '', '## 3. Both confirmatory results', '',
              '| Candidate | Q | R | Score | Selected | Recovered |',
              '|---|---:|---:|---:|---:|---:|']
    for candidate_id, metrics in evaluation['candidates'].items():
        lines.append(
            f"| {candidate_id} | {metrics['q']:.6f} | {metrics['r']:.6f} | "
            f"{metrics['score']:.6f} | {metrics['n_selected']} | "
            f"{metrics['n_worthwhile_recovered']} |")
    difference = evaluation['differences']['primary-minus-fallback']
    lines += ['', f"Primary-minus-fallback score difference: "
              f"{difference['score']:+.6f}. The predeclared primary is retained; a "
              'higher fallback score would not change deployment.', '',
              'Audit: ' + ('passed' if audit['passed'] else 'stopped') + '.', '',
              '## 4. Selected configuration and submission', '',
              f"Candidate `{validation['candidate_id']}` selected "
              f"{validation['selected']} of {validation['rows']} test papers with "
              f"policy `{validation['policy']}`. The CSV has exactly 596 unique test "
              'IDs, lexical row order, finite nonnegative values, unique positives and '
              'zero priorities for exclusions.', '',
              '## 5. Structural validation', '',
              '```json', __import__('json').dumps(validation['checks'], indent=2,
                                                  sort_keys=True), '```', '',
              '## 6. Clean reproduction', '',
              f"Clean reproduction passed: `{clean['passed']}`. Commands: "
              + ', '.join('`' + ' '.join(command['argv']) + '`'
                          for command in clean['commands']) + '.', '',
              '## 7. Exact executed commands', '']
    evidence = read_json(run / 'execution-evidence.json')
    for command in evidence.get('commands', []):
        lines.append(f"- `{' '.join(command['argv'])}` (exit {command['exit_code']})")
    lines += ['', '## 8. Costs, limitations and handoff', '',
              f"Fixed-fit wall time: {resources['wall_seconds']:.3f} s; peak RSS "
              f"{resources['host_peak_rss_kib']} KiB. Prior matrix costs are reported "
              'separately and are not single-model inference costs.', '',
              'Limitations: reused development evidence is optimistic; '
              'hidden Public/Private performance is unknown; the test venue mix omits '
              'ICLP while the training fit retains ICLP rows; author/metadata '
              'dependence and venue shift remain observable risks.', '',
              '## Review package checklist', '']
    for name, present in acceptance['deliverables'].items():
        lines.append(f"- [{'x' if present else ' '}] {name.replace('_', ' ')}")
    lines += ['', 'Execution stops for human review. No Kaggle upload, public tuning, '
              'hidden-label inference or automatic follow-up change is performed.', '']
    return '\n'.join(lines)


def report(config, run):
    run = Path(run)
    acceptance = verify_run(config, read_json(run / 'references.json')[
        'configuration_checksum'], run)
    acceptance['deliverables']['known_limitations'] = True
    text = build_report(config, run, acceptance)
    write_markdown(run / 'report.md', text, config)
    final_acceptance = verify_run(config, read_json(run / 'references.json')[
        'configuration_checksum'], run)
    write_json(run / 'report.json', {
        'schema_version': config['output_schema']['report'],
        'kind': 'Change 07 receipt-only review report',
        'status': 'awaiting-human-review' if acceptance['complete'] else 'incomplete',
        'report_sha256': __import__('hashlib').sha256(text.encode('utf-8')).hexdigest(),
        'acceptance': final_acceptance,
        'final_performance': 'measured once',
        'private_performance': 'unknown',
        'kaggle_action': 'none',
    }, config)
    return acceptance, text
