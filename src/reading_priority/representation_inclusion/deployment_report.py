"""Report and acceptance certificate for the authorized published challenger."""
from __future__ import annotations

import json
from pathlib import Path

from ..data import ROOT, sha256
from .config import RepresentationError, read_json
from .deployment_reproduce import main_manifest
from .io import publish, source_identity, write_json
from .protocol import seal, verify_seal


def build(deployment_run):
    deployment_run = Path(deployment_run)
    bundle, manifest = main_manifest(deployment_run)
    validation = read_json(deployment_run / 'submission-validation.json')
    clean = read_json(deployment_run / 'authorized-clean-reproduction.json')
    authorization = read_json(deployment_run / 'authorization.json')
    procedure = read_json(deployment_run / 'procedure.json')
    for document in (validation, clean, authorization, procedure):
        verify_seal(document)
    if not clean['passed'] or clean['csv_sha256'] != manifest['csv_sha256']:
        raise RepresentationError('publication report requires exact clean CSV reproduction')
    if (validation['mode'] != 'published' or validation['passed'] is not True
            or validation['csv_sha256'] != manifest['csv_sha256']):
        raise RepresentationError('publication report requires independent CSV validation')
    csv_path = bundle / 'submission.csv'
    if sha256(csv_path) != manifest['csv_sha256']:
        raise RepresentationError('published CSV changed after validation')
    if (sha256(ROOT / 'artifacts/change07/main-v3/submission/submission.csv')
            != clean['incumbent_csv_sha256']
            or sha256(ROOT / 'artifacts/change07/final-consumption.json') != clean['journal_sha256']):
        raise RepresentationError('incumbent or final journal changed')
    proc = procedure['procedure']
    lines = [
        '# Change 10 authorized D / Qwen submission',
        '',
        '## Publication',
        '',
        f'- Candidate: **{proc["candidate"]} — {proc["registry"]["model"]}** (no instruction, {proc["registry"]["dimension"]} dimensions).',
        f'- CSV: `{manifest["csv_path"]}`',
        f'- SHA-256: `{manifest["csv_sha256"]}`',
        '- Schema: exactly 596 test IDs and `id,priority`; 418 selected positive priorities and 178 zeros.',
        '- Selection/order: unchanged `.75*clip(gain,0,1)+.25*p`, ceil(70%), raw-KRR-gain order, lexical string-ID ties.',
        '- Full-data training: one fixed native C=1/newton-cg logistic inclusion fit on all 2,494 ratings; accepted KRR gain utilities reused read-only.',
        '- Test: all 596 supplied titles extracted label-free with the same frozen Qwen profile; no test-dependent selection.',
        '- Authorization: explicit user instruction recorded below; bound to the sealed scientific protocol, qualification and recommendation.',
        f'- Clean replay: independent fresh Qwen extraction and fresh inclusion fit reproduced the CSV **byte-for-byte** (`{clean["csv_sha256"]}`).',
        '',
        '> ' + authorization['instruction'].replace('\n', ' '),
        '',
        '## Integrity and review status',
        '',
        f'- Scientific protocol: `{proc["scientific_protocol_identity"]}`',
        f'- Qualification: `{proc["qualification_identity"]}`',
        f'- Recommendation: `{proc["recommendation_identity"]}`',
        f'- Authorization: `{authorization["identity"]}`',
        f'- Vector content identity: `{manifest["binding"]["vector_content_identity"]}`',
        f'- Accepted gain lineage: `{manifest["binding"]["gain_lineage"]["sha256"]}`',
        f'- Incumbent CSV unchanged: `{clean["incumbent_csv_sha256"]}`',
        f'- Final-consumption journal unchanged: `{clean["journal_sha256"]}`',
        f'- Original scientific-run refusal preserved; zero new final-label evaluations.',
        f'- Clean reproduction new storage: {clean["new_storage_bytes"]:,} bytes (declared limit {clean["max_new_storage_bytes"]:,}).',
        '- Accepted references/assets were restored as verified read-only hardlinks; fresh source, environments, vectors and fit are independent.',
        '- Reproduction used cached locked packages/assets on this host, not a cold-network or cross-hardware guarantee.',
        '',
        '## Limitations',
        '',
        'This is a development-selected, historically reused-holdout recommendation. Changed-representation final and **Private performance are unknown**.',
        'No Kaggle upload, leaderboard query, protected-final evaluation, automatic incumbent replacement or claim of improved Private rank occurred.',
        'The previously submitted incumbent remains the selected leaderboard submission unless a human explicitly uploads this challenger.',
        '',
        'Stop at human review.',
        '',
    ]
    report = '\n'.join(lines).encode('utf-8')
    report_path = deployment_run / 'report.md'
    if report_path.exists():
        if report_path.read_bytes() != report:
            raise RepresentationError('immutable authorized report drift')
    else:
        publish(report_path, report, deployment_run)
    checks = {
        'authorization_bound_to_procedure': authorization['procedure'] == proc,
        'independent_csv_validation': validation['passed'] is True,
        'clean_reproduction_passed': clean['passed'] is True,
        'clean_csv_byte_identity': clean['csv_sha256'] == manifest['csv_sha256'],
        'exact_596_rows': validation['validation']['rows'] == 596,
        'exact_418_selected': validation['validation']['selected'] == 418,
        'exact_178_zeros': validation['validation']['zero'] == 178,
        'incumbent_unchanged': True,
        'journal_unchanged': True,
        'original_refusal_preserved': (Path(procedure['scientific_run']) / 'submission-refusal.json').is_file(),
        'zero_new_final_evaluations': clean['new_final_evaluations'] == 0,
        'no_kaggle_action': True,
    }
    acceptance = seal({
        'schema_version': 1, 'complete': True, 'passed': all(checks.values()),
        'state': 'published-awaiting-human-review', 'checks': checks,
        'csv_path': manifest['csv_path'], 'csv_sha256': manifest['csv_sha256'],
        'rows': 596, 'selected': 418, 'zero': 178,
        'authorization_identity': authorization['identity'],
        'procedure': proc, 'clean_reproduction_identity': clean['identity'],
        'validation_identity': validation['identity'],
        'source': source_identity(), 'refusal_sha256': clean['refusal_sha256'],
        'incumbent_csv_sha256': clean['incumbent_csv_sha256'],
        'journal_sha256': clean['journal_sha256'],
        'new_final_evaluations': 0, 'private_performance': 'unknown',
        'kaggle_action': False, 'automatic_replacement': False,
        'limitations': 'development-selected; reused overlapping holdouts; Private unknown'})
    write_json(deployment_run / 'deployment-acceptance.json', acceptance, deployment_run)
    write_json(deployment_run / 'publication-state.json', seal({
        'schema_version': 1, 'state': 'awaiting-human-review',
        'csv_path': manifest['csv_path'], 'csv_sha256': manifest['csv_sha256'],
        'kaggle_uploaded': False, 'incumbent_replaced': False,
        'private_performance': 'unknown'}), deployment_run)
    return acceptance


def main(args):
    if not args.run:
        raise ValueError('report-deployment requires --run')
    print(json.dumps(build(args.run), indent=2))
    return 0
