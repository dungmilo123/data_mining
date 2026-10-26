"""The single explicitly authorized corrective preflight retry; no search axis."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..data import ROOT, sha256
from .config import RepresentationError, read_json, validate_config
from .io import write_json
from .protocol import seal, verify_seal


PRIOR_RUN = 'artifacts/change10/smoke-v1'
RETRY_RUN = 'artifacts/change10/smoke-v2'
APPROVAL = (
    'Approved. Proceed with one narrowly scoped corrective preflight retry. '
    'Fix the SPECTER2 active-adapter guard while preserving adapter identity and composition validation; '
    'correct failure classification so implementation errors cannot be model infeasibility; '
    'add real-runtime regression tests; create a new versioned sealed preflight protocol '
    'with an additional allowance of exactly 48 Qwen smoke rows; preserve smoke-v1 and all '
    'existing evidence; do not modify registry, extraction methods, evaluation criteria or '
    'qualification thresholds. Continue Change 10 only after all required checks pass. '
    'No additional model exploration, protected final evaluation, or Kaggle submission is authorized.'
)


def evidence_inventory(root=ROOT, namespaces=None):
    root = Path(root)
    parent = root / 'artifacts/change10'
    if namespaces is None:
        namespaces = sorted(str(p.relative_to(root)) for p in parent.iterdir())
    files = {}
    for namespace in namespaces:
        source = root / namespace
        if source.is_symlink() or not source.exists():
            raise RepresentationError('missing/aliased prior Change 10 evidence')
        paths = sorted(p for p in source.rglob('*') if p.is_file()) if source.is_dir() else [source]
        for path in paths:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024**2), b''):
                    digest.update(block)
            files[str(path.relative_to(root))] = digest.hexdigest()
    return seal({'schema_version': 1, 'namespaces': namespaces, 'files': files})


def verify_prior_evidence(before, root=ROOT):
    verify_seal(before)
    after = evidence_inventory(root, before['namespaces'])
    if after != before:
        raise RepresentationError('prior Change 10 evidence changed')
    return after


def retry_authorization(config, previous_plan, previous_qwen, inventory):
    validate_config(config)
    verify_seal(previous_plan)
    verify_seal(previous_qwen)
    verify_seal(inventory)
    if (previous_plan['configuration'] != config or previous_qwen.get('candidate') != 'D'
            or previous_qwen.get('encodes') != 48 or previous_qwen.get('passed') is not True):
        raise RepresentationError('retry requires unchanged protocol and exactly 48 prior Qwen rows')
    return seal({
        'schema_version': 1, 'kind': 'human-corrective-preflight-authorization',
        'source': 'explicit user approval in this conversation', 'instruction': APPROVAL,
        'prior_run': PRIOR_RUN, 'retry_run': RETRY_RUN,
        'prior_plan_identity': previous_plan['identity'],
        'prior_qwen_result_identity': previous_qwen['identity'],
        'prior_evidence_identity': inventory['identity'],
        'max_corrective_attempts': 1,
        'additional_smoke_rows': {'A': 0, 'B': 0, 'C': 0, 'D': 48},
        'previously_encoded_rows': {'A': 0, 'B': 0, 'C': 0, 'D': 48},
        'retry_encoded_rows': {'A': 0, 'B': 48, 'C': 48, 'D': 48},
        'cumulative_smoke_ceiling': {'A': 0, 'B': 48, 'C': 48, 'D': 96},
        'changed_representation_deployment_authorized': False,
        'new_final_evaluations': 0, 'kaggle_authorized': False,
    })


def prepare_retry(config, checksum, run):
    from .protocol import prepare
    run = Path(run)
    if run.resolve() != (ROOT / RETRY_RUN).resolve() or run.exists():
        raise RepresentationError('the one corrective retry requires the fresh smoke-v2 namespace')
    previous = ROOT / PRIOR_RUN
    original_plan = read_json(previous / 'preflight-plan.json')
    qwen = read_json(previous / 'smoke/D/result.json')
    # The prior B/C guard exceptions occurred during construction, before encode.
    for candidate in ('B', 'C'):
        execution = read_json(previous / f'execution/smoke-{candidate}.json')
        verify_seal(execution)
        if ((previous / f'smoke/{candidate}/result.json').exists()
                or 'exactly the verified adapter must be active' not in execution['stderr']):
            raise RepresentationError('unexpected prior B/C execution; retry allocation unresolved')
    before = evidence_inventory()
    authority = retry_authorization(config, original_plan, qwen, before)
    plan = prepare(config, checksum, run, corrective_retry=authority)
    verify_prior_evidence(before)
    write_json(run / 'prior-evidence.json', before, run)
    write_json(run / 'retry-authorization.json', authority, run)
    return plan


def validate_retry_plan(plan, run):
    run = Path(run)
    verify_seal(plan)
    authority = read_json(run / 'retry-authorization.json')
    verify_seal(authority)
    before = read_json(run / 'prior-evidence.json')
    verify_prior_evidence(before)
    previous_plan = read_json(ROOT / PRIOR_RUN / 'preflight-plan.json')
    qwen = read_json(ROOT / PRIOR_RUN / 'smoke/D/result.json')
    expected = retry_authorization(plan['configuration'], previous_plan, qwen, before)
    if (authority != expected or plan.get('corrective_retry') != authority
            or run.resolve() != (ROOT / RETRY_RUN).resolve()
            or plan['smoke_titles'] != previous_plan['smoke_titles']):
        raise RepresentationError('corrective retry authority, population, or row budget mismatch')
    return authority
