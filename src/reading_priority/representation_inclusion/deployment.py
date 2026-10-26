"""Independent representation authority gate; refusal precedes deployment access."""
from __future__ import annotations

import json
from pathlib import Path

from ..data import INPUTS, ROOT, sha256
from .assets import verify_models
from .config import RepresentationError, read_json
from .io import check_destination, source_identity, write_json
from .protocol import seal, verify_seal
from .selection import publish_equal


def publication_context(scientific_run):
    """Verify sealed scientific outcomes without revalidating development source.

    Authorized publication is a new phase: its own source is bound in the
    deployment procedure. The frozen protocol, qualification, recommendation,
    models, vector content, clean reproduction and resume proofs remain sealed
    evidence and are verified directly.
    """
    scientific_run = Path(scientific_run)
    protocol = read_json(scientific_run / 'execution-protocol.json')
    qualification = read_json(scientific_run / 'qualification.json')
    recommendation = read_json(scientific_run / 'recommendation.json')
    clean = read_json(scientific_run / 'clean-reproduction.json')
    resume = read_json(scientific_run / 'resume-proof.json')
    engineering = read_json(scientific_run / 'engineering-acceptance.json')
    for document in (protocol, qualification, recommendation, clean, resume, engineering):
        verify_seal(document)
    scientific_identity = protocol['scientific_protocol']['identity']
    if (protocol.get('kind') != 'development-execution-protocol'
            or protocol.get('state') != 'development-prepared'
            or protocol['scientific_protocol'].get('preflight_checks_passed') is not True
            or qualification.get('scientific_protocol_identity') != scientific_identity
            or recommendation.get('qualification_identity') != qualification['identity']
            or recommendation.get('scientific_protocol_identity') != scientific_identity
            or clean.get('passed') is not True or resume.get('passed') is not True
            or engineering.get('passed') is not True):
        raise RepresentationError('sealed scientific publication evidence is incomplete or inconsistent')
    candidate = recommendation['recommended_representation']
    outcomes = qualification['outcomes']
    if (candidate not in ('B', 'C', 'D')
            or outcomes[candidate]['outcome'] != 'Qualified'
            or outcomes['nested-selector']['outcome'] != 'Qualified'
            or recommendation.get('nested_selector_passed') is not True):
        raise RepresentationError('publication requires the qualified recommended representation and selector')
    config = protocol['configuration']
    procedure = None
    if candidate is not None:
        models = verify_models(ROOT / protocol['models_path'])
        vector_index = read_json(scientific_run / f'embeddings/{candidate}/index.json')
        verify_seal(vector_index)
        required_repositories = models['candidate_repositories'][candidate]
        procedure = {
            'scientific_protocol_identity': protocol['scientific_protocol']['identity'],
            'recommendation_identity': recommendation['identity'],
            'qualification_identity': qualification['identity'],
            'candidate': candidate, 'registry': config['registry'][candidate],
            'profile': config['profiles'][candidate], 'head': config['head'], 'policy': config['policy'],
            'models_identity': models['identity'],
            'asset_repository_identities': {key: models['repositories'][key]['identity'] for key in required_repositories},
            'development_native_payload_sha256': vector_index['content']['native_payload_sha256'],
            'development_feature_payload_sha256': vector_index['content']['feature_payload_sha256'],
            'population': {'training_rows': 2494, 'test_rows': 596,
                           'training_input_sha256': sha256(INPUTS['train.csv']),
                           'test_input_sha256': sha256(INPUTS['test_formatted.csv']),
                           'permitted_actions': ['full-training-inclusion-fit', 'label-free-test-prediction'],
                           'protected_final_evaluation': False},
            'main_lock_sha256': sha256(ROOT / 'uv.lock'),
            'worker_lock_sha256': sha256(ROOT / 'runtimes/specter2/uv.lock'),
            'deployment_source_identity': source_identity()['identity'],
        }
    return {'protocol': protocol, 'qualification': qualification, 'recommendation': recommendation,
            'procedure': procedure, 'scientific_run': str(scientific_run.resolve()),
            'incumbent_csv_sha256': config['incumbent_csv_sha256'],
            'journal': config['references']['change07_final_journal']}


def validate_authorization(document, context):
    verify_seal(document)
    required = {'schema_version', 'kind', 'scope', 'human_authorized', 'instruction', 'procedure', 'identity'}
    if (set(document) != required or document['schema_version'] != 1
            or document['kind'] != 'explicit-human-representation-publication'
            or document['scope'] != 'changed-representation'
            or document['human_authorized'] is not True
            or not isinstance(document['instruction'], str) or not document['instruction'].strip()
            or document['procedure'] != context['procedure'] or context['procedure'] is None):
        raise RepresentationError('missing/stale/wrong-encoder or non-representation human authority')
    candidate = context['recommendation']['recommended_representation']
    outcomes = context['qualification']['outcomes']
    if (candidate == 'A' or outcomes[candidate]['outcome'] != 'Qualified'
            or outcomes['nested-selector']['outcome'] != 'Qualified'
            or context['recommendation']['nested_selector_passed'] is not True):
        raise RepresentationError('publication requires the one qualified recommended representation and selector')
    return document


def run_authorized(run, context, authorization):
    from .publication import publish_authorized
    return publish_authorized(run, context, authorization)


def create_authorization(scientific_run, instruction, out):
    """Bind one explicit user instruction to the sealed recommended procedure."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise RepresentationError('representation authorization requires an explicit instruction')
    context = publication_context(scientific_run)
    if context['procedure'] is None:
        raise RepresentationError('no qualified recommended representation to authorize')
    document = seal({'schema_version': 1, 'kind': 'explicit-human-representation-publication',
                     'scope': 'changed-representation', 'human_authorized': True,
                     'instruction': instruction.strip(), 'procedure': context['procedure']})
    validate_authorization(document, context)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise RepresentationError(f'refusing to overwrite authorization record: {out}')
    out.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + '\n',
                   encoding='utf-8')
    return document


def generate(run, *, scientific_run=None, authorization_path=None):
    run = Path(run)
    scientific_run = Path(scientific_run) if scientific_run else run
    context = publication_context(scientific_run)
    authorization, reason = None, 'matching explicit changed-representation authorization is absent'
    if context['procedure'] is None:
        reason = 'no qualified recommendation satisfying the nested-selector safeguard'
    elif authorization_path:
        try:
            authorization = validate_authorization(read_json(authorization_path), context)
        except RepresentationError as exc:
            reason = str(exc)
    if authorization is None:
        if (run / 'submissions').exists() or (run / 'generation').exists():
            raise RepresentationError('refusal cannot coexist with deployment outputs')
        journal_path = ROOT / context['journal']['path']
        if sha256(journal_path) != context['journal']['sha256']:
            raise RepresentationError('final-consumption journal changed')
        refusal = seal({'schema_version': 1, 'state': 'publication-refused-awaiting-human-review',
                        'reason': reason, 'scientific_protocol_identity': context['protocol']['scientific_protocol']['identity'],
                        'qualification_identity': context['qualification']['identity'],
                        'recommendation_identity': context['recommendation']['identity'],
                        'recommended_representation': context['recommendation']['recommended_representation'],
                        'incumbent_csv_sha256': context['incumbent_csv_sha256'],
                        'journal_sha256': context['journal']['sha256'], 'journal_unchanged': True,
                        'full_training_label_access': False, 'test_extraction_rows': 0,
                        'deployment_fits': 0, 'challenger_outputs': 0, 'new_final_evaluations': 0,
                        'corrective_preflight_approval_is_publication_authority': False})
        publish_equal(run / 'submission-refusal.json', refusal, run)
        return refusal
    if (run.resolve() == scientific_run.resolve() or (run / 'submission-refusal.json').exists()
            or run.exists() and any(run.iterdir())):
        raise RepresentationError('later publication authority requires a fresh namespace; prior refusal is immutable')
    check_destination(run / 'authorization.json', run)
    write_json(run / 'authorization.json', authorization, run)
    write_json(run / 'procedure.json', seal({'scientific_run': str(scientific_run.resolve()),
                                           'procedure': context['procedure'],
                                           'authorization_identity': authorization['identity']}), run)
    return run_authorized(run, context, authorization)


def main(args):
    if not args.run:
        raise ValueError('generate requires --run')
    result = generate(args.run, scientific_run=args.scientific_run, authorization_path=args.authorization)
    print(json.dumps(result, indent=2))
    return 0
