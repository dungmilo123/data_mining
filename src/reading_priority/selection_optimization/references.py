"""Read-only bridge to immutable accepted evidence and a sealed run protocol."""
from __future__ import annotations

from pathlib import Path

from ..data import INPUTS, ROOT, sha256
from ..finalization.config import CANDIDATES, load_config as load_final_config
from ..finalization.decision import verify_decision
from ..finalization.confirmation import verify_receipt
from ..finalization.io import source_identity as legacy_source_identity
from ..finalization.references import load_verified_references
from ..finalization.submission import validate_submission
from ..splits import fingerprint
from .config import MODEL, SelectionError, policy_registry, validate_config
from .io import inventory, read_json, source_identity, verify_inventory, write_json


INCUMBENT_RUN = ROOT / 'artifacts/change07/main-v3'
FINAL_CONFIG_HASH = '0d31900a9214c1be8ee4708bcf8b51f31aedae17718afafff07dba5d2203b45f'
JOURNAL_HASH = 'fa5514aa5c67f83056e163bf10095dd870071a16d04ca179f3deffe0eed601b7'
# Pin this bridge independently of whatever on-disk provenance claims today.
ACCEPTED_FILES = {
    'acceptance.json': '6cb15b0bbc391854641b54d8ee77cf30e1cd448ecfc67452185a8efa710b2ea2',
    'references.json': 'bd79c49b342ba6046797dbcf17be514df0f4ea85689e8d9fc0b3c25a297207f7',
    'decision.json': '74dcc880567f6c017649464dc069528aaa724a57a281560e585ad861ef8180c8',
    'decision-seal.json': '44b909d72830da20f04350b79cc35ab7491bbc71296d3cb23da2e0dcc39dfff1',
    'submission-source-correction.json': 'ea685468618d0ee4b3e6095de5ad0fdbb816715447a2cda48e70fcdbec9104b7',
    'final/receipt.json': '5d082d61b96364aac5b465850d06f2546fe5a9b3ba881fb4f27a0b2b94ddba37',
    'submission/configuration.json': '75cee40224f1b27e0cc81d4cd10aa265b16307f645f38b1f501761fa0297da46',
    'submission/predictions.json': '54ef196d57977103a120be027e7b71d3d781e11c30821a3a471837775b5bd5c3',
    'submission/provenance.json': '01db29d9ecd7dbdc3c8cb77357391027bab2ef3982cb44f1f6e4f9dabecd1abc',
    'submission/validation.json': '36c152631ec598f73a55c81195a1eda85aaec96b3cd717e1ba0b8ce047033383',
    'submission/submission.csv': '85c26d8b81992e00cd1c1d068774655a735cdd1de3a56b75a15d257814e56dec',
    'development/results.json': '04ab8eee63ec0e4c066279c245e5b7ff053662c3ff44f1fc3f8522ab49c9ad1d',
}


def check_hash(path, expected):
    path = Path(path)
    if not path.is_file() or sha256(path) != expected:
        raise SelectionError(f'frozen reference checksum drift or missing file: {path}')
    return {'path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            'sha256': expected}


def verify_model(semantic_config, candidate):
    expected_candidate = next(c for c in CANDIDATES if c['id'] == MODEL['id'])
    if candidate != expected_candidate:
        raise SelectionError('incumbent fixed predictive tuple/policy drift')
    inclusion = dict(MODEL['inclusion'])
    inclusion.pop('target')
    if (semantic_config['encoders']['bge'] != MODEL['encoder']
            or semantic_config['inference'] != MODEL['inference']
            or semantic_config['estimators']['inclusion'] != inclusion
            or semantic_config['estimators']['kernel-ridge'] != {
                'kernel': 'precomputed', 'fit_intercept': False}):
        raise SelectionError('accepted encoder/inference/estimator settings drift')


def verify_incumbent(config):
    checked = {'finalization_config': check_hash(ROOT / 'experiments/finalization.json', FINAL_CONFIG_HASH)}
    checked.update({name: check_hash(INCUMBENT_RUN / name, digest)
                    for name, digest in ACCEPTED_FILES.items()})
    checked['consumption_journal'] = check_hash(
        ROOT / 'artifacts/change07/final-consumption.json', JOURNAL_HASH)
    final_config, _ = load_final_config(ROOT / 'experiments/finalization.json')
    accepted = load_verified_references(final_config)
    configuration = read_json(INCUMBENT_RUN / 'submission/configuration.json')
    verify_model(accepted['semantic_config'], configuration['candidate'])
    decision = verify_decision(final_config, INCUMBENT_RUN, allow_source_correction=True)
    receipt = verify_receipt(INCUMBENT_RUN / 'final/receipt.json', final_config, decision)
    if receipt.get('status') != 'passed' or receipt.get('audit', {}).get('passed') is not True:
        raise SelectionError('incumbent audit is not successful')
    if configuration['source'] != legacy_source_identity():
        raise SelectionError('incumbent source/lock identity differs from accepted source')
    validation = validate_submission(final_config, INCUMBENT_RUN / 'submission',
                                     expected_candidate=configuration['candidate'])
    if validation['passed'] is not True:
        raise SelectionError('accepted incumbent fails independent validation')
    if read_json(INCUMBENT_RUN / 'acceptance.json').get('complete') is not True:
        raise SelectionError('Change 07 acceptance is incomplete')
    submitted = ROOT / 'artifacts/change07/submitted/semantic-krr-bge'
    for name in ('configuration.json', 'predictions.json', 'provenance.json',
                 'validation.json', 'submission.csv'):
        checked[f'submitted/{name}'] = check_hash(
            submitted / name, ACCEPTED_FILES[f'submission/{name}'])
    provenance = read_json(INCUMBENT_RUN / 'submission/provenance.json')
    for name, path in INPUTS.items():
        check_hash(path, provenance['input_checksums'][name])
    checked.update(accepted['reference_files'])
    differences = [{
        'outer_id': row['outer_id'], 'fold_selected_choice': row['choice'],
        'fixed_gain_parameters': configuration['candidate']['gain_parameters'],
        'fixed_policy': configuration['candidate']['policy'],
        'qualification': 'historical fold-selected procedure; not fixed deployment evidence',
    } for row in accepted['semantic']['outer_results']]
    return accepted, final_config, {
        'schema_version': 1, 'files': checked, 'fixed_model': MODEL,
        'incumbent_candidate': configuration['candidate'],
        'input_checksums': provenance['input_checksums'],
        'fold_selected_differences': differences,
        'audit': {'status': receipt['status'], 'passed': receipt['audit']['passed'],
                  'new_final_evaluations': 0},
    }


def prepare(config, checksum, run):
    validate_config(config)
    run = Path(run)
    if run.exists() and any(run.iterdir()):
        raise SelectionError('prepare requires a new empty run namespace')
    before = inventory()
    accepted, _, references = verify_incumbent(config)
    context = accepted['context']
    # Existing validators verify ID, title-group, venue and ordered complement
    # membership. Bind their input bytes rather than reconstructing new splits.
    for reference in config['memberships'].values():
        check_hash(ROOT / reference['path'], reference['sha256'])
    references['protocol_checks'] = accepted['protocol_checks']
    references['embedding_identity'] = accepted['embedding_store'].identity
    references['embedding_payload_identity'] = accepted['embedding_store'].payload_identity
    references['membership_identity'] = fingerprint({
        'outer': context.manifest_checksum, 'inner': context.inner_checksum})
    after = verify_inventory(before)
    write_json(run / 'preservation.json', before, run)
    write_json(run / 'preservation-check.json', {
        'passed': True, 'before_identity': fingerprint(before),
        'after_identity': fingerprint(after), 'file_count': len(after['files']),
        'consumption_journal_sha256': JOURNAL_HASH,
        'scope': 'preparation before/after; final acceptance must recheck'}, run)
    write_json(run / 'references.json', references, run)
    protocol = {'schema_version': 1, 'configuration_checksum': checksum,
                'configuration': config, 'policies': policy_registry(),
                'source': source_identity(), 'references_sha256': sha256(run / 'references.json'),
                'preservation_sha256': sha256(run / 'preservation.json'),
                'preservation_check_sha256': sha256(run / 'preservation-check.json'),
                'state': 'prepared-and-sealed'}
    protocol['identity'] = fingerprint(protocol)
    write_json(run / 'protocol.json', protocol, run)
    return protocol


def verified_protocol(config, checksum, run):
    validate_config(config)
    run = Path(run)
    document = read_json(run / 'protocol.json')
    identity = document.pop('identity', None)
    if identity != fingerprint(document):
        raise SelectionError('sealed protocol identity drift')
    if (document['configuration'] != config or document['configuration_checksum'] != checksum
            or document['source'] != source_identity()
            or document['policies'] != policy_registry()):
        raise SelectionError('prepared configuration/source/registry drift; use a fresh run')
    for name, field in (('references', 'references_sha256'),
                        ('preservation', 'preservation_sha256'),
                        ('preservation-check', 'preservation_check_sha256')):
        check_hash(run / f'{name}.json', document[field])
    check_hash(ROOT / 'artifacts/change07/final-consumption.json', JOURNAL_HASH)
    document['identity'] = identity
    return document
