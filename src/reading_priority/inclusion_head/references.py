"""Read-only bridge to accepted Change 07/08 evidence and a sealed run protocol."""
from __future__ import annotations

from pathlib import Path
import os

from ..data import INPUTS, ROOT, sha256
from ..finalization.config import load_config as load_final_config
from ..finalization.references import accepted_embedding_store, load_accepted_context
from ..splits import fingerprint
from .config import (CALIBRATION, CHANGE08_INDEX_IDENTITY, CHANGE08_INDEX_SHA256,
                     CHANGE08_PROTOCOL_IDENTITY, InclusionError, MODEL, POLICY,
                     REGISTRY, RULES, validate_config)
from .io import (inventory, read_json, source_identity, verify_inventory, write_json)


def check_hash(path, expected):
    path = Path(path)
    if not path.is_file() or sha256(path) != expected:
        raise InclusionError(f'frozen reference checksum drift or missing file: {path}')
    return {'path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            'sha256': expected}


def verify_change08_index(config):
    reference = config['references']['change08_utility_index']
    path = ROOT / reference['path']
    checked = check_hash(path, reference['sha256'])
    index = read_json(path)
    if (index.get('identity') != CHANGE08_INDEX_IDENTITY
            or index.get('protocol_identity') != CHANGE08_PROTOCOL_IDENTITY
            or index.get('identity') != fingerprint(index.get('units'))):
        raise InclusionError('Change 08 utility index identity/protocol drift')
    units = index.get('units', [])
    if len(units) != 40 or len({u['partition_id'] for u in units}) != 40:
        raise InclusionError('Change 08 index must contain forty unique boundary units')
    protocol_reference = config['references']['change08_protocol']
    protocol_path = ROOT / protocol_reference['path']
    protocol = read_json(protocol_path)
    identity = protocol.pop('identity', None)
    if identity != CHANGE08_PROTOCOL_IDENTITY or identity != fingerprint(protocol):
        raise InclusionError('Change 08 protocol seal drift')
    receipts = []
    for unit in units:
        unit_path = ROOT / 'artifacts/change08/main-v2' / unit['path']
        check_hash(unit_path, unit['sha256'])
        document = read_json(unit_path)
        if (document.get('material_sha256') != fingerprint(document.get('material'))
                or document.get('material_identity') is not None
                or document.get('payload_sha256') != fingerprint(document.get('prediction'))):
            raise InclusionError('Change 08 utility unit material/payload drift')
        if (document.get('material_sha256') != unit.get('material_identity')
                or document.get('payload_sha256') != unit.get('utility_identity')):
            raise InclusionError('Change 08 utility unit identity disagrees with index')
        if list(document['material']['predict_ids']) != list(unit['predict_ids']):
            raise InclusionError('Change 08 utility predict IDs disagree with index')
        receipts.append({'partition_id': unit['partition_id'], 'path': unit['path'],
                         'sha256': unit['sha256'], 'utility_identity': unit['utility_identity'],
                         'material_identity': unit['material_identity'],
                         'predict_ids_sha256': fingerprint(unit['predict_ids'])})
    return {'index': checked, 'identity': index['identity'],
            'protocol_identity': index['protocol_identity'],
            'protocol': {**checked, 'path': protocol_reference['path'],
                         'sha256': sha256(protocol_path), 'identity': identity},
            'units': receipts}


def verify_incumbent_bundle(config):
    # Reuse the accepted Change 08 bridge; it verifies the Change 07 bundle,
    # model tuple, audit, final journal and input checksums before any fitting.
    from ..selection_optimization.references import verify_incumbent
    accepted, final_config, references = verify_incumbent(config)
    if references['fixed_model'] != MODEL:
        raise InclusionError('accepted incumbent model tuple drift')
    return accepted, final_config, references


def verify_all_units(accepted, config):
    from .imports import verify_all
    return verify_all(accepted, config)


def _relative_paths(value):
    if isinstance(value, str):
        root = str(ROOT)
        if value == root:
            return '.'
        if value.startswith(root + os.sep):
            return str(Path(value).relative_to(ROOT))
        return value
    if isinstance(value, dict):
        return {key: _relative_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_relative_paths(item) for item in value]
    return value


def prepare(config, checksum, run):
    validate_config(config)
    run = Path(run)
    if run.exists() and any(run.iterdir()):
        raise InclusionError('prepare requires a new empty run namespace')
    before = inventory()
    accepted, final_config, references = verify_incumbent_bundle(config)
    for reference in config['memberships'].values():
        check_hash(ROOT / reference['path'], reference['sha256'])
    change08 = verify_change08_index(config)
    imported = verify_all_units(accepted, config)
    if len(imported['units']) != 40:
        raise InclusionError('exactly forty Change 08 gain units are required')
    context = accepted['context']
    reference_document = {
        'schema_version': 1,
        'incumbent': _relative_paths(references),
        'change08': change08,
        'gain_units': imported,
        'membership_identity': fingerprint({
            'outer': context.manifest_checksum, 'inner': context.inner_checksum}),
        'embedding_identity': accepted['embedding_store'].identity,
        'embedding_payload_identity': accepted['embedding_store'].payload_identity,
        'protocol_checks': accepted['protocol_checks'],
        'input_checksums': {name: sha256(path) for name, path in INPUTS.items()},
        'source': source_identity(),
    }
    after = verify_inventory(before)
    write_json(run / 'preservation.json', before, run)
    write_json(run / 'preservation-check.json', {
        'passed': True, 'before_identity': fingerprint(before),
        'after_identity': fingerprint(after), 'file_count': len(after['files']),
        'consumption_journal_sha256': config['references']['change07_final_journal']['sha256'],
        'scope': 'preparation before/after; final acceptance must recheck'}, run)
    write_json(run / 'references.json', reference_document, run)
    from .estimators import candidate_feasibility
    protocol = {
        'schema_version': 1, 'configuration_checksum': checksum,
        'configuration': config, 'registry': config['registry'],
        'candidates': config['candidates'], 'calibration': CALIBRATION,
        'policy': POLICY, 'budget': config['budget'],
        'qualification': RULES, 'authorization': config['authorization'],
        'candidate_status': candidate_feasibility(config),
        'source': source_identity(),
        'references_sha256': sha256(run / 'references.json'),
        'preservation_sha256': sha256(run / 'preservation.json'),
        'preservation_check_sha256': sha256(run / 'preservation-check.json'),
        'state': 'prepared-and-sealed',
    }
    protocol['identity'] = fingerprint(protocol)
    write_json(run / 'protocol.json', protocol, run)
    return protocol


def verified_protocol(config, checksum, run):
    validate_config(config)
    run = Path(run)
    document = read_json(run / 'protocol.json')
    identity = document.pop('identity', None)
    if identity != fingerprint(document):
        raise InclusionError('sealed protocol identity drift')
    if (document['configuration'] != config or document['configuration_checksum'] != checksum
            or document['source'] != source_identity()
            or document['registry'] != config['registry']
            or document['candidates'] != REGISTRY
            or document['calibration'] != CALIBRATION
            or document['policy'] != POLICY
            or document['qualification'] != RULES
            or document['authorization'] != config['authorization']):
        raise InclusionError('prepared configuration/source/registry drift; use a fresh run')
    for name, field in (('references', 'references_sha256'),
                        ('preservation', 'preservation_sha256'),
                        ('preservation-check', 'preservation_check_sha256')):
        check_hash(run / f'{name}.json', document[field])
    check_hash(ROOT / config['references']['change07_final_journal']['path'],
               config['references']['change07_final_journal']['sha256'])
    check_hash(ROOT / config['references']['change08_utility_index']['path'],
               CHANGE08_INDEX_SHA256)
    document['identity'] = identity
    return document


def development_context():
    config, _ = load_final_config(ROOT / 'experiments/finalization.json')
    context, semantic_config, checksum, _ = load_accepted_context(config)
    store, _, _ = accepted_embedding_store(config, context, semantic_config, checksum)
    return context, store
