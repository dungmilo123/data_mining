"""Prepare and authenticate immutable research/partition seals."""
from __future__ import annotations

from pathlib import Path

from ..data import sha256
from ..splits import fingerprint
from .config import ReliabilityError, read_json, validate_config
from .io import inventory, source_identity, write_json
from .references import REFERENCE_HASHES, check_hash, verify_references


def protocol_document(config, checksum, references, preservation, source):
    validate_config(config)
    document = {'schema_version': 1, 'configuration': config,
                'configuration_sha256': checksum, 'source': source,
                'references_sha256': references, 'preservation_sha256': preservation,
                'state': 'prepared-and-sealed'}
    document['identity'] = fingerprint(document)
    return document


def prepare(config, checksum, run, partitions):
    run, partitions = Path(run), Path(partitions)
    if run.resolve() == partitions.resolve():
        raise ReliabilityError('scientific and partition namespaces must be distinct')
    for folder in (run, partitions):
        if folder.exists() and any(folder.iterdir()):
            raise ReliabilityError('prepare requires new empty scientific and partition namespaces')
    preservation = inventory()
    bundle = verify_references()
    write_json(run / 'preservation.json', preservation, run)
    write_json(run / 'references.json', bundle.receipt, run)
    document = protocol_document(config, checksum, sha256(run / 'references.json'),
                                 sha256(run / 'preservation.json'), source_identity())
    write_json(run / 'protocol.json', document, run)
    write_json(partitions / 'protocol.json', document, partitions)
    return {'state': document['state'], 'protocol_identity': document['identity'],
            'protected_files': len(preservation['files'])}


def verified_protocol(config, checksum, run, partitions):
    validate_config(config)
    run, partitions = Path(run), Path(partitions)
    document = read_json(run / 'protocol.json')
    expected = protocol_document(config, checksum, sha256(run / 'references.json'),
                                 sha256(run / 'preservation.json'), source_identity())
    if document != expected or read_json(partitions / 'protocol.json') != expected:
        raise ReliabilityError('protocol/configuration/source seal drift; use a fresh namespace')
    for path, digest in REFERENCE_HASHES.items():
        from ..data import ROOT
        check_hash(ROOT / path, digest)
    return document


def verified_freeze(config, checksum, run, partitions):
    protocol = verified_protocol(config, checksum, run, partitions)
    freeze = read_json(Path(partitions) / 'freeze.json')
    material = {k: v for k, v in freeze.items() if k != 'identity'}
    if (freeze.get('identity') != fingerprint(material)
            or freeze.get('protocol_identity') != protocol['identity']):
        raise ReliabilityError('partition freeze identity drift')
    for path, digest in freeze['files'].items():
        check_hash(Path(partitions) / path, digest)
    return protocol, freeze


def verified_choices(run, protocol, freeze):
    choices = read_json(Path(run) / 'choices.json')
    material = {k: v for k, v in choices.items() if k != 'identity'}
    if (choices.get('identity') != fingerprint(material)
            or choices.get('protocol_identity') != protocol['identity']
            or choices.get('freeze_identity') != freeze['identity']):
        raise ReliabilityError('inner-only choices seal identity drift')
    for path, digest in choices['inputs'].items():
        check_hash(Path(run) / path, digest)
    return choices
