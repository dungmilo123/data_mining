"""Pinned Hub acquisition; verify git/LFS bytes before local-only loading."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

from ..data import ROOT
from .config import BASE, REGISTRY, RepresentationError, read_json
from .io import check_destination, write_json
from .protocol import seal, verify_seal


REPOSITORIES = {
    'base': {**BASE, 'weight': 'pytorch_model.bin',
             'weight_sha256': '801eda968fad1752fe846a8e572bfdc25202be85544680dda4c99f4589646ebc',
             'card_blob': 'dccf2424f81a1f5f1eb2a97d227a7678251b7def'},
    'classification': {**REGISTRY['B']['adapter'], 'weight': 'pytorch_adapter.bin',
                      'weight_sha256': 'bf733988173916c54e731618a6f1cfdfd0ca3f911fe2a7b3c3085aa76405c9e5',
                      'card_blob': 'b1dfe9c77f7b79ddbfdd52212b84938040e6c229'},
    'proximity': {**REGISTRY['C']['adapter'], 'weight': 'pytorch_adapter.bin',
                 'weight_sha256': '5b6105714f78b294daa7e2d181134df12f0acb7a4ec7c1e3c13e512c908db94a',
                 'card_blob': '866a2e640dbc3c3dffe1dc9aa3f6114b7dabcfd5'},
    'qwen': {'model': REGISTRY['D']['model'], 'revision': REGISTRY['D']['revision'],
             'weight': 'model.safetensors',
             'weight_sha256': '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd',
             'card_blob': '00a82ea60dfb1d8aed899c16e2b4f12673cd2f79'},
}


def file_hashes(path):
    path = Path(path)
    digest = hashlib.sha256()
    blob = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
            blob.update(block)
    return {'sha256': digest.hexdigest(), 'blob_id': blob.hexdigest(),
            'size': path.stat().st_size}


def validate_upstream(key, metadata):
    expected = REPOSITORIES[key]
    if metadata.get('id') != expected['model'] or metadata.get('sha') != expected['revision']:
        raise RepresentationError(f'{key}: wrong pinned repository/revision')
    siblings = metadata.get('siblings', [])
    files = {row['rfilename']: row for row in siblings if row['rfilename'] != '.gitattributes'}
    required = ({'README.md', 'adapter_config.json', 'pytorch_adapter.bin'}
                if key in ('classification', 'proximity') else
                {'README.md', 'config.json', 'tokenizer.json', 'tokenizer_config.json', expected['weight']})
    if not required <= files.keys() or len({r['rfilename'] for r in siblings}) != len(siblings):
        raise RepresentationError(f'{key}: missing/duplicate pinned assets')
    if (files[expected['weight']].get('lfs', {}).get('sha256') != expected['weight_sha256']
            or files['README.md'].get('blobId') != expected['card_blob']):
        raise RepresentationError(f'{key}: pinned weight/card identity mismatch')
    if any(Path(name).is_absolute() or '..' in Path(name).parts for name in files):
        raise RepresentationError('invalid upstream asset path')
    return files


def verify_file(path, upstream):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1:
        raise RepresentationError(f'missing/aliased model asset: {path}')
    observed = file_hashes(path)
    lfs = upstream.get('lfs', {}).get('sha256')
    matches = observed['sha256'] == lfs if lfs else observed['blob_id'] == upstream.get('blobId')
    if not matches or observed['size'] != upstream.get('size'):
        raise RepresentationError(f'corrupted model asset: {path}')
    return observed


def verify_repository(key, directory, metadata):
    directory = Path(directory)
    files = validate_upstream(key, metadata)
    actual = {str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file()}
    if actual != set(files):
        raise RepresentationError(f'{key}: missing/extra model files')
    assets = {name: verify_file(directory / name, row) for name, row in sorted(files.items())}
    card = (directory / 'README.md').read_text(encoding='utf-8')
    import yaml
    pieces = card.split('---', 2)
    header = yaml.safe_load(pieces[1]) if len(pieces) == 3 and not pieces[0].strip() else {}
    header = header or {}
    if key == 'proximity':
        if 'apache' not in card.lower() or '2.0' not in card:
            raise RepresentationError('proximity pinned card does not establish Apache-2.0 attribution')
        license_source = {'license': 'Apache-2.0', 'source': 'pinned-card-body',
                          'metadata_license': header.get('license'),
                          'card_sha256': assets['README.md']['sha256']}
    else:
        if str(header.get('license', '')).lower() != 'apache-2.0':
            raise RepresentationError(f'{key}: pinned card license mismatch')
        license_source = {'license': 'Apache-2.0', 'source': 'pinned-card-metadata',
                          'card_sha256': assets['README.md']['sha256']}
    return seal({'key': key, 'repository': REPOSITORIES[key],
                 'upstream': {'id': metadata['id'], 'sha': metadata['sha'],
                              'siblings': [files[name] for name in sorted(files)]},
                 'assets': assets, 'license': license_source})


def _get_json(url):
    with urlopen(Request(url, headers={'User-Agent': 'reading-priority-change10/1'}), timeout=60) as response:
        return json.load(response)


def download(url, path, upstream, run):
    path = Path(path)
    if path.exists():
        return verify_file(path, upstream)
    check_destination(path, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
            temporary = Path(target.name)
            with urlopen(Request(url, headers={'User-Agent': 'reading-priority-change10/1'}), timeout=120) as source:
                for block in iter(lambda: source.read(1024**2), b''):
                    target.write(block)
                    if target.tell() > upstream['size']:
                        raise RepresentationError('asset download exceeds pinned size')
            target.flush()
            os.fsync(target.fileno())
        observed = verify_file(temporary, upstream)
        check_destination(path, run)
        os.link(temporary, path)
        return observed
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def acquire_models(run):
    run = Path(run)
    repositories = {}
    for key, expected in REPOSITORIES.items():
        metadata_path = run / f'models/{key}-upstream.json'
        if metadata_path.exists():
            metadata = read_json(metadata_path)
        else:
            raw = _get_json(f'https://huggingface.co/api/models/{expected["model"]}/revision/'
                            f'{expected["revision"]}?blobs=true')
            validate_upstream(key, raw)
            metadata = {'id': raw['id'], 'sha': raw['sha'], 'siblings': raw['siblings']}
            write_json(metadata_path, metadata, run)
        files = validate_upstream(key, metadata)
        directory = run / f'models/{key}'
        for name, entry in sorted(files.items()):
            url = f'https://huggingface.co/{expected["model"]}/resolve/{expected["revision"]}/{name}'
            download(url, directory / name, entry, run)
        repositories[key] = verify_repository(key, directory, metadata)
    document = seal({'schema_version': 1, 'repositories': repositories,
                     'candidate_repositories': {'B': ['base', 'classification'],
                                                'C': ['base', 'proximity'], 'D': ['qwen']},
                     'source': 'official pinned Hub git/LFS metadata',
                     'total_model_bytes': sum(v['size'] for r in repositories.values()
                                              for v in r['assets'].values())})
    write_json(run / 'models.json', document, run)
    return document


def verify_models(path):
    path = Path(path)
    document = read_json(path)
    verify_seal(document)
    if set(document['repositories']) != set(REPOSITORIES):
        raise RepresentationError('model manifest repository registry mismatch')
    for key, original in document['repositories'].items():
        verified = verify_repository(key, path.parent / f'models/{key}', original['upstream'])
        if verified != original:
            raise RepresentationError('model manifest asset/provenance drift')
    return document
