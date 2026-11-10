"""Acquire published model weights, never experiment ratings or remote predictions.

Run this network-only acquisition separately from the offline teacher service.
The caller must supply the repository's finite cgroup resource guard. Cached
Hub downloads resume; an existing provenance manifest is never overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
API_URL = f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true'
LICENSE_URL = f'https://huggingface.co/{MODEL}/raw/{REVISION}/LICENSE'
FILES = (
    'LICENSE', 'README.md', 'config.json', 'generation_config.json',
    'merges.txt', 'model-00001-of-00003.safetensors',
    'model-00002-of-00003.safetensors', 'model-00003-of-00003.safetensors',
    'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
    'vocab.json',
)


def file_fingerprints(path, *, include_git_blob=False):
    """One bounded read pass; Git identity is needed only for non-LFS files."""
    path = Path(path)
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(f'blob {size}\0'.encode()) if include_git_blob else None
    observed = 0
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            sha256.update(chunk)
            if git_blob is not None:
                git_blob.update(chunk)
            observed += len(chunk)
    if observed != size or path.stat().st_size != size:
        raise ValueError(f'file changed while hashing: {path}')
    result = {'sha256': sha256.hexdigest(), 'bytes': size}
    if git_blob is not None:
        result['git_blob_sha1'] = git_blob.hexdigest()
    return result


def verify_file(path, remote):
    """Bind local bytes to the pinned Hub LFS hash or ordinary Git blob."""
    result = file_fingerprints(path, include_git_blob=remote.get('lfs') is None)
    if type(remote.get('size')) is not int or result['bytes'] != remote['size']:
        raise ValueError(f'remote/local size mismatch: {path}')
    if remote.get('lfs') is not None:
        if (result['sha256'] != remote['lfs'].get('sha256')
                or result['bytes'] != remote['lfs'].get('size')):
            raise ValueError(f'pinned LFS checksum mismatch: {path}')
    elif result['git_blob_sha1'] != remote.get('blobId'):
        raise ValueError(f'pinned Git blob checksum mismatch: {path}')
    return result


def acquire(out, cache_dir=None):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f'refusing to overwrite model provenance: {out}')
    request = urllib.request.Request(
        API_URL, headers={'User-Agent': 'reading-priority-local-model-acquisition/1'})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError('model metadata exceeds the one-MiB acquisition bound')
    info = json.loads(raw)
    if (info.get('id') != MODEL or info.get('sha') != REVISION
            or info.get('private') is not False or info.get('gated') is not False
            or info.get('disabled') is not False
            or info.get('cardData', {}).get('license') != 'apache-2.0'):
        raise ValueError('pinned public model identity/license differs from the recipe')
    remote_files = {entry['rfilename']: entry for entry in info['siblings']}
    if not set(FILES) <= set(remote_files):
        raise ValueError('pinned model repository lacks required inference files')
    sizes = [remote_files[name].get('size') for name in FILES]
    if (any(type(size) is not int or size <= 0 for size in sizes)
            or sum(sizes) > 10 * 1024**3):
        raise ValueError('pinned model file sizes violate the acquisition bound')

    # Only public model artifacts are downloaded. No source dataset, query,
    # researcher label, prompt or prediction is sent to an inference service.
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(
        MODEL, revision=REVISION, allow_patterns=list(FILES), max_workers=1,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )).resolve()
    fingerprints = {}
    for name in FILES:
        fingerprints[name] = verify_file(snapshot / name, remote_files[name])
        print(json.dumps({'verified': name, **fingerprints[name]}), flush=True)
    config = json.loads((snapshot / 'config.json').read_text(encoding='utf-8'))
    if (config.get('model_type') != 'qwen3'
            or config.get('architectures') != ['Qwen3ForCausalLM']):
        raise ValueError('downloaded checkpoint is not the registered native Qwen3 model')
    weight_map = json.loads((snapshot / 'model.safetensors.index.json').read_text(
        encoding='utf-8'))['weight_map']
    if set(weight_map.values()) != {name for name in FILES if name.endswith('.safetensors')}:
        raise ValueError('checkpoint index refers to unbound or missing weight shards')
    manifest = {
        'schema_version': 1,
        'kind': 'local-teacher-model-manifest',
        'model': MODEL,
        'revision': REVISION,
        'license': 'Apache-2.0',
        'license_url': LICENSE_URL,
        'snapshot_path': str(snapshot),
        'files': fingerprints,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source': {
            'url': API_URL,
            'response_sha256': hashlib.sha256(raw).hexdigest(),
            'files': {name: remote_files[name] for name in FILES},
            'last_modified': info.get('lastModified'),
        },
        'acquisition': {
            'argv': sys.argv,
            'cwd': str(Path.cwd()),
            'python': sys.executable,
            'script_sha256': file_fingerprints(__file__)['sha256'],
            'runtime_lock_sha256': file_fingerprints(
                ROOT / 'runtimes/local_teacher/uv.lock')['sha256'],
            'dependencies': {name: version(name) for name in (
                'torch', 'transformers', 'huggingface-hub', 'bitsandbytes', 'accelerate')},
            'selection_basis': (
                'Public Apache-2.0 pinned native Qwen3 weights, installed '
                'Transformers compatibility and 4B NF4 resource fit. '
                'Model-card performance and LLM-judge results are not used.'),
            'experiment_data_uploaded': False,
            'remote_prediction_inference': False,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'manifest': str(out), 'files': len(fingerprints),
                      'bytes': sum(item['bytes'] for item in fingerprints.values()),
                      'manifest_sha256': file_fingerprints(out)['sha256']}), flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path)
    args = parser.parse_args(argv)
    acquire(args.out, args.cache_dir)


if __name__ == '__main__':
    main()
