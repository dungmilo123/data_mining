"""Frozen BGE-base token states for the rated-memory cross-attention pilot.

Encodes one text per paper in the supplied order (training file order, then
test file order) as per-token ``last_hidden_state`` rows and writes one atomic
cache:

    ids      unique string IDs, shape [N]
    states   float16 last hidden states, shape [N, max_length, 768]
    mask     bool attention mask (True = valid token), shape [N, max_length]
    metadata JSON object (no labels, no retrieval ratings)

Two text sources are supported.  The default (no ``--corpus``) encodes the
exact supplied titles at the historical 64-token limit.  ``--corpus`` reads a
validated ``reading-priority-metadata-corpus`` document and encodes, for every
covered paper, the exact original title + two newlines + the exact original
abstract; papers without an abstract keep the exact title.  Nothing is
summarized, normalized, scored or otherwise fitted on the corpus.

The corpus is validated before any encoding: schema version/kind, the complete
ordered 3090-ID set against the current datasets, every paper's current
metadata, every abstract's UTF-8 SHA256, provenance/coverage presence and the
absence of label/rating/target fields.  Abstract coverage is partial by
construction, so the covered/missing counts and missing-provenance count are
recorded explicitly; coverage alone is not a model-quality claim.

The encoder is fixed per item and never fitted on the corpus.  Inference is
float32 with dropout disabled; the persisted states are cast to float16.  The
model is loaded from the local Hugging Face cache only (``local_files_only``),
with ``trust_remote_code=False`` and no generation path.  GPU-only libraries
are imported lazily so corpus/identity validation stays testable on a CPU-only
root environment.

Work is checkpointed in atomic per-shard NPZ files keyed by the full input
identity, so an interrupted run resumes at the first missing shard.  The final
NPZ is assembled once from the shards and replaced atomically.  Metadata binds
the source files, ordered papers, model/revision, configuration, versions, the
corpus file/document SHA256, exact-text and abstract fingerprints, per-abstract
provenance fingerprints and a checksum over the persisted arrays.  The shard
identity therefore changes with any abstract, corpus, provenance or
``--max-length`` change.

License provenance: the cached model card at
``~/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5/snapshots/
a5beb1e3e68b9ab74eb54cfd186867f64f240e1a/README.md`` records
``license: mit`` and states that released FlagEmbedding models are MIT-licensed.
This is recorded, not inferred.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

THREADS = 2
DEFAULT_MAX_LENGTH = 64
MAX_SUPPORTED_LENGTH = 512
HIDDEN = 768
SHARD_SIZE = 128
EXPECTED_ROWS = 3090
CORPUS_KIND = 'reading-priority-metadata-corpus'
CORPUS_SCHEMA_VERSION = 1
TEXT_POLICY_TITLE = 'exact supplied title'
TEXT_POLICY_CORPUS = ('exact original title + two newlines + exact original '
                      'abstract when present; exact original title otherwise')
FORBIDDEN_FIELDS = frozenset({
    'label', 'labels', 'rating', 'ratings', 'target', 'targets',
    'priority', 'priorities',
})
HEX64 = re.compile(r'[0-9a-f]{64}')

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', str(THREADS))
os.environ.setdefault('MKL_NUM_THREADS', str(THREADS))
os.environ.setdefault('OPENBLAS_NUM_THREADS', str(THREADS))

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority import data  # noqa: E402

MODEL = 'BAAI/bge-base-en-v1.5'
REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'
LICENSE = 'MIT'
SOURCE = 'datasets/train.csv + datasets/test_formatted.csv'
DEFAULT_OUT = ROOT / 'artifacts' / 'goal3' / 'memory-tokens.npz'


class CorpusError(ValueError):
    """The metadata corpus is stale, malformed or carries labels."""


def sha256_json(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True,
                         separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('ascii')).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def display_path(path):
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def reject_nonfinite_constant(value):
    raise CorpusError(f'corpus contains non-finite JSON constant {value}')


def reject_labels(value, where):
    """Reject any label/rating/target field anywhere in the corpus document."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CorpusError(f'{where}: non-string key {key!r}')
            if key.casefold() in FORBIDDEN_FIELDS:
                raise CorpusError(
                    f'{where}.{key}: label/rating/target fields are forbidden')
            reject_labels(item, f'{where}.{key}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            reject_labels(item, f'{where}[{index}]')


def load_source_papers():
    train = data.load_papers(data.INPUTS['train.csv'], training=True)
    test = data.load_papers(data.INPUTS['test_formatted.csv'])
    papers = [(paper, 'train') for paper in train.papers]
    papers += [(paper, 'test') for paper in test.papers]
    ids = [paper.id for paper, _ in papers]
    if len(ids) != len(set(ids)):
        raise SystemExit('duplicate ids across train/test; refusing to encode')
    input_sha256 = {
        'train.csv': data.sha256(data.INPUTS['train.csv']),
        'test_formatted.csv': data.sha256(data.INPUTS['test_formatted.csv']),
    }
    return papers, input_sha256


def source_rows(papers):
    return [{'id': paper.id, 'title': paper.title} for paper, _ in papers]


def source_metadata(papers):
    return [{'id': paper.id, 'title': paper.title, 'venue': paper.venue,
             'year': paper.year, 'authors': paper.authors, 'doi': paper.doi,
             'dataset': dataset} for paper, dataset in papers]


def row_digests(rows):
    ids = [row['id'] for row in rows]
    titles = [row['title'] for row in rows]
    return {
        'ids_sha256': sha256_json(ids),
        'titles_sha256': sha256_json(titles),
        'rows_sha256': sha256_json(rows),
    }


def validate_corpus(document, expected_rows, path='<corpus>', file_sha256=None,
                    file_size=None):
    """Validate a metadata corpus against the current ordered dataset rows.

    ``expected_rows`` is the current train-then-test order with the dataset
    fields ``id,title,venue,year,authors,doi,dataset``.  Returns the ordered
    paper/title pairs plus exact encoder texts, coverage counts and the
    provenance/checksum fingerprints used in the cache identity.
    """
    if not isinstance(document, dict):
        raise CorpusError(f'{path}: corpus must be a JSON object')
    reject_labels(document, path)
    if type(document.get('schema_version')) is not int:
        raise CorpusError(f'{path}.schema_version must be an integer')
    if document['schema_version'] != CORPUS_SCHEMA_VERSION:
        raise CorpusError(f'{path}.schema_version must be {CORPUS_SCHEMA_VERSION}, '
                          f'got {document["schema_version"]!r}')
    if document.get('kind') != CORPUS_KIND:
        raise CorpusError(f'{path}.kind must be {CORPUS_KIND!r}, '
                          f'got {document.get("kind")!r}')
    provenance = document.get('provenance')
    if not isinstance(provenance, dict) or not provenance:
        raise CorpusError(f'{path}.provenance must be a non-empty object')
    coverage = document.get('coverage')
    if not isinstance(coverage, dict):
        raise CorpusError(f'{path}.coverage must be an object')
    papers = document.get('papers')
    if not isinstance(papers, list) or not papers:
        raise CorpusError(f'{path}.papers must be a non-empty array')
    if len(papers) != len(expected_rows):
        raise CorpusError(f'{path}.papers has {len(papers)} rows but the current '
                          f'datasets have {len(expected_rows)}')
    try:
        document_sha256 = sha256_json(document)
    except (TypeError, ValueError) as error:
        raise CorpusError(f'{path}: corpus is not canonical JSON: {error}') from error

    rows = []
    texts = []
    abstracts = []
    abstract_hashes = []
    abstract_provenance = []
    seen = set()
    covered = 0
    missing = 0
    provenance_missing = 0
    for index, (row, expected) in enumerate(zip(papers, expected_rows)):
        where = f'{path}.papers[{index}]'
        if not isinstance(row, dict):
            raise CorpusError(f'{where} must be an object')
        for field in ('id', 'title', 'venue', 'authors', 'doi'):
            value = row.get(field)
            if not isinstance(value, str):
                raise CorpusError(f'{where}.{field} must be a string')
            if value != expected[field]:
                raise CorpusError(f'{where}.{field} is stale: corpus has '
                                  f'{value!r}, current data has {expected[field]!r}')
        year = row.get('year')
        if type(year) is not int:
            raise CorpusError(f'{where}.year must be an integer')
        if year != expected['year']:
            raise CorpusError(f'{where}.year is stale: corpus has {year!r}, '
                              f'current data has {expected["year"]!r}')
        dataset = row.get('dataset')
        if dataset not in ('train', 'test'):
            raise CorpusError(f'{where}.dataset must be "train" or "test"')
        if dataset != expected['dataset']:
            raise CorpusError(f'{where}.dataset is stale: corpus has {dataset!r}, '
                              f'current data has {expected["dataset"]!r}')
        paper_id = row['id']
        if paper_id in seen:
            raise CorpusError(f'{where}.id {paper_id!r} is duplicated')
        seen.add(paper_id)

        title = row['title']
        abstract = row.get('abstract')
        checksum = row.get('abstract_sha256')
        source = row.get('abstract_provenance')
        if abstract is None:
            if checksum is not None:
                raise CorpusError(f'{where}.abstract_sha256 must be null without '
                                  'an abstract')
            if source is not None:
                raise CorpusError(f'{where}.abstract_provenance must be null '
                                  'without an abstract')
            text = title
            missing += 1
            abstract_hashes.append(None)
            abstracts.append(None)
            abstract_provenance.append(None)
        else:
            if not isinstance(abstract, str) or not abstract.strip():
                raise CorpusError(f'{where}.abstract must be a nonempty string')
            if not isinstance(checksum, str) or HEX64.fullmatch(checksum) is None:
                raise CorpusError(f'{where}.abstract_sha256 must be a lowercase '
                                  'hex SHA256')
            if checksum != sha256_text(abstract):
                raise CorpusError(f'{where}.abstract_sha256 does not match the '
                                  'original abstract text')
            if source is not None and not isinstance(source, dict):
                raise CorpusError(f'{where}.abstract_provenance must be an object '
                                  'or null')
            if not source:
                provenance_missing += 1
            text = title + '\n\n' + abstract
            covered += 1
            abstract_hashes.append(checksum)
            abstracts.append(abstract)
            abstract_provenance.append(source)
        rows.append({'id': paper_id, 'title': title})
        texts.append(text)

    return {
        'path': path,
        'file_sha256': file_sha256,
        'file_size': file_size,
        'document_sha256': document_sha256,
        'schema_version': CORPUS_SCHEMA_VERSION,
        'kind': CORPUS_KIND,
        'paper_count': len(rows),
        'abstract_covered': covered,
        'abstract_missing': missing,
        'abstract_provenance_missing': provenance_missing,
        'papers': rows,
        'texts': texts,
        'provenance': provenance,
        'coverage': coverage,
        'provenance_sha256': sha256_json(provenance),
        'coverage_sha256': sha256_json(coverage),
        'texts_sha256': sha256_json(texts),
        'abstract_texts_sha256': sha256_json(abstracts),
        'abstract_sha256': sha256_json(abstract_hashes),
        'abstract_provenance_sha256': sha256_json(abstract_provenance),
    }


def load_corpus(path, expected_rows):
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise CorpusError(f'{path}: cannot read corpus: {error}') from error
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as error:
        raise CorpusError(f'{path}: corpus is not UTF-8: {error}') from error
    try:
        document = json.loads(text, parse_constant=reject_nonfinite_constant)
    except json.JSONDecodeError as error:
        raise CorpusError(f'{path}: corpus is not valid JSON: {error}') from error
    return validate_corpus(document, expected_rows, path=display_path(path),
                           file_sha256=hashlib.sha256(raw).hexdigest(),
                           file_size=len(raw))


def corpus_identity(corpus):
    return {
        'corpus_path': corpus['path'],
        'corpus_file_sha256': corpus['file_sha256'],
        'corpus_file_size': corpus['file_size'],
        'corpus_document_sha256': corpus['document_sha256'],
        'corpus_schema_version': corpus['schema_version'],
        'corpus_kind': corpus['kind'],
        'corpus_paper_count': corpus['paper_count'],
        'corpus_abstract_covered': corpus['abstract_covered'],
        'corpus_abstract_missing': corpus['abstract_missing'],
        'corpus_abstract_provenance_missing': corpus['abstract_provenance_missing'],
        'corpus_provenance_sha256': corpus['provenance_sha256'],
        'corpus_coverage_sha256': corpus['coverage_sha256'],
        'corpus_texts_sha256': corpus['texts_sha256'],
        'corpus_abstract_texts_sha256': corpus['abstract_texts_sha256'],
        'corpus_abstract_sha256': corpus['abstract_sha256'],
        'corpus_abstract_provenance_sha256': corpus['abstract_provenance_sha256'],
    }


def base_spec(args, rows, input_sha256, digests, script_sha256, versions,
              corpus=None):
    spec = {
        'version': 1,
        'artifact': 'reading-priority-memory-tokens',
        'source': SOURCE,
        'model': MODEL,
        'revision': REVISION,
        'license': LICENSE,
        'license_source': ('cached BAAI/bge-base-en-v1.5 README.md: license: mit '
                           '(FlagEmbedding MIT License)'),
        'max_length': args.max_length,
        'hidden_size': HIDDEN,
        'padding': 'max_length',
        'padding_side': 'right',
        'truncation': True,
        'token_states': 'last_hidden_state',
        'attention': 'sdpa',
        'mask_semantics': 'true = valid token',
        'cls_index': 0,
        'inference_dtype': 'float32',
        'storage_dtype': 'float16',
        'mask_dtype': 'bool',
        'batch_size': args.batch_size,
        'memory_fraction': args.memory_fraction,
        'threads': THREADS,
        'dropout': 'disabled-eval',
        'generation': False,
        'labels_used': False,
        'text_policy': TEXT_POLICY_TITLE,
        'torch': versions['torch'],
        'transformers': versions['transformers'],
        'script_sha256': script_sha256,
        'input_sha256': input_sha256,
        'row_count': len(rows),
        **digests,
    }
    if corpus is not None:
        spec['source'] = f'{SOURCE} + {corpus["path"]}'
        spec['text_policy'] = TEXT_POLICY_CORPUS
        spec.update(corpus_identity(corpus))
    return spec


def cache_identity(spec, rows):
    return sha256_json({'spec': spec, 'rows': rows})


def hash_array(digest, array, dtype):
    """Stream C-order bytes in bounded chunks instead of one full-size copy."""
    flat = np.ascontiguousarray(array, dtype=dtype).reshape(-1)
    step = max(1, (1 << 20) // max(1, flat.itemsize))
    for start in range(0, flat.size, step):
        digest.update(flat[start:start + step].tobytes(order='C'))


def final_checksum(ids, states, mask):
    digest = hashlib.sha256()
    digest.update(b'reading-priority-memory-tokens-v1\0')
    digest.update(json.dumps(ids, ensure_ascii=True,
                             separators=(',', ':')).encode('ascii'))
    digest.update(b'\0')
    hash_array(digest, states, '<f2')
    digest.update(b'\0')
    hash_array(digest, mask, np.bool_)
    return digest.hexdigest()


def encode_shard(model, tokenizer, texts, device, batch_size, max_length, torch):
    count = len(texts)
    states = np.empty((count, max_length, HIDDEN), dtype=np.float16)
    mask = np.empty((count, max_length), dtype=np.bool_)
    for start in range(0, count, batch_size):
        block = texts[start:start + batch_size]
        encoded = tokenizer(block, padding='max_length', truncation=True,
                            max_length=max_length, return_tensors='pt')
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded)
        hidden = output.last_hidden_state
        if hidden.shape != (len(block), max_length, HIDDEN):
            raise RuntimeError(f'unexpected hidden state shape {tuple(hidden.shape)}')
        block_states = hidden.to(torch.float16).cpu().numpy()
        block_mask = encoded['attention_mask'].to(torch.bool).cpu().numpy()
        if not np.isfinite(block_states).all():
            raise RuntimeError('non-finite token states')
        if not block_mask[:, 0].all():
            raise RuntimeError('CLS token is masked in at least one row')
        states[start:start + len(block)] = block_states
        mask[start:start + len(block)] = block_mask
    return states, mask


def load_shard(path, expected_ids, input_digest, max_length):
    with np.load(path, allow_pickle=False) as payload:
        ids = payload['ids']
        states = payload['states']
        mask = payload['mask']
        metadata = json.loads(str(payload['metadata']))
    if metadata.get('input_digest') != input_digest:
        raise RuntimeError(f'{path}: shard was built for a different input digest')
    if metadata.get('ids_sha256') != sha256_json(list(expected_ids)):
        raise RuntimeError(f'{path}: shard id digest does not match the requested rows')
    if ids.tolist() != list(expected_ids):
        raise RuntimeError(f'{path}: shard ids do not match the requested rows')
    expected = (len(expected_ids), max_length, HIDDEN)
    if states.shape != expected or states.dtype != np.float16:
        raise RuntimeError(f'{path}: invalid states {states.shape} {states.dtype}')
    if mask.shape != (len(expected_ids), max_length) or mask.dtype != np.bool_:
        raise RuntimeError(f'{path}: invalid mask {mask.shape} {mask.dtype}')
    if not np.isfinite(states).all() or not mask[:, 0].all():
        raise RuntimeError(f'{path}: invalid token state/mask content')
    if metadata.get('checksum') != final_checksum(list(expected_ids), states, mask):
        raise RuntimeError(f'{path}: shard array checksum mismatch')
    return states, mask


def load_gpu_libraries():
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    return torch, transformers, AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--corpus', type=Path, default=None,
                        help='validated metadata corpus; omit for exact titles')
    parser.add_argument('--max-length', type=int, default=DEFAULT_MAX_LENGTH,
                        help=f'token limit in [1, {MAX_SUPPORTED_LENGTH}]')
    parser.add_argument('--rows', type=int, default=0,
                        help='encode only the first N supplied rows (0 = all)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--memory-fraction', type=float, default=0.6)
    args = parser.parse_args()

    if not 1 <= args.max_length <= MAX_SUPPORTED_LENGTH:
        raise SystemExit(f'--max-length must be in [1, {MAX_SUPPORTED_LENGTH}]')
    if args.rows < 0:
        raise SystemExit('--rows must be nonnegative')
    if args.batch_size < 1:
        raise SystemExit('--batch-size must be positive')
    if not 0.0 < args.memory_fraction <= 0.6:
        raise SystemExit('--memory-fraction must be in (0, 0.6]')

    papers, input_sha256 = load_source_papers()
    full_rows = source_rows(papers)
    if args.rows > len(full_rows):
        raise SystemExit(f'--rows {args.rows} exceeds the {len(full_rows)} supplied rows')

    corpus = None
    texts = [row['title'] for row in full_rows]
    if args.corpus is not None:
        if len(full_rows) != EXPECTED_ROWS:
            raise SystemExit(f'corpus mode expects {EXPECTED_ROWS} current rows, '
                             f'found {len(full_rows)}')
        try:
            corpus = load_corpus(args.corpus, source_metadata(papers))
        except CorpusError as error:
            raise SystemExit(f'invalid corpus: {error}') from error
        texts = corpus['texts']

    rows = full_rows
    if args.rows:
        rows = rows[:args.rows]
        texts = texts[:args.rows]
    elif len(rows) != EXPECTED_ROWS:
        raise SystemExit(f'expected {EXPECTED_ROWS} supplied rows, found {len(rows)}')
    if len(texts) != len(rows):
        raise SystemExit(f'text/row count mismatch: {len(texts)} texts, '
                         f'{len(rows)} rows')

    digests = row_digests(rows)
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    try:
        torch, transformers, AutoModel, AutoTokenizer = load_gpu_libraries()
    except ImportError as error:
        raise SystemExit(f'GPU runtime is required (torch/transformers missing): '
                         f'{error}') from error
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required; this worker has no CPU fallback')
    versions = {'torch': torch.__version__,
                'transformers': transformers.__version__}
    spec = base_spec(args, rows, input_sha256, digests, script_sha256, versions,
                     corpus)
    input_digest = cache_identity(spec, rows)
    shard_dir = args.out.parent / f'{args.out.stem}-shards' / input_digest
    shard_dir.mkdir(parents=True, exist_ok=True)
    row_count = len(rows)
    smoke = row_count != EXPECTED_ROWS
    print(json.dumps({'model': MODEL, 'revision': REVISION, 'row_count': row_count,
                      'max_length': args.max_length, 'smoke': smoke,
                      'corpus': None if corpus is None else corpus['path'],
                      'corpus_sha256': None if corpus is None else corpus['file_sha256'],
                      'abstract_covered': None if corpus is None else corpus['abstract_covered'],
                      'abstract_missing': None if corpus is None else corpus['abstract_missing'],
                      'abstract_provenance_missing': (
                          None if corpus is None else corpus['abstract_provenance_missing']),
                      'input_digest': input_digest,
                      'shard_dir': str(shard_dir), 'loading': True}), flush=True)

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    device = torch.device('cuda')

    model = None
    tokenizer = None
    started = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION,
                                                  local_files_only=True,
                                                  trust_remote_code=False)
        tokenizer.padding_side = 'right'
        model = AutoModel.from_pretrained(MODEL, revision=REVISION,
                                          local_files_only=True,
                                          trust_remote_code=False,
                                          dtype=torch.float32,
                                          attn_implementation='sdpa')
        model.to(device)
        model.eval()
        if int(model.config.hidden_size) != HIDDEN:
            raise RuntimeError(f'expected hidden size {HIDDEN}, '
                               f'got {model.config.hidden_size}')
        positions = getattr(model.config, 'max_position_embeddings', None)
        if positions is not None and int(positions) < args.max_length:
            raise RuntimeError(f'--max-length {args.max_length} exceeds the model '
                               f'position limit {positions}')

        states = np.empty((row_count, args.max_length, HIDDEN), dtype=np.float16)
        mask = np.empty((row_count, args.max_length), dtype=np.bool_)
        for start in range(0, row_count, SHARD_SIZE):
            end = min(start + SHARD_SIZE, row_count)
            path = shard_dir / f'{start:04d}.npz'
            expected_ids = [row['id'] for row in rows[start:end]]
            block_texts = texts[start:end]
            if path.exists():
                shard_states, shard_mask = load_shard(
                    path, expected_ids, input_digest, args.max_length)
                reused = True
            else:
                shard_states, shard_mask = encode_shard(
                    model, tokenizer, block_texts, device, args.batch_size,
                    args.max_length, torch)
                temporary = shard_dir / f'{start:04d}.tmp.npz'
                np.savez(temporary,
                         ids=np.asarray(expected_ids),
                         states=shard_states,
                         mask=shard_mask,
                         metadata=np.asarray(json.dumps({
                             'spec': spec,
                             'input_digest': input_digest,
                             'start': start,
                             'end': end,
                             'papers': rows[start:end],
                             'texts_sha256': sha256_json(block_texts),
                             'ids_sha256': sha256_json(expected_ids),
                             'checksum': final_checksum(expected_ids, shard_states,
                                                        shard_mask),
                         })))
                os.replace(temporary, path)
                reused = False
            states[start:end] = shard_states
            mask[start:end] = shard_mask
            print(json.dumps({'encoded': end, 'row_count': row_count,
                              'reused': reused,
                              'seconds': round(time.monotonic() - started, 1)}),
                  flush=True)

        ids = [row['id'] for row in rows]
        checksum = final_checksum(ids, states, mask)
        metadata = {
            **spec,
            'source_order': 'train.csv file order, then test_formatted.csv file order',
            'papers': rows,
            'smoke': smoke,
            'expected_rows': EXPECTED_ROWS,
            'cuda_device': torch.cuda.get_device_name(0),
            'input_digest': input_digest,
            'shard_dir': str(shard_dir),
            'shard_size': SHARD_SIZE,
            'shard_count': (row_count + SHARD_SIZE - 1) // SHARD_SIZE,
            'command': sys.argv,
            'final_checksum': checksum,
            'checksum_scope': ('sha256 of b"reading-priority-memory-tokens-v1\\0" + '
                               'canonical ids JSON + b"\\0" + C-order little-endian '
                               'float16 states + b"\\0" + C-order bool mask'),
            'wall_seconds': round(time.monotonic() - started, 1),
        }
        if corpus is not None:
            metadata['corpus_provenance'] = corpus['provenance']
            metadata['corpus_coverage'] = corpus['coverage']
            metadata['corpus_abstract_coverage'] = {
                'covered': corpus['abstract_covered'],
                'missing': corpus['abstract_missing'],
                'provenance_missing': corpus['abstract_provenance_missing'],
                'policy': TEXT_POLICY_CORPUS,
            }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_name(args.out.name + '.tmp.npz')
        np.savez(temporary,
                 ids=np.asarray(ids),
                 states=states,
                 mask=mask,
                 metadata=np.asarray(json.dumps(metadata)))
        os.replace(temporary, args.out)
        print(json.dumps({'out': str(args.out), 'row_count': row_count,
                          'max_length': args.max_length,
                          'shape': list(states.shape), 'final_checksum': checksum,
                          'wall_seconds': round(time.monotonic() - started, 1)}),
              flush=True)
    finally:
        model = None
        tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
