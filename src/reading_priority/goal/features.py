"""Feature blocks for goal-mode candidates.

Pretrained embeddings are label-free external knowledge; they are cached with
their source/revision and full-population fingerprints. These recipes currently
fit lexical vocabularies on training rows only. That is an inductive experiment
default, not a competition-wide ban: any transductive recipe must document rule
compliance and simulate its unlabeled query pool locally without pool labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import data

ROOT = data.ROOT
EMBEDDINGS = ROOT / 'artifacts' / 'goal' / 'embeddings'
ABSTRACTS = ROOT / 'artifacts' / 'change05' / 'main-v5' / 'snapshot' / 'papers.jsonl'
QWEN = ROOT / 'artifacts' / 'change10' / 'authorized-v1' / 'submission-vectors'
BGE_MODEL = 'BAAI/bge-base-en-v1.5'
BGE_REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'


def _load_npz_ids(path):
    cached = np.load(path, allow_pickle=False)
    return [str(i) for i in cached['ids']], np.asarray(cached['vectors'], dtype=np.float32)


def load_dense(name, ids):
    """Any cached title embedding under ``embeddings/<name>.npz``.

    The cache stores the full supplied population (3,090 ids); rows are
    re-ordered to the requested population. A missing cache is a hard error so
    no silent re-encoding happens inside an evaluation run.
    """
    path = EMBEDDINGS / f'{name}.npz'
    if not path.exists():
        raise FileNotFoundError(
            f'missing {path}; encode it with runtimes/gpu/encode_titles.py')
    cached_ids, vectors = _load_npz_ids(path)
    where = {pid: row for row, pid in enumerate(cached_ids)}
    missing = [pid for pid in ids if pid not in where]
    if missing:
        raise ValueError(f'{name}: {len(missing)} requested ids not cached')
    return np.stack([vectors[where[pid]] for pid in ids])


def encode_bge(ids, titles, path=None):
    path = Path(EMBEDDINGS / 'bge-titles.npz' if path is None else path)
    if path.exists():
        cached_ids, vectors = _load_npz_ids(path)
        if cached_ids == list(ids):
            return vectors
        raise ValueError(f'{path}: cached ids differ from requested population')
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(BGE_MODEL, device='cpu', revision=BGE_REVISION)
    vectors = np.asarray(model.encode([titles[i] for i in ids], batch_size=32,
                                      convert_to_numpy=True, normalize_embeddings=True),
                         dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(list(ids)), vectors=vectors)
    return vectors


def load_qwen():
    """Qwen3-Embedding-0.6B deployment vectors for all 3,090 supplied titles."""
    index = json.loads((QWEN / 'index.json').read_text(encoding='utf-8'))
    rows, blocks = [], []
    for shard in index['shards']:
        cached = np.load(QWEN / shard['path'], allow_pickle=False)
        meta = json.loads(str(cached['metadata']))
        rows.extend(entry['id'] for entry in meta['rows'])
        blocks.append(np.asarray(cached['vectors'], dtype=np.float32))
    vectors = np.vstack(blocks)
    if len(rows) != len(vectors):
        raise ValueError('qwen shard row/id mismatch')
    order = np.argsort(np.array(rows, dtype=object), kind='stable')
    ids = [rows[i] for i in order]
    return ids, vectors[order]


def abstract_texts():
    """Per-supplied-paper text: title plus abstract separated by a newline."""
    texts = {}
    for line in ABSTRACTS.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        abstract = row.get('abstract_text') if row.get('content_status') == 'usable' else None
        key = (row['dataset'], row['id'])
        texts[key] = (abstract or '').strip()
    return texts


def tfidf_block(fit_texts, eval_texts, kind='char'):
    """Fold-fitted TF-IDF; vocabulary and IDF come from the training fold only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    if kind == 'char':
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,
                                     sublinear_tf=True, norm='l2')
    elif kind == 'word':
        vectorizer = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2,
                                     sublinear_tf=True, norm='l2', stop_words='english')
    else:
        raise ValueError(f'unknown tfidf kind {kind!r}')
    fit_matrix = vectorizer.fit_transform(fit_texts)
    eval_matrix = vectorizer.transform(eval_texts)
    return fit_matrix, eval_matrix


def specter_rows(mode, train, test):
    """Rows for the isolated SPECTER2 encoder: exact titles, optionally + abstract."""
    papers = [(name, paper) for name, dataset in (('train', train), ('test', test))
              for paper in dataset.papers]
    abstracts = abstract_texts() if mode == 'full' else {}
    rows = []
    for name, paper in papers:
        abstract = (abstracts.get((name, paper.id)) or '').strip() if mode == 'full' else ''
        rows.append({'id': paper.id,
                     'text': f'{paper.title} [SEP] {abstract}' if abstract else paper.title})
    return rows


def cosine(fit_matrix, eval_matrix):
    if hasattr(fit_matrix, 'toarray'):
        fit_matrix = fit_matrix.toarray()
    if hasattr(eval_matrix, 'toarray'):
        eval_matrix = eval_matrix.toarray()
    fit_matrix = np.asarray(fit_matrix, dtype=np.float64)
    eval_matrix = np.asarray(eval_matrix, dtype=np.float64)
    return np.clip(eval_matrix @ fit_matrix.T, -1.0, 1.0)


def reference_block(fit_ids, eval_ids, titles):
    """Bibliographic-coupling TF-IDF, with reference vocabulary/IDF fit locally."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    path = ROOT / 'artifacts' / 'goal3' / 'references.json'
    payload = json.loads(path.read_text(encoding='utf-8'))
    source_titles = {row['id']: row['title'] for row in payload['queries']}
    references = payload['references']
    for pid in tuple(fit_ids) + tuple(eval_ids):
        if source_titles[pid] != titles[pid]:
            raise ValueError(f'stale reference metadata for {pid}')
    vectorizer = TfidfVectorizer(token_pattern=r'(?u)\bW[0-9]+\b',
                                 lowercase=False, min_df=2, norm='l2')
    fit = vectorizer.fit_transform([' '.join(references[i]) for i in fit_ids])
    rows = vectorizer.transform([' '.join(references[i]) for i in eval_ids])
    return fit, rows


def openalex_aboutness_block(fit_ids, eval_ids, titles, kind):
    """Published aboutness confidences; vocabulary fits the training fold only."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import normalize
    path = ROOT / 'artifacts' / 'goal3' / 'openalex-aboutness.json'
    payload = json.loads(path.read_text(encoding='utf-8'))
    source_titles = {row['id']: row['title'] for row in payload['queries']}
    for pid in tuple(fit_ids) + tuple(eval_ids):
        if source_titles[pid] != titles[pid]:
            raise ValueError(f'stale OpenAlex aboutness metadata for {pid}')
    values = payload[kind]
    vectorizer = DictVectorizer()
    fit = vectorizer.fit_transform([values[pid] for pid in fit_ids])
    held = vectorizer.transform([values[pid] for pid in eval_ids])
    return normalize(fit), normalize(held)
