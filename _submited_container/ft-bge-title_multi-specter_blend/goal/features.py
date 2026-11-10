"""Feature blocks for goal-mode candidates.

Pretrained embeddings are label-free external knowledge; they are cached with
their source/revision and full-population fingerprints. Lexical vocabularies are
fit on the training fold only. Unsupervised use of visible test metadata
(transductive TF-IDF) is never enabled here to keep the leakage guard strict.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from reading_priority import data

ROOT = data.ROOT
EMBEDDINGS = ROOT / 'artifacts' / 'goal' / 'embeddings'
ABSTRACTS = ROOT / 'artifacts' / 'change05' / 'main-v5' / 'snapshot' / 'papers.jsonl'
QWEN = ROOT / 'artifacts' / 'change10' / 'authorized-v1' / 'submission-vectors'
BGE_MODEL = 'BAAI/bge-base-en-v1.5'
BGE_REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'


def _load_npz_ids(path):
    cached = np.load(path, allow_pickle=False)
    return [str(i) for i in cached['ids']], np.asarray(cached['vectors'], dtype=np.float32)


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
