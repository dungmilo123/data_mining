"""One fold-fitted character vocabulary shared by all five representations.

Embeddings and character rows are independently normalized; equal-weight
single-encoder hybrids are normalized after sparse concatenation. There is no
population scaling, author, DOI, venue, year or title-length predictor.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from .features import FittedFeatures, resolve_feature_spec
from .semantic import CHAR, REPRESENTATIONS, SemanticError
from .splits import fingerprint


class SemanticFeatures:
    def __init__(self, training_papers, store):
        training_papers = tuple(training_papers)
        store.pool.request(training_papers)
        self.store = store
        self.training_ids = tuple(p.id for p in training_papers)
        self.training_fingerprint = fingerprint([
            (p.id, p.title) for p in training_papers])
        self.lexical = FittedFeatures(resolve_feature_spec('char', {'char': CHAR}))
        self.lexical.fit(training_papers)

    def transform(self, papers):
        papers = tuple(papers)
        self.store.pool.request(papers)
        original_lexical = self.lexical.transform(papers)
        lexical = normalize(original_lexical, norm='l2', copy=True)
        output = {'char': sparse.csr_matrix(original_lexical, dtype=np.float64)}
        for name in ('mpnet', 'bge'):
            embedding = normalize(self.store.lookup(name, papers).astype(np.float64),
                                  norm='l2', copy=True)
            output[name] = embedding
            hybrid = sparse.hstack([sparse.csr_matrix(embedding), lexical], format='csr')
            output[f'{name}-char'] = sparse.csr_matrix(normalize(hybrid, norm='l2'))
        if set(output) != set(REPRESENTATIONS):
            raise SemanticError('incomplete semantic representation matrix')
        return output
