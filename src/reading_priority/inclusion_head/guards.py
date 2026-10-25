"""Executed cache-only guards for every reporting/recommendation stage."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def cache_only():
    def prohibited(*args, **kwargs):
        raise RuntimeError('inclusion cache-only stage attempted fit/encode/network')
    with ExitStack() as stack:
        for name in ('socket.socket', 'socket.create_connection', 'socket.getaddrinfo',
                     'sklearn.kernel_ridge.KernelRidge.fit',
                     'sklearn.linear_model.LogisticRegression.fit',
                     'sklearn.svm.LinearSVC.fit', 'sklearn.svm.SVC.fit',
                     'sklearn.tree.DecisionTreeClassifier.fit',
                     'reading_priority.semantic_models.fit_gain',
                     'reading_priority.embeddings.FrozenEncoder.encode'):
            stack.enter_context(patch(name, side_effect=prohibited))
        yield
