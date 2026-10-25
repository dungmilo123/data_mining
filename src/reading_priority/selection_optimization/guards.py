"""Executed cache-only guards for every policy/reporting stage."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def cache_only():
    def prohibited(*args, **kwargs):
        raise RuntimeError('selection cache-only stage attempted fit/encode/network')
    with ExitStack() as stack:
        for name in ('socket.socket', 'socket.create_connection', 'socket.getaddrinfo',
                     'sklearn.kernel_ridge.KernelRidge.fit',
                     'sklearn.linear_model.LogisticRegression.fit',
                     'reading_priority.embeddings.FrozenEncoder.encode'):
            stack.enter_context(patch(name, side_effect=prohibited))
        yield
