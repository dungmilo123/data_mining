"""No network, encoder, training weights, or deployment in Change 11 stages."""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

from .config import ReliabilityError


def reject_training_weights(weights=None):
    if weights is not None:
        raise ReliabilityError('density weights are diagnostic/partition-only, never training weights')


def forbidden(*args, **kwargs):
    raise ReliabilityError('network, encoding or deployment forbidden in Change 11')


@contextmanager
def offline():
    with patch('socket.socket', forbidden), patch('socket.create_connection', forbidden), \
            patch('socket.getaddrinfo', forbidden), patch('reading_priority.embeddings.FrozenEncoder.encode', forbidden), \
            patch('reading_priority.embeddings.load_encoder', forbidden):
        yield


@contextmanager
def no_predictive_fits():
    with patch('sklearn.kernel_ridge.KernelRidge.fit', forbidden), \
            patch('sklearn.linear_model.LogisticRegression.fit', forbidden), \
            patch('sklearn.cluster.KMeans.fit', forbidden), \
            patch('sklearn.decomposition.PCA.fit_transform', forbidden):
        yield
