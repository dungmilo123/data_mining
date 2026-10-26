"""Reporting guards cover both new and accepted predictive entry points."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def cache_only():
    # platform.platform() lazily invokes `uname -p` on a fresh Linux process.
    # Resolve this read-only metadata before blocking all child processes; the
    # guarded report itself still cannot launch either encoder worker.
    import platform
    platform.platform()
    def prohibited(*args, **kwargs):
        raise RuntimeError('representation cache-only stage attempted fit/encode/network/subprocess')
    with ExitStack() as stack:
        for target in (
            'socket.socket', 'socket.create_connection', 'socket.getaddrinfo',
            'subprocess.Popen', 'sklearn.linear_model.LogisticRegression.fit',
            'sklearn.kernel_ridge.KernelRidge.fit', 'sklearn.svm.SVC.fit',
            'sklearn.svm.SVR.fit', 'sklearn.svm.LinearSVC.fit',
            'reading_priority.semantic_models.fit_gain',
            'reading_priority.embeddings.FrozenEncoder.encode',
            'reading_priority.representation_inclusion.encoders.FrozenTitleEncoder.encode',
            'reading_priority.representation_inclusion.encoders.load_encoder',
            'reading_priority.representation_inclusion.predictions.fit_native',
        ):
            stack.enter_context(patch(target, side_effect=prohibited))
        yield
