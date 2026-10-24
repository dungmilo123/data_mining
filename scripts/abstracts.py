#!/usr/bin/env python3
"""Change 05 entry point; optional hard offline guard for reproduction proofs."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


def _offline_guard():
    if os.environ.get('ABSTRACT_ENRICHMENT_OFFLINE') != '1':
        return
    import http.client
    import socket
    import ssl

    def prohibited(*args, **kwargs):
        raise RuntimeError('offline acceptance prohibits sockets/address lookup')

    socket.socket = prohibited
    socket.create_connection = prohibited
    socket.getaddrinfo = prohibited
    socket.gethostbyname = prohibited

    class _Blocker:
        blocked = {'torch', 'sentence_transformers', 'transformers'}

        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in self.blocked:
                raise ImportError(
                    f'offline feasibility prohibits encoding import: {fullname}')
            return None

    sys.meta_path.insert(0, _Blocker())
    try:
        from sklearn.base import BaseEstimator
        BaseEstimator.fit = prohibited
    except Exception:
        pass


_offline_guard()
from reading_priority.abstract_enrichment.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
