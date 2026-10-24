"""Self-contained Change 05 abstract-enrichment feasibility package.

The package acquires public OpenAlex metadata for the validated training and
formatted-test papers, freezes a portable content-addressed snapshot, and emits
label-protected coverage/bias/feasibility evidence.  It never fits a model,
extracts an embedding, predicts a priority or touches a hidden label.
"""
from .config import EnrichmentError

__all__ = ['EnrichmentError']
