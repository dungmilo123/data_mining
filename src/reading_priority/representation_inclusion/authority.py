"""Audit existing permissions without interpreting them as encoder authority."""
from ..data import ROOT, sha256
from .config import read_json
from .protocol import seal


def authority_finding():
    paths = ('artifacts/change07/main-v3/submission/configuration.json',
             'experiments/inclusion.json', 'experiments/inclusion-authorized.json')
    records = []
    for name in paths:
        document = read_json(ROOT / name)
        records.append({'path': name, 'sha256': sha256(ROOT / name),
                        'scope': ('unchanged-audited-predictive-tuple' if name == paths[0]
                                  else document['authorization']['scope']),
                        'authorization': document.get('authorization'),
                        'permits_encoder_replacement': False})
    return seal({'schema_version': 1, 'changed_representation_authorized': False,
                 'evidence': records,
                 'reason': 'No matching explicit Change 10 representation authorization; '
                           'the existing audit, policy-only and RBF-SVM permissions do not transfer.',
                 'permitted_phase': 'development', 'new_final_evaluations': 0})
