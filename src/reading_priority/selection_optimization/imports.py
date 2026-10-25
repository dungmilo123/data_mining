"""Read-only imports; original cache roots are never opened for publication."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..data import ROOT, sha256
from ..models import Prediction, prediction_from_payload
from ..semantic import SupervisedCache, prediction_identity
from ..semantic_models import bundle_predictions, validate_bundle
from ..splits import fingerprint
from .config import MODEL, SelectionError
from .io import read_json
from .references import ACCEPTED_FILES, INCUMBENT_RUN, check_hash


def validate_component(prediction, partition, labels, head, semantic_config):
    info = prediction.info
    boundary = fingerprint({'train_ids': tuple(partition['train_ids']),
                            'labels': [labels[i] for i in partition['train_ids']]})
    if (tuple(prediction.ids) != tuple(partition['validation_ids'])
            or info.get('training_ids') != list(partition['train_ids'])
            or info.get('training_fingerprint') != boundary
            or info.get('head') != head or info.get('representation') != 'bge'):
        raise SelectionError('imported ordered IDs/labels/head boundary mismatch')
    if head == 'kernel-ridge':
        if (info.get('parameters') != {'alpha': 1, 'gamma': 2}
                or info.get('settings') != semantic_config['estimators']['kernel-ridge']
                or info.get('target') != MODEL['gain']['target']
                or prediction.expected_gain is None or prediction.p_positive is not None):
            raise SelectionError('imported gain tuple/settings/target mismatch')
    elif head == 'inclusion':
        settings = dict(semantic_config['estimators']['inclusion'])
        settings.pop('C')
        if (info.get('settings') != settings or prediction.p_positive is None
                or prediction.expected_gain is not None
                or info.get('hyperparameter') != 1.0 or info.get('C') != 1.0
                or info.get('target') != '1[Label>1]'
                or info.get('estimator') != 'LogisticRegression'):
            raise SelectionError('imported inclusion C/settings mismatch')
    else:
        raise SelectionError('only the frozen BGE gain/inclusion heads can be imported')
    return prediction


class ReadOnlyComponents(SupervisedCache):
    def __init__(self, directory, expected_identity):
        self.directory = Path(directory)
        self.root = self.directory / 'identity.json'
        if read_json(self.root) != expected_identity:
            raise SelectionError('original supervised root identity drift')
        if fingerprint(expected_identity['embedding_payload']) != expected_identity['embedding_identity']:
            raise SelectionError('original vector payload identity drift')
        self.identity = deepcopy(expected_identity)
        self.loaded = self.saved = 0
        self.protected = ()

    def save(self, *args, **kwargs):
        raise SelectionError('accepted cache is read-only')

    def freeze_choices(self, *args, **kwargs):
        raise SelectionError('accepted cache is read-only')

    def import_component(self, partition, labels, head, parameters, semantic_config):
        result = self.load(partition, 'bge', head, parameters, labels)
        if result is None:
            return None, None
        validate_component(result, partition, labels, head, semantic_config)
        path, material = self._unit(partition, 'bge', head, parameters, labels)
        return result, {'source': 'Change03-schema2', 'path': str(path.relative_to(ROOT)),
                        'sha256': sha256(path), 'root_sha256': sha256(self.root),
                        'root_identity': fingerprint(self.identity),
                        'original_provenance': deepcopy(self.identity),
                        'material_sha256': fingerprint(material),
                        'payload_sha256': fingerprint(result.payload()),
                        'head': head, 'parameters': parameters}


def original_components(accepted):
    references = read_json(ROOT / 'artifacts/change03/cache-v2/references.json')
    expected = prediction_identity(accepted['semantic_config'],
                                   accepted['semantic_config_checksum'], references,
                                   accepted['embedding_store'])
    return ReadOnlyComponents(ROOT / 'artifacts/change03/cache-v2/predictions', expected)


def import_outer(accepted, partition, labels):
    path = INCUMBENT_RUN / 'development/results.json'
    check_hash(path, ACCEPTED_FILES['development/results.json'])
    document = read_json(path)
    rows = document['candidates']['semantic-krr-bge']
    row = next((r for r in rows if r['outer_id'] == partition['id']), None)
    if row is None:
        return None, None
    if (row['n_training'] != len(partition['train_ids'])
            or row['n_validation'] != len(partition['validation_ids'])):
        raise SelectionError('Change 07 outer training/prediction count mismatch')
    info = row['info']
    if info.get('reused') == 'accepted-cache-v2-predictions':
        old = next(r for r in accepted['semantic']['outer_results']
                   if r['outer_id'] == partition['id'])
        old_bundle = prediction_from_payload(old['predictions'])
        validate_bundle(old_bundle)
        gain_info, inclusion_info = old_bundle.info['gain'], old_bundle.info['inclusion']
        if row['utilities'] != old_bundle.utilities():
            raise SelectionError('Change 07 reused outer utilities differ from original component provenance')
    else:
        gain_info, inclusion_info = info['gain'], info['inclusion']
    ids = tuple(partition['validation_ids'])
    utilities = row['utilities']
    if any(set(utilities[name]) != set(ids) for name in ('expected_gain', 'p_positive')):
        raise SelectionError('Change 07 outer utilities have wrong ID boundary')
    gain = Prediction(ids, expected_gain=tuple(utilities['expected_gain'][i] for i in ids), info=gain_info)
    inclusion = Prediction(ids, p_positive=tuple(utilities['p_positive'][i] for i in ids), info=inclusion_info)
    for value, head in ((gain, 'kernel-ridge'), (inclusion, 'inclusion')):
        validate_component(value, partition, labels, head, accepted['semantic_config'])
    bundle = bundle_predictions(gain, inclusion)
    return bundle, {'source': 'Change07-fixed-outer', 'path': str(path.relative_to(ROOT)),
                    'sha256': sha256(path), 'outer_id': partition['id'],
                    'original_info': deepcopy(info),
                    'gain_provenance': deepcopy(gain_info),
                    'inclusion_provenance': deepcopy(inclusion_info),
                    'payload_sha256': fingerprint(bundle.payload())}
