"""Independent on-disk serialization/selection validator, plus refusal checks."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

from ..data import ROOT, sha256
from ..splits import fingerprint
from .config import RepresentationError, read_json
from .protocol import seal, verify_seal
from .selection import publish_equal


def independent_validation(path, ids, gain, probability, provenance, expected_binding, *, expected_sha256=None):
    ids = tuple(ids)
    if (len(ids) != 596 or len(set(ids)) != 596 or set(gain) != set(ids) or set(probability) != set(ids)
            or any(not isinstance(i, str) or not i for i in ids)):
        raise RepresentationError('validator requires exactly 596 unique expected string IDs and aligned utilities')
    for identity in ids:
        if not math.isfinite(gain[identity]) or not math.isfinite(probability[identity]) or not 0 <= probability[identity] <= 1:
            raise RepresentationError('validator received invalid utilities')
    verify_seal(provenance)
    if provenance.get('binding') != expected_binding:
        raise RepresentationError('submission provenance/authorization/model binding mismatch')
    payload = Path(path).read_bytes()
    try:
        rows = list(csv.reader(io.StringIO(payload.decode('utf-8'), newline='')))
    except (UnicodeError, csv.Error) as exc:
        raise RepresentationError('invalid CSV bytes') from exc
    if not rows or rows[0] != ['id', 'priority'] or len(rows) != 597 or any(len(r) != 2 for r in rows[1:]):
        raise RepresentationError('submission header/row count/width mismatch')
    values = {}
    for identity, token in rows[1:]:
        if identity in values or identity not in set(ids) or re.fullmatch(r'0|[1-9][0-9]*', token) is None:
            raise RepresentationError('duplicate/unknown IDs or noncanonical nonnegative integer priority')
        values[identity] = int(token)
    if set(values) != set(ids):
        raise RepresentationError('submission ID coverage mismatch')
    # Independent reconstruction: no import/call of the producer's policy.
    scores = {i: .75 * min(1.0, max(0.0, float(gain[i]))) + .25 * float(probability[i]) for i in ids}
    n = (7 * len(ids) + 9) // 10
    chosen = sorted(ids, key=lambda i: (-scores[i], i))[:n]
    reading_order = sorted(chosen, key=lambda i: (-gain[i], i))
    expected = dict.fromkeys(ids, 0)
    expected.update({i: n - rank for rank, i in enumerate(reading_order)})
    canonical = ('id,priority\n' + ''.join(f'{i},{expected[i]}\n' for i in sorted(ids))).encode('utf-8')
    positive = [v for v in values.values() if v > 0]
    digest = hashlib.sha256(payload).hexdigest()
    if (values != expected or payload != canonical or len(positive) != 418
            or len(set(positive)) != 418 or sum(v == 0 for v in values.values()) != 178
            or provenance.get('csv_sha256') != digest
            or expected_sha256 is not None and digest != expected_sha256):
        raise RepresentationError('CSV mask/order/count/serialization/checksum mismatch')
    return seal({'passed': True, 'rows': 596, 'selected': 418, 'zero': 178,
                 'unique_positive': 418, 'csv_sha256': digest,
                 'provenance_identity': provenance['identity'],
                 'independent_policy_reconstruction': True,
                 'canonical_lexical_integer_serialization': True})


def validate_refusal(run):
    run = Path(run)
    refusal = read_json(run / 'submission-refusal.json')
    recommendation = read_json(run / 'recommendation.json')
    for document in (refusal, recommendation):
        verify_seal(document)
    if (refusal['recommendation_identity'] != recommendation['identity']
            or refusal['full_training_label_access'] is not False or refusal['test_extraction_rows'] != 0
            or refusal['deployment_fits'] != 0 or refusal['challenger_outputs'] != 0
            or refusal['new_final_evaluations'] != 0 or (run / 'generation').exists()
            or (run / 'submissions').exists() or list(run.rglob('submission.csv'))
            or sha256(ROOT / 'artifacts/change07/main-v3/submission/submission.csv') != refusal['incumbent_csv_sha256']
            or sha256(ROOT / 'artifacts/change07/final-consumption.json') != refusal['journal_sha256']):
        raise RepresentationError('refusal consistency, zero-output, incumbent, or journal check failed')
    return seal({'passed': True, 'mode': 'refusal', 'refusal_identity': refusal['identity'],
                 'challenger_outputs': 0, 'journal_unchanged': True, 'incumbent_unchanged': True})


def expected_authorized_binding(run, predictions):
    from .cache import verify_source
    from .deployment import publication_context, validate_authorization
    from .vectors import load_vectors
    run = Path(run)
    procedure_receipt = read_json(run / 'procedure.json')
    verify_seal(procedure_receipt)
    context = publication_context(procedure_receipt['scientific_run'])
    authority = validate_authorization(read_json(run / 'authorization.json'), context)
    index = read_json(run / 'submission-vectors/index.json')
    verify_seal(index)
    material = index['material']
    if (material['phase'] != 'submission' or material['authorization_identity'] != authority['identity']
            or material['registry'] != context['procedure']['registry']
            or material['profile'] != context['procedure']['profile']
            or material['source']['identity'] != context['procedure']['deployment_source_identity']):
        raise RepresentationError('authorized submission vector/procedure/source drift')
    verify_source(material['source'])
    load_vectors(run / 'submission-vectors/index.json', material)
    saved_path = ROOT / 'artifacts/change07/main-v3/submission/predictions.json'
    saved = read_json(saved_path)
    if (predictions['gain'] != saved['utilities']['expected_gain']
            or predictions['ids'] != saved['prediction_ids']
            or material['train_ids'] != saved['training_ids']
            or material['test_ids'] != saved['prediction_ids']):
        raise RepresentationError('accepted gain/prediction population lineage drift')
    lineage = {'source': 'artifacts/change07/main-v3/submission/predictions.json',
               'sha256': sha256(saved_path), 'gain_info': saved['info']['gain'],
               'gain_payload_identity': fingerprint(predictions['gain'])}
    return {'procedure': context['procedure'], 'authorization_identity': authority['identity'],
            'vector_content_identity': index['content_identity'], 'gain_lineage': lineage,
            'training_labels_sha256': saved['info']['gain']['training_fingerprint'],
            'probability_sha256': fingerprint(predictions['probability']),
            'incumbent_csv_sha256': context['incumbent_csv_sha256']}


def main(args):
    run = Path(args.run)
    if (run / 'submission-refusal.json').exists():
        result = validate_refusal(run)
        publish_equal(run / 'submission-validation.json', result, run)
    else:
        if args.bundle:
            bundle = Path(args.bundle)
        else:
            candidates = sorted((run / 'submissions').glob('*/manifest.json'))
            if len(candidates) != 1:
                raise RepresentationError('authorized run requires exactly one versioned manifest')
            bundle = candidates[0].parent
        manifest = read_json(bundle / 'manifest.json')
        verify_seal(manifest)
        predictions = read_json(run / 'generation/predictions.json')
        verify_seal(predictions)
        provenance = read_json(bundle / 'provenance.json')
        expected_binding = expected_authorized_binding(run, predictions)
        if manifest['binding'] != expected_binding or predictions['binding'] != expected_binding:
            raise RepresentationError('written manifest/probability provenance disagrees with independently verified authority')
        result = independent_validation(bundle / 'submission.csv', predictions['ids'],
                                         predictions['gain'], predictions['probability'], provenance,
                                         expected_binding, expected_sha256=manifest['csv_sha256'])
        publish_equal(bundle / 'validation.json', result, run)
        envelope = seal({
            'schema_version': 1, 'mode': 'published', 'passed': True,
            'validation': result,
            'csv_path': str((bundle / 'submission.csv').relative_to(run)),
            'csv_sha256': manifest['csv_sha256'],
            'recommendation_identity': manifest['binding']['procedure']['recommendation_identity'],
            'authorization_identity': manifest['binding']['authorization_identity'],
            'clean_reproduction': 'pending until the independent fresh-extraction/fresh-fit replay',
            'incumbent_csv_sha256': expected_binding['incumbent_csv_sha256'],
            'new_final_evaluations': 0, 'private_performance': 'unknown'})
        publish_equal(run / 'submission-validation.json', envelope, run)
        result = envelope
    print(json.dumps(result, indent=2))
    return 0
