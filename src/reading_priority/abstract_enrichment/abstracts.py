"""Deterministic inverted-index reconstruction, quality screens and fallback.

No abstract is generated, translated or copied from a different work.  The
fallback is exactly the original title unless reconstructed content passes every
screen and is not quarantined by reuse checks.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from ..splits import normalize_title as split_normalize_title
from .config import FALLBACK_SERIALIZER, EnrichmentError
from .matching import normalize_title

_SPACE = re.compile(r'\s+')


def exact_fingerprint(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def whitespace_fingerprint(text):
    normalized = ' '.join(text.split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def token_count(text):
    return len(text.split())


def reconstruct(index, config):
    """Return exact text or an explicit unusable-content status."""
    limits = config['content']
    if index is None:
        return {'status': 'no_abstract', 'reason': 'null-inverted-index',
                'abstract_text': None, 'token_count': 0}
    if not isinstance(index, dict):
        return {'status': 'invalid_abstract', 'reason': 'index-not-object',
                'abstract_text': None, 'token_count': 0}
    if not index:
        return {'status': 'invalid_abstract', 'reason': 'empty-index',
                'abstract_text': None, 'token_count': 0}
    if len(index) > limits['max_index_tokens']:
        return {'status': 'invalid_abstract', 'reason': 'too-many-tokens',
                'abstract_text': None, 'token_count': 0}
    positions = {}
    total = 0
    for token, values in index.items():
        if not isinstance(token, str) or not token.strip():
            return {'status': 'invalid_abstract', 'reason': 'invalid-token',
                    'abstract_text': None, 'token_count': 0}
        if (not isinstance(values, list) or not values):
            return {'status': 'invalid_abstract', 'reason': 'invalid-positions',
                    'abstract_text': None, 'token_count': 0}
        total += len(values)
        if total > limits['max_index_positions']:
            return {'status': 'invalid_abstract', 'reason': 'too-many-positions',
                    'abstract_text': None, 'token_count': 0}
        for position in values:
            if isinstance(position, bool) or not isinstance(position, int):
                return {'status': 'invalid_abstract', 'reason': 'non-integer-position',
                        'abstract_text': None, 'token_count': 0}
            if position < 0:
                return {'status': 'invalid_abstract', 'reason': 'negative-position',
                        'abstract_text': None, 'token_count': 0}
            if position in positions:
                return {'status': 'invalid_abstract', 'reason': 'overlapping-position',
                        'abstract_text': None, 'token_count': 0}
            positions[position] = token
    if sorted(positions) != list(range(total)):
        reason = 'gapped-positions' if total and max(positions) >= total else 'non-contiguous'
        return {'status': 'invalid_abstract', 'reason': reason,
                'abstract_text': None, 'token_count': 0}
    text = ' '.join(positions[position] for position in range(total))
    if not text:
        return {'status': 'invalid_abstract', 'reason': 'empty-reconstruction',
                'abstract_text': None, 'token_count': 0}
    return {'status': 'reconstructed', 'reason': None,
            'abstract_text': text, 'token_count': token_count(text)}


def screen_content(paper_title, text, config):
    """Apply declared quality screens to exact reconstructed text."""
    limits = config['content']
    count = token_count(text)
    if count == 0:
        return {'content_status': 'invalid_abstract', 'reason': 'empty-text'}
    if count < limits['min_usable_tokens']:
        return {'content_status': 'too_short',
                'reason': f'fewer-than-{limits["min_usable_tokens"]}-tokens'}
    if count > limits['max_usable_tokens']:
        return {'content_status': 'too_long',
                'reason': f'more-than-{limits["max_usable_tokens"]}-tokens'}
    folded = ' '.join(text.casefold().split())
    for placeholder in limits['placeholder_patterns']:
        if folded == placeholder or folded.startswith(placeholder + ' '):
            return {'content_status': 'placeholder',
                    'reason': f'placeholder:{placeholder}'}
    if limits['reject_title_copy']:
        title = split_normalize_title(paper_title)
        candidate = split_normalize_title(text)
        if candidate == title or (candidate.startswith(title)
                                  and len(candidate) <= len(title) + 20):
            return {'content_status': 'title_copy', 'reason': 'title-only-copy'}
    return {'content_status': 'usable', 'reason': None}


def fallback_text(paper_title, usable, abstract_text):
    """Exact title-only fallback or the declared title/abstract serialization."""
    if not usable:
        return paper_title
    if abstract_text is None:
        raise EnrichmentError('usable content requires reconstructed abstract text')
    return paper_title + '\n\n' + abstract_text


def _group_diagnostics(sidecars, key):
    groups = defaultdict(list)
    for sidecar in sidecars:
        value = sidecar.get(key)
        if value:
            groups[value].append(sidecar)
    return {value: sorted(item['id'] for item in group)
            for value, group in groups.items() if len(group) > 1}


def _quarantine(sidecar, reasons, related):
    existing = sidecar.get('quarantine') or {'reasons': [], 'related_ids': []}
    sidecar['content_status'] = 'quarantined'
    sidecar['usable_abstract'] = False
    sidecar['quarantine'] = {
        'reasons': sorted(set(existing.get('reasons', [])) | set(reasons)),
        'related_ids': sorted(set(existing.get('related_ids', [])) | set(related)),
    }
    sidecar['fallback_text'] = fallback_text(
        sidecar['title'], False, sidecar['abstract_text'])


def apply_reuse_checks(sidecars, config):
    """Quarantine unresolved cross-title reuse while retaining all evidence.

    Same-title-group repetition is a diagnostic only: repeated accepted works
    are expected for some duplicate submissions and do not silently drop IDs.
    """
    by_work = defaultdict(list)
    by_text = defaultdict(list)
    by_whitespace = defaultdict(list)
    for sidecar in sidecars:
        if not sidecar.get('usable_abstract'):
            continue
        if sidecar.get('accepted_work_id'):
            by_work[sidecar['accepted_work_id']].append(sidecar)
        if sidecar.get('abstract_sha256'):
            by_text[sidecar['abstract_sha256']].append(sidecar)
        if sidecar.get('abstract_whitespace_sha256'):
            by_whitespace[sidecar['abstract_whitespace_sha256']].append(sidecar)

    for group in by_work.values():
        if len(group) < 2:
            continue
        groups = {split_normalize_title(item['title']) for item in group}
        if len(groups) > 1:
            ids = [item['id'] for item in group]
            for item in group:
                _quarantine(item, ['reused-work-cross-title'], ids)

    for group in by_text.values():
        if len(group) < 2:
            continue
        groups = {split_normalize_title(item['title']) for item in group}
        if len(groups) > 1:
            ids = [item['id'] for item in group]
            for item in group:
                _quarantine(item, ['duplicate-abstract-cross-title'], ids)

    for group in by_whitespace.values():
        if len(group) < 2:
            continue
        groups = {split_normalize_title(item['title']) for item in group}
        if len(groups) > 1:
            ids = [item['id'] for item in group]
            for item in group:
                _quarantine(item, ['whitespace-duplicate-cross-title'], ids)

    near_flagged = {}
    usable = [item for item in sidecars if item.get('usable_abstract')
              and item.get('abstract_text')]
    shingles = {item['id']: _shingles(item['abstract_text'],
                                      config['content']['near_reuse_shingle_tokens'])
                for item in usable}
    threshold = config['content']['near_reuse_jaccard']
    for index, left in enumerate(usable):
        left_shingles = shingles[left['id']]
        if len(left_shingles) < 5:
            continue
        left_group = split_normalize_title(left['title'])
        for right in usable[index + 1:]:
            if split_normalize_title(right['title']) == left_group:
                continue
            right_shingles = shingles[right['id']]
            if not right_shingles:
                continue
            overlap = len(left_shingles & right_shingles)
            union = len(left_shingles | right_shingles)
            if union and overlap / union >= threshold:
                near_flagged.setdefault(left['id'], set()).add(right['id'])
                near_flagged.setdefault(right['id'], set()).add(left['id'])
    for identity, related in near_flagged.items():
        target = next(item for item in sidecars if item['id'] == identity)
        _quarantine(target, ['near-duplicate-cross-title'], related)

    return {
        'reused_work_groups': _group_diagnostics(sidecars, 'accepted_work_id'),
        'duplicate_text_groups': _group_diagnostics(sidecars, 'abstract_sha256'),
        'near_duplicate_groups': {identity: sorted(values)
                                  for identity, values in sorted(near_flagged.items())},
    }


def _shingles(text, size):
    tokens = text.split()
    if len(tokens) < size:
        return set()
    return {tuple(tokens[index:index + size])
            for index in range(len(tokens) - size + 1)}


def build_sidecar(paper, match, content, route_records, config):
    """Assemble the stable per-paper sidecar without losing raw evidence."""
    usable = (match['match_status'] == 'confirmed'
              and content.get('content_status') == 'usable')
    raw_text = (content.get('abstract_text')
                if match['match_status'] == 'confirmed' else None)
    text = raw_text if usable else None
    sidecar = {
        'schema_version': 1,
        'id': paper['id'],
        'dataset': paper['dataset'],
        'title': paper['title'],
        'venue': paper['venue'],
        'year': paper['year'],
        'authors': paper['authors'],
        'doi': paper['doi'],
        'metadata_fingerprint': paper['metadata_fingerprint'],
        'routes': route_records,
        'accepted_work_id': match.get('accepted_work_id'),
        'match_status': match['match_status'],
        'confidence_class': match.get('confidence_class'),
        'match_failure_reason': match.get('failure_reason'),
        'match_evidence': match.get('evidence'),
        'candidates': match.get('candidates', []),
        'competing_work_ids': match.get('competing_work_ids', []),
        'conflicts': match.get('conflicts', {}),
        'content_status': content.get('content_status', 'not_attempted'),
        'content_failure_reason': content.get('reason'),
        'usable_abstract': usable,
        'abstract_text': text,
        'abstract_sha256': exact_fingerprint(text) if text is not None else None,
        'abstract_whitespace_sha256': (whitespace_fingerprint(text)
                                       if text is not None else None),
        'abstract_token_count': token_count(text) if text is not None else 0,
        'raw_abstract_text': raw_text,
        'raw_abstract_sha256': (exact_fingerprint(raw_text)
                                if raw_text is not None else None),
        'raw_abstract_token_count': (token_count(raw_text)
                                     if raw_text is not None else 0),
        'raw_content_status': content.get('content_status'),
        'fallback_serializer': FALLBACK_SERIALIZER,
        'fallback_text': fallback_text(paper['title'], usable, text),
        'quarantine': None,
        'acquisition': {
            'source': 'openalex',
            'retrieved_utc': max((record.get('retrieved_utc') or ''
                                  for record in route_records), default=None) or None,
        },
    }
    return sidecar
