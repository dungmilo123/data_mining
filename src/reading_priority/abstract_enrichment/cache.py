"""Resumable acquisition cache, immutable response units and frozen snapshots.

Completed response units are verified before reuse.  Progress is reconstructible
from receipts plus units, failed attempts never replace a success, and snapshots
bind exact response/content bytes into separate provenance and feature identities.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

from ..splits import fingerprint
from .abstracts import (build_sidecar, exact_fingerprint, reconstruct,
                        apply_reuse_checks, screen_content, whitespace_fingerprint)
from .config import (CONTENT_VERSION, FALLBACK_SERIALIZER, MATCH_POLICY,
                     FEATURE_IDENTITY_VERSION, SNAPSHOT_IDENTITY_VERSION,
                     EnrichmentError, policy_fingerprints)
from .io import (atomic_write, check_destination, read_json, write_json,
                 write_jsonl, write_markdown)
from .matching import candidate_from_work, evaluate_candidates
from .sources import TransportError, extract_works


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'),
                      allow_nan=False)


def identity(domain, value):
    digest = hashlib.sha256()
    digest.update(domain.encode('utf-8'))
    digest.update(b'\0')
    digest.update(canonical(value).encode('utf-8'))
    return digest.hexdigest()


def _stamp(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return str(value)


def cache_identity(config, references, adapter):
    return {
        'schema_version': 1,
        'kind': 'abstract-enrichment acquisition identity',
        'adapter': adapter.identity(),
        'config_sha256': references['config_sha256'],
        'lock_sha256': references.get('lock_sha256'),
        'references_sha256': references.get('references_sha256') or fingerprint(
            {key: value for key, value in references.items()
             if key != 'references_sha256'}),
        'manifest_fingerprint': references['manifest']['metadata_fingerprint'],
        'query_plan_fingerprint': fingerprint(references['acquisition_plan']),
        'policy_fingerprints': references['policy_fingerprints'],
        'source_provider': config['source']['provider'],
    }


def identity_sha(identity_value):
    return fingerprint(identity_value)


def unit_checksum(unit):
    payload = {key: value for key, value in unit.items() if key != 'checksum'}
    return fingerprint(payload)


def verify_response_unit(unit, identity_value):
    if not isinstance(unit, dict):
        raise EnrichmentError('response unit is not an object')
    if unit.get('kind') != 'openalex-response-unit' or unit.get('schema_version') != 1:
        raise EnrichmentError('response unit schema is incompatible')
    if unit.get('checksum') != unit_checksum(unit):
        raise EnrichmentError(f'corrupt published response unit: {unit.get("query_key")}')
    body = unit.get('body_text')
    if not isinstance(body, str):
        raise EnrichmentError('response unit body is not text')
    if hashlib.sha256(body.encode('utf-8')).hexdigest() != unit.get('body_sha256'):
        raise EnrichmentError(f'response body checksum drift: {unit.get("query_key")}')
    if unit.get('identity_sha256') != identity_sha(identity_value):
        raise EnrichmentError(f'incompatible response unit identity: {unit.get("query_key")}')
    if unit.get('status') not in (200, 404):
        raise EnrichmentError(f'published response unit has invalid status: {unit.get("status")}')
    if not isinstance(unit.get('retrieved_utc'), str):
        raise EnrichmentError('response unit has no acquisition timestamp')
    return unit


class _StaticAdapter:
    """Read-only adapter used by offline freeze/replay commands."""

    def __init__(self, access_mode='anonymous'):
        self.access_mode = access_mode
        self.clock = time.monotonic
        self.sleeper = time.sleep
        self.utcnow = lambda: datetime.now(timezone.utc)
        self._last_request_at = None

    def sanitize(self, value):
        return value


class AcquisitionCache:
    def __init__(self, config, references, directory, adapter, protected=(),
                 fresh=False, identity_value=None):
        self.config = config
        self.references = references
        self.directory = check_destination(directory, config, protected)
        self.adapter = adapter
        self.protected = tuple(protected)
        if identity_value is None:
            self.identity = cache_identity(config, references, adapter)
        else:
            self.identity = identity_value
        self.identity_sha = identity_sha(self.identity)
        self.root = self.directory / 'identity.json'
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.root.exists():
            existing = read_json(self.root)
            if existing != self.identity:
                raise EnrichmentError(
                    'acquisition identity drift; use a new namespace rather than '
                    'overwriting prior complete responses')
            if fresh and any((self.directory / 'responses').glob('*.json')):
                raise EnrichmentError('--fresh requires a new acquisition destination')
        else:
            if (self.directory / 'responses').exists() and any(
                    (self.directory / 'responses').glob('*.json')):
                raise EnrichmentError('partial acquisition has no identity')
            write_json(self.root, self.identity, config, protected)
        self.units, self.receipts = self.reconstruct()

    def unit_path(self, key):
        return self.directory / 'responses' / f'{key}.json'

    def receipt_path(self, sequence):
        return self.directory / 'journal' / f'{sequence:06d}.json'

    def state_path(self):
        return self.directory / 'state.json'

    def load_units(self):
        units = {}
        directory = self.directory / 'responses'
        if not directory.exists():
            return units
        for path in sorted(directory.glob('*.json')):
            unit = read_json(path)
            verify_response_unit(unit, self.identity)
            key = unit['query_key']
            if path.name != f'{key}.json':
                raise EnrichmentError(f'response unit filename/key mismatch: {path}')
            if key in units:
                raise EnrichmentError(f'duplicate response unit for {key}')
            units[key] = unit
        return units

    def load_receipts(self):
        receipts = []
        directory = self.directory / 'journal'
        if not directory.exists():
            return receipts
        for path in sorted(directory.glob('*.json')):
            receipt = read_json(path)
            payload = {key: value for key, value in receipt.items() if key != 'checksum'}
            if receipt.get('checksum') != fingerprint(payload):
                raise EnrichmentError(f'corrupt request receipt: {path}')
            if receipt.get('identity_sha256') != self.identity_sha:
                raise EnrichmentError(f'incompatible request receipt identity: {path}')
            receipts.append(receipt)
        return receipts

    def reconstruct(self):
        units = self.load_units()
        receipts = self.load_receipts()
        self.units, self.receipts = units, receipts
        for receipt in receipts:
            unit_sha = receipt.get('unit_sha256')
            if unit_sha is not None:
                unit = units.get(receipt['query_key'])
                if unit is None or unit_checksum(unit) != unit_sha:
                    raise EnrichmentError(
                        f'receipt references a missing/corrupt published unit: '
                        f'{receipt["query_key"]}')
        self._reset_counters()
        return units, receipts

    def _reset_counters(self):
        self._attempts_total = 0
        self._attempts_by_query = {}
        self._status_counts = {}
        self._daily = {}
        self._total_cost = 0.0
        self._nonretryable = set()
        self._paused = None
        self._source_remaining_usd = None
        self._source_reset_seconds = None
        self._source_probed = False
        for receipt in self.receipts:
            self._apply_receipt(receipt)

    def _apply_receipt(self, receipt):
        key = receipt['query_key']
        self._attempts_total += 1
        self._attempts_by_query[key] = self._attempts_by_query.get(key, 0) + 1
        status = str(receipt.get('status') if receipt.get('status') is not None
                     else receipt.get('outcome'))
        self._status_counts[status] = self._status_counts.get(status, 0) + 1
        day = receipt.get('timestamp_utc', '')[:10]
        bucket = self._daily.setdefault(day, {'cost_usd': 0.0, 'attempts': 0})
        bucket['attempts'] += 1
        cost = float(receipt.get('cost_usd') or 0.0)
        bucket['cost_usd'] = round(bucket['cost_usd'] + cost, 12)
        self._total_cost += cost
        if receipt.get('outcome') == 'nonretryable-failure':
            self._nonretryable.add(key)
        if receipt.get('outcome') == 'budget-pause':
            self._paused = receipt
        if receipt.get('outcome') in ('budget-probe', 'budget-probe-failure'):
            self._source_probed = True
        if receipt.get('remaining_usd') is not None:
            self._source_remaining_usd = float(receipt['remaining_usd'])
        if receipt.get('reset_seconds') is not None:
            self._source_reset_seconds = float(receipt['reset_seconds'])

    def attempt_count(self, key):
        return self._attempts_by_query.get(key, 0)

    def failed_nonretryable(self, key):
        return key in self._nonretryable

    def source_remaining_usd(self):
        return self._source_remaining_usd

    def source_reset_seconds(self):
        return self._source_reset_seconds

    def source_probed(self):
        return self._source_probed

    def state(self):
        return {
            'schema_version': 1,
            'kind': 'abstract-enrichment acquisition state',
            'identity_sha256': self.identity_sha,
            'access_mode': self.adapter.access_mode,
            'responses': len(self.units),
            'receipts': len(self.receipts),
            'attempts_total': self._attempts_total,
            'attempts_by_status': dict(sorted(self._status_counts.items())),
            'daily': dict(sorted(self._daily.items())),
            'total_cost_usd': round(self._total_cost, 12),
            'source_remaining_usd': self._source_remaining_usd,
            'source_reset_seconds': self._source_reset_seconds,
            'paused_reason': (self._paused.get('error')
                              if self._paused else None),
            'paused_utc': (self._paused.get('timestamp_utc')
                           if self._paused else None),
        }

    def write_state(self):
        state = self.state()
        write_json(self.state_path(), state, self.config, self.protected)
        return state

    def _next_sequence(self):
        return (max((receipt['sequence'] for receipt in self.receipts), default=-1) + 1)

    def record_attempt(self, query, attempt, status, outcome, data=None,
                       error=None, cost=None, cost_source=None):
        sequence = self._next_sequence()
        receipt = {
            'schema_version': 1,
            'kind': 'request-receipt',
            'sequence': sequence,
            'query_key': query['query_key'],
            'route': query['route'],
            'url': query['url'],
            'attempt': attempt,
            'status': status,
            'outcome': outcome,
            'timestamp_utc': _stamp(self.adapter.utcnow()),
            'access_mode': self.adapter.access_mode,
            'identity_sha256': self.identity_sha,
            'retry_after': None if data is None else data.retry_after,
            'remaining_usd': None if data is None else data.remaining_usd,
            'reset_seconds': None if data is None else data.reset_seconds,
            'cost_usd': (data.cost_usd if data is not None and cost is None else cost) or 0.0,
            'cost_source': (data.cost_source if data is not None
                            and cost_source is None else cost_source),
            'error': self.adapter.sanitize(error) if error else None,
            'unit_sha256': None,
            'response_bytes': None if data is None else len(data.body_text.encode('utf-8')),
        }
        receipt['checksum'] = fingerprint(receipt)
        write_json(self.receipt_path(sequence),
                   receipt, self.config, self.protected)
        self.receipts.append(receipt)
        self._apply_receipt(receipt)
        return receipt

    def publish_unit(self, query, response, attempt):
        body = response.body_text
        payload = response.payload
        truncated = False
        count = None
        if response.status == 200:
            if not isinstance(payload, dict):
                raise EnrichmentError('successful response is not a JSON object')
            if query['route'] == 'doi':
                if not payload.get('id'):
                    raise EnrichmentError('DOI singleton response has no work ID')
                count = 1
            else:
                results = payload.get('results')
                if not isinstance(results, list):
                    raise EnrichmentError('successful response has no results list')
                count = (payload.get('meta') or {}).get('count') if isinstance(
                    payload.get('meta'), dict) else None
                per_page = (payload.get('meta') or {}).get('per_page') if isinstance(
                    payload.get('meta'), dict) else None
                truncated = (isinstance(count, int) and isinstance(per_page, int)
                             and count > per_page)
        unit = {
            'schema_version': 1,
            'kind': 'openalex-response-unit',
            'query_key': query['query_key'],
            'query': {'url': query['url'], 'semantic': query['semantic'],
                      'route': query['route'], 'route_index': query['route_index']},
            'status': response.status,
            'headers': response.headers,
            'body_text': body,
            'body_sha256': response.body_sha256,
            'source_body_sha256': response.source_body_sha256,
            'redacted': response.redacted,
            'meta': response.meta,
            'count': count,
            'truncated': truncated,
            'retrieved_utc': _stamp(self.adapter.utcnow()),
            'attempts': attempt,
            'cost_usd': response.cost_usd,
            'cost_source': response.cost_source,
            'access_mode': self.adapter.access_mode,
            'identity_sha256': self.identity_sha,
        }
        unit['checksum'] = unit_checksum(unit)
        verify_response_unit(unit, self.identity)
        path = self.unit_path(query['query_key'])
        write_json(path, unit, self.config, self.protected)
        self.units[query['query_key']] = unit
        return unit


def _daily_cost(state):
    today = datetime.now(timezone.utc).date().isoformat()
    return float(state.get('daily', {}).get(today, {}).get('cost_usd', 0.0))


def _attempt_count(cache, key):
    return cache.attempt_count(key)


def _failed_nonretryable(cache, key):
    return cache.failed_nonretryable(key)


def _query_state(plan, units, receipts, key, max_attempts):
    if key in units:
        return 'complete', units[key]
    count = sum(receipt['query_key'] == key for receipt in receipts)
    if count >= max_attempts:
        return 'failed', None
    if any(receipt['query_key'] == key
           and receipt['outcome'] == 'nonretryable-failure' for receipt in receipts):
        return 'failed', None
    return 'pending', None


def _unit_payload(unit):
    if unit['status'] == 404:
        return []
    try:
        payload = json.loads(unit['body_text'])
    except json.JSONDecodeError as exc:
        raise EnrichmentError(
            f'published unit body is not JSON: {unit.get("query_key")}: {exc}') from exc
    if unit.get('query', {}).get('route') == 'doi':
        if not isinstance(payload, dict) or not payload.get('id'):
            raise EnrichmentError('published DOI unit has no work object')
        return [payload]
    results = payload.get('results')
    if not isinstance(results, list):
        raise EnrichmentError('published unit has no results list')
    return results


def route_records_for_paper(paper_plan, units, receipts, config,
                            route_status=None):
    records = []
    candidates = []
    evidence = []
    overrides = {item['route']: item['status']
                 for item in (route_status or {}).get(paper_plan['id'], [])}
    for route in paper_plan['routes']:
        base = {'route': route['route'], 'route_index': route['route_index']}
        if route['route'] == 'doi' and not route.get('doi_valid'):
            base.update({'status': 'invalid-doi',
                         'doi_invalid_reason': route.get('doi_invalid_reason')})
            records.append(base)
            continue
        key = route.get('query_key')
        if key is None:
            base['status'] = 'not-attempted'
            records.append(base)
            continue
        unit = units.get(key)
        base['query_key'] = key
        if unit is None:
            state, _ = _query_state(
                None, units, receipts, key,
                config['budgets']['max_attempts_per_query'])
            base['status'] = 'failed' if state == 'failed' else 'not-attempted'
            if overrides.get(route['route']) in ('failed', 'not-attempted'):
                base['status'] = overrides[route['route']]
            records.append(base)
            evidence.append({'route': route['route'], 'status': base['status'],
                             'truncated': False, 'count': 0})
            continue
        works = _unit_payload(unit)
        base.update({
            'status': 'ok' if unit['status'] == 200 else 'not-found',
            'unit_sha256': unit.get('checksum'),
            'body_sha256': unit.get('body_sha256'),
            'retrieved_utc': unit.get('retrieved_utc'),
            'count': unit.get('count'),
            'truncated': unit.get('truncated', False),
            'source_work_ids': [candidate_from_work(work).get('work_id')
                                for work in works],
        })
        records.append(base)
        evidence.append({'route': route['route'], 'status': base['status'],
                         'truncated': bool(unit.get('truncated')),
                         'count': unit.get('count')})
        for work in works:
            candidate = candidate_from_work(work)
            candidate['routes'] = [route['route']]
            candidates.append(candidate)
    return records, candidates, evidence


def paper_decision(paper, paper_plan, units, receipts, config,
                   route_status=None):
    records, candidates, evidence = route_records_for_paper(
        paper_plan, units, receipts, config, route_status)
    decision = evaluate_candidates(paper, candidates, evidence, config)
    attempted = {record['status'] for record in records}
    unresolved = any(record['status'] == 'not-attempted' for record in records)
    failed = any(record['status'] == 'failed' for record in records)
    if decision['match_status'] == 'confirmed':
        return decision, records, False
    if unresolved:
        decision = {**decision, 'match_status': 'deferred',
                    'failure_reason': 'acquisition-not-complete'}
    elif failed and decision['match_status'] in ('no-match', 'candidate-only'):
        decision = {**decision, 'match_status': 'failed',
                    'failure_reason': 'required-query-failed'}
    return decision, records, not unresolved


def adopt_verified_units(config, references, old_cache_dir, new_cache_dir,
                        adapter, protected=(), allow_partial_plan=False):
    """Seed a new cache with verified old units whose logical queries are unchanged.

    Response bodies, headers, acquisition timestamps and source work evidence are
    copied byte-for-byte.  The new envelope is re-attested under the new cache
    identity and records the old identity/checksum.  Old receipts are not copied
    into the active budget ledger; their provenance is summarized and the
    original cache remains untouched.
    """
    old_dir = Path(old_cache_dir)
    old_identity_path = old_dir / 'identity.json'
    if not old_identity_path.is_file():
        raise EnrichmentError('adoption source has no identity')
    old_identity = read_json(old_identity_path)
    old_identity_sha = identity_sha(old_identity)
    old_units = {}
    old_journal = []
    for path in sorted((old_dir / 'responses').glob('*.json')):
        unit = read_json(path)
        verify_response_unit(unit, old_identity)
        if path.name != f'{unit["query_key"]}.json':
            raise EnrichmentError(f'adoption source filename/key mismatch: {path}')
        old_units[unit['query_key']] = unit
    for path in sorted((old_dir / 'journal').glob('*.json')):
        receipt = read_json(path)
        payload = {key: value for key, value in receipt.items() if key != 'checksum'}
        if receipt.get('checksum') != fingerprint(payload):
            raise EnrichmentError(f'corrupt adoption-source receipt: {path}')
        old_journal.append({'path': str(path.resolve()),
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                            'receipt': receipt})
    plan = _route_plan_for_acquisition(references, allow_partial_plan)
    new_cache = AcquisitionCache(config, references, new_cache_dir, adapter,
                                 protected=protected, fresh=True)
    if new_cache.units or new_cache.receipts:
        raise EnrichmentError('adoption requires an empty destination cache')
    if old_identity['adapter']['access_mode'] != new_cache.identity['adapter'][
            'access_mode']:
        raise EnrichmentError('adoption access-mode mismatch')
    adopted, skipped = [], []
    for key in sorted(old_units):
        unit = old_units[key]
        query = plan['queries'].get(key)
        if query is None or query['url'] != unit['query']['url']:
            skipped.append(key)
            continue
        forwarded = deepcopy(unit)
        forwarded['identity_sha256'] = new_cache.identity_sha
        forwarded['adoption'] = {
            'adopted_utc': _stamp(adapter.utcnow()),
            'from_cache': str(old_dir.resolve()),
            'from_identity_sha256': old_identity_sha,
            'from_query_key': key,
            'from_checksum': unit['checksum'],
            'query_key_unchanged': True,
        }
        forwarded['checksum'] = unit_checksum(forwarded)
        verify_response_unit(forwarded, new_cache.identity)
        write_json(new_cache.unit_path(key), forwarded, config, protected)
        adopted.append({'query_key': key,
                        'old_checksum': unit['checksum'],
                        'new_checksum': forwarded['checksum'],
                        'retrieved_utc': unit['retrieved_utc'],
                        'status': unit['status']})
    failed_receipts = [item for item in old_journal
                       if item['receipt'].get('status') == 400]
    document = {
        'schema_version': 1,
        'kind': 'abstract-enrichment cache adoption provenance',
        'adopted_utc': _stamp(adapter.utcnow()),
        'old_cache': str(old_dir.resolve()),
        'old_identity_sha256': old_identity_sha,
        'old_identity': old_identity,
        'new_identity_sha256': new_cache.identity_sha,
        'old_units': len(old_units),
        'adopted_units': adopted,
        'skipped_query_keys': skipped,
        'old_receipts': len(old_journal),
        'old_receipts_fingerprint': fingerprint([
            {'path': item['path'], 'sha256': item['sha256']}
            for item in old_journal]),
        'old_failed_receipts': [item['receipt'] for item in failed_receipts],
        'note': ('Old receipts are historical provenance only. The new cache '
                 'starts a fresh active budget ledger; the source-reported '
                 'remaining allowance is authoritative.'),
    }
    write_json(new_cache.directory / 'historical-adoption.json', document,
               config, protected)
    reloaded = AcquisitionCache(config, references, new_cache_dir, adapter,
                                protected=protected)
    return {
        'schema_version': 1,
        'kind': 'abstract-enrichment adoption receipt',
        'old_cache': str(old_dir.resolve()),
        'old_identity_sha256': old_identity_sha,
        'new_identity_sha256': reloaded.identity_sha,
        'old_units': len(old_units),
        'adopted_units': len(adopted),
        'skipped_query_keys': skipped,
        'old_receipts': len(old_journal),
        'old_failed_receipts': len(failed_receipts),
        'historical_adoption_path': str(
            (new_cache.directory / 'historical-adoption.json').resolve()),
    }


def _route_plan_for_acquisition(references, allow_partial=False):
    plan = references.get('acquisition_plan')
    if not isinstance(plan, dict):
        raise EnrichmentError('references has no label-free acquisition plan')
    if not allow_partial and plan.get('counts', {}).get('papers') != 3090:
        raise EnrichmentError('acquisition plan must contain 3,090 papers')
    return plan


def acquire(config, references, cache_dir, adapter, fresh=False, progress=None,
            allow_partial_plan=False, priority_keys=()):
    plan = _route_plan_for_acquisition(references, allow_partial_plan)
    cache = AcquisitionCache(config, references, cache_dir, adapter,
                             fresh=fresh)
    priority = set(priority_keys)
    protected = (cache.directory,)
    budgets = config['budgets']
    allowance = config['source']['access']['daily_allowance_usd'][
        adapter.access_mode]
    ceiling = min(float(budgets['daily_cost_ceiling_usd'][adapter.access_mode]),
                  float(allowance))
    start = adapter.clock()
    paused_reason = None
    requests_made = 0
    for depth in range(config['matching']['max_routes']):
        pending = []
        for paper_id in plan['ordered_ids'] if 'ordered_ids' in plan else sorted(
                plan['papers']):
            paper_plan = plan['papers'][paper_id]
            if depth >= len(paper_plan['routes']):
                continue
            route = paper_plan['routes'][depth]
            if route.get('query_key') is None:
                continue
            decision, _, _ = paper_decision(
                _paper_from_plan(paper_plan, references), paper_plan,
                cache.units, cache.receipts, config)
            if decision['match_status'] == 'confirmed':
                continue
            key = route['query_key']
            if key in cache.units:
                continue
            if _failed_nonretryable(cache, key):
                continue
            if _attempt_count(cache, key) >= budgets['max_attempts_per_query']:
                continue
            pending.append(key)
        if (pending and cache.source_remaining_usd() is None
                and not cache.source_probed()
                and any(_estimated_cost(plan['queries'][key], config) > 0
                        for key in pending)):
            probe = probe_source_budget(cache, plan, config, adapter, start)
            if probe.get('paused_reason'):
                paused_reason = probe['paused_reason']
        for key in sorted(set(pending), key=lambda item: (item not in priority, item)):
            if paused_reason is not None:
                break
            query = plan['queries'][key]
            state = cache.state()
            elapsed = adapter.clock() - start
            if elapsed >= budgets['active_invocation_seconds']:
                paused_reason = 'active-invocation-budget-exhausted'
                break
            if len(cache.receipts) >= budgets['max_http_attempts_total']:
                paused_reason = 'total-attempt-budget-exhausted'
                break
            estimated = _estimated_cost(query, config)
            if _daily_cost(state) + estimated > ceiling:
                paused_reason = 'daily-cost-budget-exhausted'
                break
            remaining = cache.source_remaining_usd()
            if (estimated > 0 and remaining is not None
                    and estimated > remaining + 1e-12):
                paused_reason = 'source-daily-allowance-exhausted'
                cache.record_attempt(query, 0, None, 'budget-pause',
                                     error=paused_reason, cost=0.0,
                                     cost_source='none')
                break
            if progress is not None and requests_made % 100 == 0:
                progress(f'acquire: depth={depth} queries={len(set(pending))} '
                         f'units={len(cache.units)} receipts={len(cache.receipts)}')
            outcome, reason = _execute_query(cache, query, config, adapter,
                                              start, ceiling)
            requests_made += 1
            if outcome == 'pause':
                if reason in ('active-invocation-budget-exhausted',
                              'total-attempt-budget-exhausted',
                              'daily-cost-budget-exhausted',
                              'source-daily-allowance-exhausted'):
                    cache.record_attempt(query, 0, None, 'budget-pause',
                                         error=reason, cost=0.0,
                                         cost_source='none')
                paused_reason = reason
                break
            cache.write_state()
    state = cache.write_state()
    result = {
        'schema_version': 1,
        'kind': 'abstract-enrichment acquisition receipt',
        'identity_sha256': cache.identity_sha,
        'access_mode': adapter.access_mode,
        'cache': str(cache.directory),
        'responses': len(cache.units),
        'receipts': len(cache.receipts),
        'attempts_by_status': state['attempts_by_status'],
        'daily': state['daily'],
        'total_cost_usd': state['total_cost_usd'],
        'paused_reason': paused_reason or state.get('paused_reason'),
        'runtime_seconds': round(adapter.clock() - start, 6),
        'requests_made_this_invocation': requests_made,
        'identity': cache.identity,
    }
    return result


def probe_source_budget(cache, plan, config, adapter, start):
    """One free singleton request to observe the source's remaining allowance."""
    query = next((query for query in plan['queries'].values()
                  if query['route'] == 'doi'), None)
    if query is None:
        return {'probed': False, 'reason': 'no-free-doi-query'}
    elapsed = adapter.clock() - start
    if elapsed >= config['budgets']['active_invocation_seconds']:
        return {'probed': False, 'paused_reason': 'active-invocation-budget-exhausted'}
    cache._source_probed = True
    _rate_limit(cache, adapter, config)
    try:
        data = adapter.fetch(query)
    except TransportError as exc:
        cache.record_attempt(query, 0, None, 'budget-probe-failure',
                             error=str(exc), cost=0.0, cost_source='none')
        cache.write_state()
        return {'probed': False, 'reason': 'transport-failure',
                'error': str(exc)}
    receipt = cache.record_attempt(query, 0, data.status, 'budget-probe',
                                   data=data, cost=0.0, cost_source='none')
    cache.write_state()
    paused = None
    if data.status in config['budgets']['nonretryable_auth_statuses']:
        paused = f'access-denied:{data.status}'
    elif data.retry_after is not None and data.retry_after > config['budgets'][
            'max_backoff_seconds']:
        paused = 'retry-after-exceeds-ordinary-delay'
    elif data.status == 429 and data.remaining_usd is not None and data.remaining_usd <= 0:
        paused = 'source-daily-allowance-exhausted'
    return {'probed': True, 'status': data.status,
            'remaining_usd': data.remaining_usd,
            'reset_seconds': data.reset_seconds,
            'receipt': receipt['sequence'],
            'paused_reason': paused}


def _paper_from_plan(paper_plan, references):
    record = next(item for item in references['manifest']['papers']
                  if item['id'] == paper_plan['id'])
    return {key: record[key] for key in (
        'id', 'title', 'venue', 'year', 'authors', 'doi', 'dataset',
        'metadata_fingerprint')}


def _estimated_cost(query, config):
    costs = config['source']['access']['cost_per_1000_usd']
    return float(costs['singleton'] if query['route'] == 'doi'
                 else costs['search']) / 1000.0


def _execute_query(cache, query, config, adapter, start, ceiling):
    budgets = config['budgets']
    for attempt in range(1, budgets['max_attempts_per_query'] + 1):
        elapsed = adapter.clock() - start
        if elapsed >= budgets['active_invocation_seconds']:
            return 'pause', 'active-invocation-budget-exhausted'
        if _daily_cost(cache.state()) + _estimated_cost(query, config) > ceiling:
            return 'pause', 'daily-cost-budget-exhausted'
        estimated = _estimated_cost(query, config)
        remaining = cache.source_remaining_usd()
        if (estimated > 0 and remaining is not None
                and estimated > remaining + 1e-12):
            return 'pause', 'source-daily-allowance-exhausted'
        _rate_limit(cache, adapter, config)
        try:
            data = adapter.fetch(query)
        except TransportError as exc:
            receipt = cache.record_attempt(
                query, attempt, None, 'transport-failure', error=str(exc))
            if attempt >= budgets['max_attempts_per_query']:
                return 'failed', 'transport-failure'
            delay = min(budgets['backoff_base_seconds'] * (2 ** (attempt - 1)),
                        budgets['max_backoff_seconds'])
            adapter.sleeper(delay)
            continue
        base = {
            'status': data.status,
            'remaining_usd': data.remaining_usd,
            'retry_after': data.retry_after,
        }
        if data.status == 200:
            if data.payload is None:
                cache.record_attempt(query, attempt, data.status,
                                     'malformed-success', data=data,
                                     error='successful response is not JSON')
                if attempt >= budgets['max_attempts_per_query']:
                    return 'failed', 'malformed-success'
                continue
            if query['route'] == 'doi':
                malformed = not data.payload.get('id')
            else:
                malformed = not isinstance(data.payload.get('results'), list)
            if malformed:
                cache.record_attempt(query, attempt, data.status,
                                     'malformed-success', data=data,
                                     error='successful response has wrong result shape')
                if attempt >= budgets['max_attempts_per_query']:
                    return 'failed', 'malformed-success'
                continue
            unit = cache.publish_unit(query, data, attempt)
            receipt = cache.record_attempt(query, attempt, data.status, 'success',
                                           data=data)
            receipt['unit_sha256'] = unit['checksum']
            receipt['checksum'] = fingerprint({
                key: value for key, value in receipt.items() if key != 'checksum'})
            write_json(cache.receipt_path(receipt['sequence']), receipt,
                       config, cache.protected)
            if data.remaining_usd is not None and data.remaining_usd <= 0:
                return 'pause', 'source-daily-allowance-exhausted'
            cache.write_state()
            return 'success', None
        if data.status == 404:
            unit = cache.publish_unit(query, data, attempt)
            receipt = cache.record_attempt(query, attempt, data.status,
                                           'not-found', data=data)
            receipt['unit_sha256'] = unit['checksum']
            receipt['checksum'] = fingerprint({
                key: value for key, value in receipt.items() if key != 'checksum'})
            write_json(cache.receipt_path(receipt['sequence']), receipt,
                       config, cache.protected)
            cache.write_state()
            return 'not-found', None
        if data.status in budgets['nonretryable_auth_statuses']:
            cache.record_attempt(query, attempt, data.status,
                                 'nonretryable-failure', data=data,
                                 error=f'access-denied:{data.status}')
            return 'pause', f'access-denied:{data.status}'
        if data.status == 400:
            cache.record_attempt(query, attempt, data.status,
                                 'nonretryable-failure', data=data,
                                 error='bad-request:400')
            return 'failed', 'bad-request:400'
        retryable = data.status in budgets['retry_statuses']
        if not retryable:
            cache.record_attempt(query, attempt, data.status,
                                 'nonretryable-failure', data=data,
                                 error=f'unexpected-status:{data.status}')
            return 'failed', f'unexpected-status:{data.status}'
        receipt = cache.record_attempt(query, attempt, data.status,
                                       'retryable-failure', data=data,
                                       error=f'retryable-status:{data.status}')
        if data.retry_after is not None and data.retry_after > budgets['max_backoff_seconds']:
            return 'pause', 'retry-after-exceeds-ordinary-delay'
        if data.status == 429 and (data.remaining_usd is not None
                                   and data.remaining_usd <= 0):
            return 'pause', 'source-daily-allowance-exhausted'
        if attempt >= budgets['max_attempts_per_query']:
            return 'failed', f'retry-cap:{data.status}'
        delay = min(budgets['backoff_base_seconds'] * (2 ** (attempt - 1)),
                    budgets['max_backoff_seconds'])
        if data.retry_after is not None:
            delay = max(delay, data.retry_after)
        if delay >= budgets['active_invocation_seconds'] - (adapter.clock() - start):
            return 'pause', 'retry-delay-exceeds-remaining-runtime'
        adapter.sleeper(delay)
    return 'failed', 'retry-cap'


def _rate_limit(cache, adapter, config):
    """Single-worker spacing, using the injected monotonic clock/sleeper."""
    spacing = 1.0 / float(config['budgets']['requests_per_second'])
    last = getattr(adapter, '_last_request_at', None)
    now = adapter.clock()
    if last is not None:
        wait = spacing - (now - last)
        if wait > 0:
            adapter.sleeper(wait)
            now = adapter.clock()
    adapter._last_request_at = now


def _unit_from_snapshot(snapshot_dir, entry):
    path = Path(entry['path'])
    if not path.is_absolute():
        path = snapshot_dir / path
    unit = read_json(path)
    return unit, path


def build_snapshot(config, references, units, receipts, snapshot_dir,
                   source_attribution=None, protected=(), route_status=None,
                   acquisition_summary=None, allow_partial_plan=False):
    """Rebuild every sidecar from raw response units and publish atomically."""
    snapshot_dir = check_destination(snapshot_dir, config, protected)
    if snapshot_dir.exists():
        raise EnrichmentError('freeze requires a new snapshot destination')
    plan = _route_plan_for_acquisition(references, allow_partial_plan)
    manifest = references['manifest']
    records = {item['id']: item for item in manifest['papers']}
    if route_status is None:
        route_status = {}
        for paper_id in manifest['ordered_ids']:
            paper_plan = plan['papers'][paper_id]
            records, _, _ = route_records_for_paper(
                paper_plan, units, receipts, config)
            route_status[paper_id] = [
                {'route': record['route'], 'status': record['status']}
                for record in records]
    sidecars = []
    for paper_id in manifest['ordered_ids']:
        paper = _paper_from_plan({'id': paper_id}, references)
        paper_plan = plan['papers'][paper_id]
        decision, route_records, _ = paper_decision(
            paper, paper_plan, units, receipts, config, route_status)
        accepted = None
        if decision['match_status'] == 'confirmed':
            accepted = next((item for item in decision['candidates']
                             if item['work_id'] == decision['accepted_work_id']), None)
        if accepted is None:
            content = {
                'content_status': ('not_attempted' if decision['match_status']
                                   in ('deferred', 'failed', 'no-match',
                                       'candidate-only', 'ambiguous')
                                   else 'invalid_abstract'),
                'reason': None if decision['match_status'] in (
                    'deferred', 'failed', 'no-match', 'candidate-only', 'ambiguous')
                else 'unavailable-content',
                'abstract_text': None,
            }
        else:
            content = reconstruct(accepted.get('abstract_inverted_index'), config)
            if content['status'] == 'reconstructed':
                screened = screen_content(paper['title'], content['abstract_text'], config)
                content = {**content, 'content_status': screened['content_status'],
                           'reason': screened['reason']}
            else:
                content = {**content, 'content_status': content['status']}
        sidecar = build_sidecar(paper, decision, content, route_records, config)
        if accepted is not None:
            sidecar['accepted_work_doi'] = accepted.get('doi')
            sidecar['accepted_work_title'] = accepted.get('title')
            sidecar['accepted_work_year'] = accepted.get('year')
            sidecar['accepted_source_names'] = accepted.get('source_names')
            sidecar['acquisition']['routes'] = [
                {'route': record['route'], 'status': record['status'],
                 'unit_sha256': record.get('unit_sha256'),
                 'retrieved_utc': record.get('retrieved_utc')}
                for record in route_records]
        sidecars.append(sidecar)
    reuse = apply_reuse_checks(sidecars, config)
    sidecars.sort(key=lambda item: item['id'])
    provenance = _snapshot_provenance(config, references, units, sidecars)
    feature_identity = _feature_identity(config, references, sidecars)
    frozen_utc = max((unit['retrieved_utc'] for unit in units.values()), default=None)
    index = {
        'schema_version': 1,
        'kind': 'abstract-enrichment frozen snapshot',
        'protocol_version': config['protocol_version'],
        'frozen_utc': frozen_utc,
        'config_sha256': references['config_sha256'],
        'lock_sha256': references.get('lock_sha256'),
        'references_sha256': references.get('references_sha256') or fingerprint(
            {key: value for key, value in references.items()
             if key != 'references_sha256'}),
        'manifest_fingerprint': manifest['metadata_fingerprint'],
        'manifest_path': 'manifest.json',
        'manifest_sha256': None,
        'papers_path': 'papers.jsonl',
        'papers_sha256': None,
        'snapshot_provenance_identity': provenance,
        'feature_input_identity': feature_identity,
        'policy_fingerprints': references['policy_fingerprints'],
        'matching_policy': MATCH_POLICY,
        'content_version': CONTENT_VERSION,
        'fallback_serializer': FALLBACK_SERIALIZER,
        'source_documentation': config['source']['documentation'],
        'source_attribution': source_attribution or _attribution(config),
        'response_units': [],
        'route_status_path': 'route_status.json',
        'route_status_sha256': None,
        'acquisition_summary': acquisition_summary or _receipt_summary(receipts),
        'reuse': reuse,
        'counts': _snapshot_counts(sidecars, manifest),
        'claim_limits': config['claim_limits'],
    }
    temporary = snapshot_dir.with_name(snapshot_dir.name + '.tmp-publish')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    responses_dir = temporary / 'responses'
    responses_dir.mkdir()
    for key in sorted(units):
        unit = units[key]
        payload = (json.dumps(unit, indent=2, sort_keys=True, allow_nan=False)
                   + '\n').encode('utf-8')
        (responses_dir / f'{key}.json').write_bytes(payload)
        index['response_units'].append({
            'query_key': key,
            'route': unit['query']['route'],
            'status': unit['status'],
            'path': f'responses/{key}.json',
            'sha256': unit['checksum'],
            'retrieved_utc': unit['retrieved_utc'],
        })
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True,
                                 allow_nan=False) + '\n').encode('utf-8')
    (temporary / 'manifest.json').write_bytes(manifest_bytes)
    index['manifest_sha256'] = hashlib.sha256(manifest_bytes).hexdigest()
    papers_bytes = b''.join(
        (json.dumps(sidecar, sort_keys=True, separators=(',', ':'),
                    allow_nan=False) + '\n').encode('utf-8')
        for sidecar in sidecars)
    (temporary / 'papers.jsonl').write_bytes(papers_bytes)
    index['papers_sha256'] = hashlib.sha256(papers_bytes).hexdigest()
    route_status_bytes = (json.dumps(route_status, indent=2, sort_keys=True,
                                     allow_nan=False) + '\n').encode('utf-8')
    (temporary / 'route_status.json').write_bytes(route_status_bytes)
    index['route_status_sha256'] = hashlib.sha256(route_status_bytes).hexdigest()
    index['response_inventory_sha256'] = fingerprint(index['response_units'])
    attribution = {
        'source': 'OpenAlex (https://openalex.org/)',
        'documentation': config['source']['documentation'],
        'rights': config['source']['access']['rights'],
        'metadata_license': 'CC0 for OpenAlex metadata',
        'abstract_text': ('Reconstructed from abstract_inverted_index and retained '
                          'only for this reproducible research feasibility package; '
                          'no additional rights are assumed.'),
        'access_mode': units and next(iter(units.values())).get('access_mode'),
    }
    (temporary / 'attribution.json').write_bytes(
        (json.dumps(attribution, indent=2, sort_keys=True) + '\n').encode('utf-8'))
    instructions = (
        '# Frozen abstract-enrichment snapshot\n\n'
        'This directory is self-contained and portable. It was produced by an\n'
        'offline `freeze` from verified OpenAlex response units. It contains the\n'
        'label-free paper manifest, raw response units, exact sidecars and source\n'
        'attribution.\n\n'
        'Reconstruct without network access:\n\n'
        '```bash\n'
        'uv run --frozen python scripts/abstracts.py replay '
        '--snapshot <this>/index.json --out <new>/snapshot/index.json\n'
        'uv run --frozen python scripts/abstracts.py analyze '
        '--snapshot <new>/snapshot/index.json --out <new>/quality.json\n'
        'uv run --frozen python scripts/abstracts.py report '
        '--snapshot <new>/snapshot/index.json --quality <new>/quality.json '
        '--out <new>/feasibility.md --json-out <new>/feasibility.json\n'
        '```\n\n'
        'A live reacquisition is a different action and creates a new namespace,\n'
        'timestamps and provenance identity even if the text is unchanged.\n')
    (temporary / 'README.md').write_text(instructions, encoding='utf-8')
    inventory = {
        'schema_version': 1,
        'kind': 'portable frozen response package inventory',
        'excluded_self_referential_files': ['index.json', 'inventory.json'],
        'files': {},
    }
    for path in sorted(temporary.rglob('*')):
        if not path.is_file():
            continue
        relative = str(path.relative_to(temporary))
        if relative in inventory['excluded_self_referential_files']:
            continue
        inventory['files'][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    (temporary / 'inventory.json').write_bytes(
        (json.dumps(inventory, indent=2, sort_keys=True) + '\n').encode('utf-8'))
    index['package_inventory_sha256'] = hashlib.sha256(
        (temporary / 'inventory.json').read_bytes()).hexdigest()
    index_bytes = (json.dumps(index, indent=2, sort_keys=True,
                              allow_nan=False) + '\n').encode('utf-8')
    (temporary / 'index.json').write_bytes(index_bytes)
    temporary.rename(snapshot_dir)
    return index


def _receipt_summary(receipts):
    by_status = {}
    daily = {}
    total = 0.0
    paused = None
    for receipt in receipts:
        status = str(receipt.get('status') if receipt.get('status') is not None
                     else receipt.get('outcome'))
        by_status[status] = by_status.get(status, 0) + 1
        day = receipt.get('timestamp_utc', '')[:10]
        bucket = daily.setdefault(day, {'cost_usd': 0.0, 'attempts': 0})
        bucket['attempts'] += 1
        cost = float(receipt.get('cost_usd') or 0.0)
        bucket['cost_usd'] = round(bucket['cost_usd'] + cost, 12)
        total += cost
        if receipt.get('outcome') == 'budget-pause':
            paused = {'reason': receipt.get('error'),
                      'utc': receipt.get('timestamp_utc')}
    return {'receipts': len(receipts),
            'attempts_by_status': dict(sorted(by_status.items())),
            'daily': dict(sorted(daily.items())),
            'total_cost_usd': round(total, 12),
            'paused': paused}


def _snapshot_provenance(config, references, units, sidecars):
    return identity(SNAPSHOT_IDENTITY_VERSION, {
        'config_sha256': references['config_sha256'],
        'lock_sha256': references.get('lock_sha256'),
        'references_sha256': references.get('references_sha256') or fingerprint(
            {key: value for key, value in references.items()
             if key != 'references_sha256'}),
        'manifest_fingerprint': references['manifest']['metadata_fingerprint'],
        'documentation': config['source']['documentation'],
        'policies': references['policy_fingerprints'],
        'response_units': [
            {'query_key': key, 'sha256': unit['checksum'],
             'retrieved_utc': unit['retrieved_utc'], 'status': unit['status']}
            for key, unit in sorted(units.items())],
        'sidecars': [
            {'id': item['id'], 'accepted_work_id': item['accepted_work_id'],
             'match_status': item['match_status'],
             'confidence_class': item['confidence_class'],
             'content_status': item['content_status'],
             'usable_abstract': item['usable_abstract'],
             'abstract_sha256': item['abstract_sha256'],
             'fallback_sha256': exact_fingerprint(item['fallback_text']),
             'quarantine': item['quarantine']}
            for item in sidecars],
    })


def _feature_identity(config, references, sidecars):
    return identity(FEATURE_IDENTITY_VERSION, {
        'ordered_ids': [item['id'] for item in sidecars],
        'papers': [
            {'id': item['id'],
             'metadata_fingerprint': item['metadata_fingerprint'],
             'accepted_work_id': item['accepted_work_id'],
             'match_status': item['match_status'],
             'confidence_class': item['confidence_class'],
             'content_status': item['content_status'],
             'usable_abstract': item['usable_abstract'],
             'abstract_text': item['abstract_text'],
             'fallback_text': item['fallback_text']}
            for item in sidecars],
        'fallback_serializer': FALLBACK_SERIALIZER,
        'policies': references['policy_fingerprints'],
    })


def _snapshot_counts(sidecars, manifest):
    statuses = {}
    content = {}
    usable = 0
    for item in sidecars:
        statuses[item['match_status']] = statuses.get(item['match_status'], 0) + 1
        content[item['content_status']] = content.get(item['content_status'], 0) + 1
        usable += bool(item['usable_abstract'])
    return {
        'papers': len(sidecars),
        'manifest_papers': len(manifest['papers']),
        'match_status': dict(sorted(statuses.items())),
        'content_status': dict(sorted(content.items())),
        'usable_abstracts': usable,
    }


def _attribution(config):
    return {
        'source': 'OpenAlex',
        'website': 'https://openalex.org/',
        'api': config['source']['base_url'],
        'documentation': config['source']['documentation'],
        'rights': config['source']['access']['rights'],
        'abstract_rights': ('No public-abstract redistribution right is assumed; '
                            'retain this package for course research only.'),
        'access_note': ('Anonymous access shares a network daily allowance; a free '
                        'environment-provided key is optional. No paid balance is '
                        'used automatically.'),
    }


def freeze(config, references, cache_dir, out, source_attribution=None,
           protected=()):
    cache_dir = Path(cache_dir)
    root = cache_dir / 'identity.json'
    if not root.is_file():
        raise EnrichmentError('acquisition cache has no identity')
    identity_value = read_json(root)
    adapter = _StaticAdapter(identity_value['adapter']['access_mode'])
    cache = AcquisitionCache(config, references, cache_dir, adapter,
                             protected=protected, identity_value=identity_value)
    out = Path(out)
    snapshot_dir = out.parent
    return build_snapshot(config, references, cache.units, cache.receipts,
                          snapshot_dir, source_attribution, protected)


def load_snapshot(snapshot_index):
    snapshot_index = Path(snapshot_index)
    if snapshot_index.name != 'index.json':
        raise EnrichmentError('snapshot path must point at snapshot/index.json')
    directory = snapshot_index.parent
    index = read_json(snapshot_index)
    if index.get('kind') != 'abstract-enrichment frozen snapshot':
        raise EnrichmentError('not an abstract-enrichment snapshot')
    manifest_path = directory / index['manifest_path']
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != index['manifest_sha256']:
        raise EnrichmentError('snapshot manifest checksum drift')
    manifest = read_json(manifest_path)
    if manifest.get('metadata_fingerprint') != index.get('manifest_fingerprint'):
        raise EnrichmentError('snapshot manifest fingerprint drift')
    units = {}
    for entry in index['response_units']:
        path = directory / entry['path']
        unit = read_json(path)
        canonical_bytes = (json.dumps(unit, indent=2, sort_keys=True,
                                      allow_nan=False) + '\n').encode('utf-8')
        if path.read_bytes() != canonical_bytes:
            raise EnrichmentError(f'unit file bytes are not canonical: {path}')
        if unit_checksum(unit) != unit.get('checksum'):
            raise EnrichmentError(f'corrupt snapshot unit checksum: {path}')
        if unit.get('checksum') != entry['sha256']:
            raise EnrichmentError(f'snapshot unit checksum drift: {path}')
        if unit.get('query_key') != entry['query_key']:
            raise EnrichmentError(f'snapshot unit key mismatch: {path}')
        units[entry['query_key']] = unit
    if fingerprint(index['response_units']) != index.get('response_inventory_sha256'):
        raise EnrichmentError('snapshot response inventory drift')
    route_status_path = directory / index['route_status_path']
    if hashlib.sha256(route_status_path.read_bytes()).hexdigest() != index.get(
            'route_status_sha256'):
        raise EnrichmentError('snapshot route-status provenance drift')
    route_status = read_json(route_status_path)
    references = index.get('references')
    if references is None:
        references = {
            'config_sha256': index['config_sha256'],
            'lock_sha256': index.get('lock_sha256'),
            'references_sha256': index['references_sha256'],
            'manifest': manifest,
            'policy_fingerprints': index['policy_fingerprints'],
            'acquisition_plan': None,
        }
    return directory, index, manifest, units, references, route_status


def replay(config, snapshot_index, out_index, protected=()):
    source_dir, index, manifest, units, _, route_status = load_snapshot(snapshot_index)
    # Rebuild the query plan from the manifest; raw response units are the only
    # content source.  Acquisition timestamps remain those stored in the units.
    from .matching import build_query_plan
    references = {
        'config_sha256': index['config_sha256'],
        'lock_sha256': index.get('lock_sha256'),
        'policy_fingerprints': index['policy_fingerprints'],
        'manifest': manifest,
        'acquisition_plan': build_query_plan(manifest, config),
        'references_sha256': index['references_sha256'],
    }
    receipts = []
    replay_index = build_snapshot(
        config, references, units, receipts, Path(out_index).parent,
        source_attribution=index.get('source_attribution'), protected=protected,
        route_status=route_status,
        acquisition_summary=index.get('acquisition_summary'))
    if replay_index['snapshot_provenance_identity'] != index['snapshot_provenance_identity']:
        raise EnrichmentError('frozen replay provenance identity differs')
    if replay_index['feature_input_identity'] != index['feature_input_identity']:
        raise EnrichmentError('frozen replay feature identity differs')
    source_papers = (source_dir / index['papers_path']).read_bytes()
    replay_papers = (Path(out_index).parent / 'papers.jsonl').read_bytes()
    if source_papers != replay_papers:
        raise EnrichmentError('frozen replay sidecar bytes differ')
    return replay_index
