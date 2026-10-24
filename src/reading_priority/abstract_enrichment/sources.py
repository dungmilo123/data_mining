"""Allowlisted OpenAlex HTTP adapter with clean, credential-free evidence.

Only HTTPS requests to the configured OpenAlex host are possible.  Redirects
are not followed.  Bearer credentials come from the environment and never enter
a URL, semantic query, response envelope, exception message or stored log.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import http.client
import json
import os
import ssl
import time
from urllib.parse import urlsplit

from .config import ADAPTER_VERSION, EnrichmentError, policy_fingerprints

SECRET_PLACEHOLDER = '[REDACTED]'
STORED_HEADERS = (
    'content-type', 'date', 'retry-after', 'x-ratelimit-limit',
    'x-ratelimit-remaining', 'x-ratelimit-cost-usd',
    'x-ratelimit-limit-usd', 'x-ratelimit-remaining-usd',
    'x-ratelimit-prepaid-remaining-usd', 'x-ratelimit-reset',
)


class TransportError(RuntimeError):
    """A network/transport failure; the message is already secret-free."""


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: dict
    body: bytes


@dataclass(frozen=True)
class ResponseData:
    status: int
    headers: dict
    body_text: str
    body_sha256: str
    source_body_sha256: str
    redacted: bool
    cost_usd: float
    cost_source: str
    retry_after: float | None
    remaining_usd: float | None
    reset_seconds: float | None
    meta: dict
    payload: dict | None


class HTTPSOpenAlexTransport:
    """No redirects, fixed host, bounded body and explicit timeout."""

    def __init__(self, config, context=None):
        self.allowed_hosts = frozenset(config['source']['allowed_hosts'])
        self.max_bytes = config['content']['max_response_bytes']
        self._context = context or ssl.create_default_context()

    def get(self, url, headers, timeout):
        parts = urlsplit(url)
        if parts.scheme != 'https' or parts.hostname not in self.allowed_hosts:
            raise TransportError(f'refusing non-allowlisted URL host: {parts.hostname!r}')
        path = parts.path or '/'
        if parts.query:
            path += '?' + parts.query
        connection = http.client.HTTPSConnection(
            parts.hostname, parts.port or 443, timeout=timeout,
            context=self._context)
        try:
            connection.request('GET', path, headers=headers)
            response = connection.getresponse()
            body = response.read(self.max_bytes + 1)
            if len(body) > self.max_bytes:
                raise TransportError('response exceeds the configured byte bound')
            received = {key.lower(): value for key, value in response.getheaders()}
            return HttpResponse(response.status, received, body)
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            raise TransportError(f'transport failure: {type(exc).__name__}: {exc}') from exc
        finally:
            connection.close()


class FixtureTransport:
    """Scripted local transport used only by integration and acceptance tests."""

    def __init__(self, fixture):
        self.responses = fixture.get('responses', fixture)
        self.default = fixture.get('default') if isinstance(fixture, dict) else None
        self.calls = []

    def get(self, url, headers, timeout):
        self.calls.append(url)
        entry = self.responses.get(url, self.default)
        if entry is None:
            raise TransportError(f'fixture has no response for {url}')
        if isinstance(entry, list):
            entry = entry.pop(0) if entry else self.default
        status = int(entry.get('status', 200))
        body = entry.get('body', '')
        if not isinstance(body, (str, bytes)):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode('utf-8')
        return HttpResponse(status, dict(entry.get('headers', {})), body)


def load_fixture(path):
    try:
        document = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnrichmentError(f'cannot read transport fixture {path}: {exc}') from exc
    return FixtureTransport(document)


class OpenAlexAdapter:
    """One-worker adapter with a stable, credential-free evidence surface."""

    def __init__(self, config, transport=None, environ=None, clock=time.monotonic,
                 sleeper=time.sleep, utcnow=None):
        self.config = config
        self.transport = transport or HTTPSOpenAlexTransport(config)
        self.environ = environ if environ is not None else os.environ
        self.clock = clock
        self.sleeper = sleeper
        self.utcnow = utcnow or (lambda: datetime.now(timezone.utc))
        key = self.environ.get(config['source']['access']['environment_key'], '')
        self._secret = key.strip() if isinstance(key, str) else ''
        self.access_mode = 'api-key' if self._secret else 'anonymous'
        self.request_count = 0

    def headers(self):
        headers = {
            'Accept': 'application/json',
            'User-Agent': 'reading-priority-abstract-feasibility/1',
        }
        if self._secret:
            headers['Authorization'] = f'Bearer {self._secret}'
        return headers

    def identity(self):
        return {
            'adapter_version': ADAPTER_VERSION,
            'provider': self.config['source']['provider'],
            'access_mode': self.access_mode,
            'documentation': self.config['source']['documentation'],
            'policy_fingerprints': policy_fingerprints(self.config),
        }

    def sanitize(self, value):
        if self._secret and isinstance(value, str):
            return value.replace(self._secret, SECRET_PLACEHOLDER)
        return value

    def fetch(self, query):
        url = query['url']
        parts = urlsplit(url)
        allowed = set(self.config['source']['allowed_hosts'])
        if parts.scheme != 'https' or parts.hostname not in allowed:
            raise TransportError('query URL is outside the documented allowlist')
        self.request_count += 1
        try:
            response = self.transport.get(
                url, self.headers(),
                self.config['budgets']['request_timeout_seconds'])
        except TransportError as exc:
            raise TransportError(self.sanitize(str(exc))) from None
        except Exception as exc:  # sanitize unexpected low-level failures
            raise TransportError(self.sanitize(
                f'transport failure: {type(exc).__name__}: {exc}')) from None
        return self._decode(query, response)

    def _decode(self, query, response):
        raw = response.body
        try:
            body_text = raw.decode('utf-8', 'strict')
        except UnicodeDecodeError:
            raise TransportError('response body is not strict UTF-8') from None
        source_sha = hashlib.sha256(raw).hexdigest()
        redacted = bool(self._secret and self._secret in body_text)
        if redacted:
            body_text = body_text.replace(self._secret, SECRET_PLACEHOLDER)
        headers = {key: self.sanitize(str(value))
                   for key, value in response.headers.items()
                   if key.lower() in STORED_HEADERS}
        headers = {key.lower(): value for key, value in headers.items()}
        payload = None
        meta = {}
        parsed = None
        try:
            parsed = json.loads(body_text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            payload = parsed
            meta = parsed.get('meta') if isinstance(parsed.get('meta'), dict) else {}
        cost = _number(meta.get('cost_usd'))
        cost_source = 'response' if cost is not None else 'estimate'
        if cost is None:
            cost = _reported_cost(headers)
            cost_source = 'response-header' if cost is not None else 'estimate'
        if cost is None:
            cost = _estimate_cost(query, self.config)
        retry_after = _seconds(headers.get('retry-after'))
        remaining = _number(headers.get('x-ratelimit-remaining-usd'))
        reset = _seconds(headers.get('x-ratelimit-reset'))
        return ResponseData(
            status=response.status, headers=headers,
            body_text=body_text,
            body_sha256=hashlib.sha256(body_text.encode('utf-8')).hexdigest(),
            source_body_sha256=source_sha, redacted=redacted,
            cost_usd=cost, cost_source=cost_source,
            retry_after=retry_after, remaining_usd=remaining,
            reset_seconds=reset, meta=meta, payload=payload)


def _number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _seconds(value):
    if value is None:
        return None
    try:
        result = float(str(value).strip())
    except ValueError:
        return None
    return result if result >= 0 else None


def _reported_cost(headers):
    value = _number(headers.get('x-ratelimit-cost-usd'))
    return value


def _estimate_cost(query, config):
    costs = config['source']['access']['cost_per_1000_usd']
    if query['route'] == 'doi':
        per_thousand = costs['singleton']
    elif query['route'] == 'title-year':
        per_thousand = costs['search']
    else:
        per_thousand = costs['search']
    return float(per_thousand) / 1000.0


def extract_works(data):
    """Return the approved candidate list from a decoded response payload."""
    if data.status == 404:
        return [], {'count': 0, 'truncated': False, 'not_found': True}
    if data.payload is None:
        raise EnrichmentError('successful source response is not a JSON object')
    if data.status != 200:
        raise EnrichmentError(f'source response status {data.status}')
    results = data.payload.get('results')
    meta = data.payload.get('meta') if isinstance(data.payload.get('meta'), dict) else {}
    if not isinstance(results, list):
        raise EnrichmentError('source response has no results list')
    count = meta.get('count')
    per_page = meta.get('per_page')
    truncated = (isinstance(count, int) and isinstance(per_page, int)
                 and count > per_page)
    return results, {'count': count, 'per_page': per_page,
                     'truncated': truncated, 'not_found': False}
