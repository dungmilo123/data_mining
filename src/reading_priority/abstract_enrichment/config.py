"""Closed Change 05 configuration: source, rules, budgets and review pins.

Only read-only reference *locations* may vary for a clean checkout; every
scientific setting, threshold, documentation digest and reference identity is
frozen.  There are deliberately no model, encoder, fitting, training or
prediction options in this schema.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from ..data import ROOT, sha256


class EnrichmentError(ValueError):
    """Invalid Change 05 configuration, reference, cache, snapshot or report."""


PROTOCOL_VERSION = 'abstract-enrichment-feasibility-v1'
ADAPTER_VERSION = 'openalex-adapter-v1'
MATCH_POLICY = 'abstract-match-v1'
MATCH_NORMALIZATION = 'nfkc-casefold-wordspace-v1'
CONTENT_VERSION = 'openalex-inverted-index-v1'
FALLBACK_SERIALIZER = 'title-or-title-abstract-v1'
SNAPSHOT_IDENTITY_VERSION = 'abstract-snapshot-provenance-v1'
FEATURE_IDENTITY_VERSION = 'abstract-feature-input-v1'
QUERY_POLICY_VERSION = 'abstract-query-policy-v1'

DOCUMENTATION = {
    'authentication': {
        'url': 'https://help.openalex.org/api/authentication/',
        'retrieved': '2026-10-24',
        'sha256': '1784e462bab63901f5c1edce64d99cc259a5b21a03dc56f279c40a726e0b3b63',
        'role': 'access modes, limits and environment-key usage',
    },
    'pricing': {
        'url': 'https://help.openalex.org/access/pricing/',
        'retrieved': '2026-10-24',
        'sha256': '6e733732f6dd11d373bf079c027ccf6b14c90723a578f5706162a19a7135be3e',
        'role': 'documented anonymous/free allowances and no automatic payment',
    },
    'example_costs': {
        'url': 'https://help.openalex.org/access/example-costs/',
        'retrieved': '2026-10-24',
        'sha256': 'fb76d853687597f6adc2239501af2ead15a1af548e45c6633150b50470552c05',
        'role': 'singleton/list/search cost classes used only as estimates',
    },
    'work_object': {
        'url': ('https://github.com/ourresearch/openalex-docs/blob/main/'
                'api-entities/works/work-object/README.md'),
        'retrieved': '2026-10-24',
        'sha256': '639c0428b78cea01186d9d5daf312ce36975525b5ad258120d3b48b1a2ceef99',
        'role': 'approved work fields and abstract inverted-index definition',
    },
    'search_works': {
        'url': ('https://github.com/ourresearch/openalex-docs/blob/main/'
                'api-entities/works/search-works.md'),
        'retrieved': '2026-10-24',
        'sha256': '80100c450c6df43b31b1519534271dcb602998d480b867f1018495d5af67fe1c',
        'role': 'title.search filter semantics and documented query form',
    },
    'llms_txt': {
        'url': 'https://help.openalex.org/llms.txt',
        'retrieved': '2026-10-24',
        'sha256': '7167ae5565c7969cf22708f8f0c84aaf132bc9b4404f25bee4d4be37fbfb3fb9',
        'role': 'machine-readable current access summary',
    },
}

REFERENCES = {
    'train_csv': {
        'path': 'datasets/train.csv',
        'sha256': 'd591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a'},
    'test_raw': {
        'path': 'datasets/Test.csv',
        'sha256': '735631a93b61a10947716bd1ad9eb61bd4ec25eeb4f946adc6e6de5e80413cb8'},
    'test_formatted': {
        'path': 'datasets/test_formatted.csv',
        'sha256': 'd114e625fc0003c717d421bb4b2c90097fe2b4b141319394b8bacb6553edc032'},
    'submission_template': {
        'path': 'datasets/Submission.csv',
        'sha256': '88a1d0ff0b3b00b8a380fe87d1b353e6cdf2045ef06a571c1149e2ffb8e38816'},
    'foundation_config': {
        'path': 'experiments/foundation.json',
        'sha256': 'b815204f8022355910d8db7b1a16766bd47f210924b55c13e140cda9f26488fc'},
    'foundation_splits': {
        'path': 'artifacts/change01/splits.json',
        'sha256': 'f34d8f700d7db2e8a74de4bcb0675fbf8174b3eaefd5e665a620c06bd2de97fd'},
    'classical_config': {
        'path': 'experiments/classical.json',
        'sha256': '57306bc585d0afc53c3d063ca50dc9aafe6ae1aa0c654eb36aadf8129bbce5e1'},
    'inner_splits': {
        'path': 'artifacts/change02/inner-splits.json',
        'sha256': '2bdb3cb9d0b6b5d91cf55b26e7e784a3fc5925318504d9889ccf3f85436f9ef7'},
    'classical_results': {
        'path': 'artifacts/change02/results.json',
        'sha256': '0715b29d6affbd04cb6a94d9928b54b7b96902dd1c1c4ad9e2fbd61289598afa'},
    'classical_recommendation': {
        'path': 'artifacts/change02/recommendation.json',
        'sha256': '4b0404061abae397b55a2eacd96997daa6ec2f4658976b200c4f09e8da6c1db8'},
    'semantic_config': {
        'path': 'experiments/semantic.json',
        'sha256': 'e8fc48346e2fd40ce4cb4b7ef5ddd09d0f679667b34e171ee81bf05ea6a008b7'},
    'semantic_results': {
        'path': 'artifacts/change03/cache-v2/results.json',
        'sha256': 'dd48e066505119b9957b0e1f19789c9a60ce4154256d099e5e88d746e2e8ad13'},
    'semantic_references': {
        'path': 'artifacts/change03/cache-v2/references.json',
        'sha256': '4889bf16050864f8a873ff4e013de95fbd85091b776155c1052549edac1170fb'},
    'semantic_models': {
        'path': 'artifacts/change03/cache-v2/models.json',
        'sha256': '3bba1435e7cacfc8e89b52ad3df781d955a0c9f9a73bafe59e3198d4a01527e2'},
    'semantic_embeddings': {
        'path': 'artifacts/change03/cache-v2/embeddings/index.json',
        'sha256': 'a06f8e1d8cb8d252400ee678e630e20aac0bf6448a5592417feec852b4f175c3'},
    'ensemble_config': {
        'path': 'experiments/ensemble.json',
        'sha256': 'edae7f1b3611aa45cff69894b610ef1d8988faf1a5ef986f7a7b3148dab65bd1'},
    'ensemble_results': {
        'path': 'artifacts/change04/final/results.json',
        'sha256': '7ceb9383a26d6c051412b6f448a0497319e3accbdeccbbbf5beaf9d70099ad14'},
    'ensemble_acceptance': {
        'path': 'artifacts/change04/final/acceptance.json',
        'sha256': 'ac4ab4c6525e54806c7f725856e47b54f68766dec4cd5b5ab8c5805d9e94cc34'},
}

VENUE_ALIASES = {
    'cav': [
        'cav',
        'computer aided verification',
        'international conference on computer aided verification',
    ],
    'lics': [
        'lics',
        'logic in computer science',
        'acm ieee symposium on logic in computer science',
        'ieee symposium on logic in computer science',
        'acm ieee symposium on logic in computer science lics',
    ],
    'kr': [
        'kr',
        'principles of knowledge representation and reasoning',
        'international conference on principles of knowledge representation and reasoning',
        'international conference on principles of knowledge representation and reasoning kr',
    ],
    'lpnmr': [
        'lpnmr',
        'logic programming and nonmonotonic reasoning',
        'international conference on logic programming and nonmonotonic reasoning',
    ],
    'iclp': [
        'iclp',
        'international conference on logic programming',
        'logic programming',
        'theory and practice of logic programming',
    ],
}

PRESERVATION = {
    'directories': [
        'datasets',
        'artifacts/change01',
        'artifacts/change02',
        'artifacts/change03',
        'artifacts/change04',
        'src',
        'scripts',
        'tests',
    ],
    'files': [
        'experiments/foundation.json',
        'experiments/classical.json',
        'experiments/semantic.json',
        'experiments/ensemble.json',
        'experiments/change01.md',
        'experiments/change02.md',
        'experiments/change03.md',
        'experiments/change04.md',
        'pyproject.toml',
        'uv.lock',
    ],
    'excluded_suffixes': ['.pyc'],
    'excluded_parts': ['__pycache__'],
    'excluded_scripts': ['scripts/abstracts.py', 'scripts/abstracts_acceptance.py'],
    'excluded_prefixes': ['artifacts/change05', 'experiments/change05.md'],
}


def protocol_defaults():
    """Fresh JSON-compatible declaration of every frozen decision."""
    return {
        'version': 1,
        'protocol_version': PROTOCOL_VERSION,
        'source': {
            'provider': 'openalex',
            'base_url': 'https://api.openalex.org',
            'allowed_hosts': ['api.openalex.org'],
            'corpus': 'works',
            'endpoints': {
                'doi_singleton': 'https://api.openalex.org/works/doi:{doi}',
                'title_search': (
                    'https://api.openalex.org/works?filter=title.search:{title}'
                    '&per-page=20&select={select}'),
                'title_year_search': (
                    'https://api.openalex.org/works?filter=title.search:{title}'
                    ',publication_year:{year}&per-page=20&select={select}'),
            },
            'select_fields': [
                'id', 'doi', 'display_name', 'publication_year',
                'publication_date', 'authorships', 'primary_location',
                'type', 'created_date', 'updated_date',
                'abstract_inverted_index',
            ],
            'per_page': 20,
            'documentation': deepcopy(DOCUMENTATION),
            'access': {
                'environment_key': 'OPENALEX_API_KEY',
                'modes': ['anonymous', 'api-key'],
                'anonymous_allowed': True,
                'requests_per_second': {'anonymous': 10, 'api-key': 30},
                'daily_allowance_usd': {'anonymous': 0.1, 'api-key': 1.0},
                'cost_per_1000_usd': {
                    'singleton': 0.0,
                    'list_filter': 0.1,
                    'search': 1.0,
                },
                'source_terms_url': 'https://openalex.org/',
                'rights': (
                    'OpenAlex metadata is treated as CC0. Abstract text rights '
                    'are not assumed; the frozen package is for reproducible '
                    'course research and redistribution limits are recorded.'),
                'no_automatic_account_creation': True,
                'no_automatic_paid_balance': True,
            },
        },
        'matching': {
            'policy': MATCH_POLICY,
            'normalization': MATCH_NORMALIZATION,
            'html_entity_decoder': 'html.unescape-v1',
            'title_min_tokens': 4,
            'year_offset': 1,
            'max_candidates': 20,
            'max_routes': 3,
            'routes': ['doi', 'title-year', 'title'],
            'confidence_classes': [
                'confirmed-doi-title-year',
                'confirmed-title-year-context',
                'confirmed-title-year-offset',
            ],
            'nonconfirmed_states': ['candidate-only', 'ambiguous'],
            'match_states': [
                'confirmed', 'candidate-only', 'ambiguous', 'no-match',
                'deferred', 'failed',
            ],
            'venue_aliases': deepcopy(VENUE_ALIASES),
            'author_normalization': MATCH_NORMALIZATION,
            'rules': {
                'doi_requires_exact_title_year': True,
                'title_context_requires_venue_or_author': True,
                'offset_requires_venue_and_author': True,
                'short_title_requires_venue_and_author': True,
                'missing_metadata_is_not_contradiction': True,
                'multiple_eligible_is_ambiguous': True,
                'truncated_route_blocks_automatic_acceptance': True,
                'ranking_is_not_confidence': True,
            },
        },
        'content': {
            'reconstructor': CONTENT_VERSION,
            'fallback_serializer': FALLBACK_SERIALIZER,
            'text_fingerprint': 'utf8-exact-sha256-v1',
            'whitespace_fingerprint': 'utf8-whitespace-sha256-v1',
            'min_usable_tokens': 20,
            'max_usable_tokens': 5000,
            'max_index_tokens': 20000,
            'max_index_positions': 100000,
            'max_response_bytes': 2000000,
            'placeholder_patterns': [
                'abstract not available',
                'no abstract available',
                'abstract is not available',
                'abstract unavailable',
            ],
            'reject_title_copy': True,
            'near_reuse_shingle_tokens': 5,
            'near_reuse_jaccard': 0.95,
        },
        'budgets': {
            'workers': 1,
            'requests_per_second': 1,
            'request_timeout_seconds': 30,
            'max_attempts_per_query': 4,
            'backoff_base_seconds': 2,
            'max_backoff_seconds': 60,
            'max_routes_per_paper': 3,
            'candidates_per_title_route': 20,
            'max_http_attempts_total': 12000,
            'active_invocation_seconds': 3600,
            'daily_cost_ceiling_usd': {'anonymous': 0.1, 'api-key': 1.0},
            'honor_retry_after': True,
            'jitter': False,
            'retry_statuses': [408, 429, 500, 502, 503, 504],
            'nonretryable_auth_statuses': [401, 403],
            'missing_status': 404,
        },
        'review': {
            'aggregate_usable_coverage_min': 0.5,
            'max_train_test_coverage_gap': 0.15,
            'venue_usable_coverage_min': 0.3,
            'max_label_stratum_coverage_gap': 0.2,
            'min_label_stratum_size': 20,
            'max_year_decade_coverage_gap': 0.2,
            'min_year_stratum_size': 20,
            'max_transient_deferred_fraction': 0.01,
            'state': 'awaiting-review',
            'phase4_authorized': False,
            'recommendations': ['proceed', 'collect-more-data', 'stop'],
        },
        'seeds': {
            'protocol_seed': 20261024,
            'audit_max_examples': 100,
        },
        'references': deepcopy(REFERENCES),
        'preservation': deepcopy(PRESERVATION),
        'output_schema': {
            'references': 1,
            'response_unit': 1,
            'request_receipt': 1,
            'acquisition_state': 1,
            'snapshot_index': 1,
            'sidecar': 1,
            'quality': 1,
            'audit': 1,
            'feasibility_md': 1,
            'feasibility_json': 1,
            'resources': 1,
            'execution_evidence': 1,
            'acceptance': 1,
        },
        'claim_limits': {
            'final_performance': 'unmeasured',
            'private_performance': 'unknown',
            'public_feedback_used': False,
            'phase4_authorized': False,
            'no_enriched_fitting_or_encoding': True,
            'no_kaggle_action': True,
            'no_automatic_change06': True,
        },
    }


_FORBIDDEN_KEYS = {
    'models', 'model', 'encoders', 'encoder', 'fitting', 'fit', 'training',
    'train_model', 'predict', 'prediction_model', 'embedding', 'embedding_model',
    'fine_tuning', 'grids', 'search_space', 'hyperparameters',
}


def _reject_execution_options(value, location='config'):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in _FORBIDDEN_KEYS:
                raise EnrichmentError(
                    f'{location}.{key}: model/encoder/fitting options are not '
                    'permitted in the feasibility configuration')
            _reject_execution_options(child, f'{location}.{key}')
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_execution_options(child, f'{location}[{index}]')


def _exact(actual, expected, location):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise EnrichmentError(
                f'{location} must contain exactly {sorted(expected)}')
        for key, value in expected.items():
            _exact(actual[key], value, f'{location}.{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise EnrichmentError(f'{location} must equal {expected!r}')
        for index, value in enumerate(expected):
            _exact(actual[index], value, f'{location}[{index}]')
    elif isinstance(expected, float):
        if (isinstance(actual, bool) or not isinstance(actual, (int, float))
                or float(actual) != expected):
            raise EnrichmentError(f'{location} must equal {expected!r}')
    elif type(actual) is not type(expected) or actual != expected:
        raise EnrichmentError(f'{location} must equal {expected!r}')


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EnrichmentError(f'{name} must be numeric')
    value = float(value)
    if not math.isfinite(value):
        raise EnrichmentError(f'{name} must be finite')
    if minimum is not None and value < minimum:
        raise EnrichmentError(f'{name} below {minimum}')
    if maximum is not None and value > maximum:
        raise EnrichmentError(f'{name} above {maximum}')
    return value


def _integer(value, name, minimum, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise EnrichmentError(f'{name} must be an integer')
    if value < minimum:
        raise EnrichmentError(f'{name} below {minimum}')
    if maximum is not None and value > maximum:
        raise EnrichmentError(f'{name} above {maximum}')
    return value


def validate_config(config):
    expected = protocol_defaults()
    if not isinstance(config, dict) or config.keys() != expected.keys():
        raise EnrichmentError(
            f'abstract configuration must contain exactly {sorted(expected)}')
    _reject_execution_options(config)
    references = config['references']
    if not isinstance(references, dict) or references.keys() != REFERENCES.keys():
        raise EnrichmentError('references must name every frozen input')
    for name, reference in references.items():
        if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
            raise EnrichmentError(f'references.{name} requires path and sha256')
        if not isinstance(reference['path'], str) or not reference['path'].strip():
            raise EnrichmentError(f'references.{name}.path must be nonempty')
        if reference['sha256'] != REFERENCES[name]['sha256']:
            raise EnrichmentError(
                f'references.{name}.sha256 differs from frozen evidence')
        expected['references'][name]['path'] = reference['path']
    documentation = config['source']['documentation']
    if not isinstance(documentation, dict) or documentation.keys() != DOCUMENTATION.keys():
        raise EnrichmentError('documentation must name every frozen source page')
    for name, entry in documentation.items():
        if not isinstance(entry, dict) or set(entry) != {
                'url', 'retrieved', 'sha256', 'role'}:
            raise EnrichmentError(f'documentation.{name} has invalid fields')
        if entry['sha256'] != DOCUMENTATION[name]['sha256']:
            raise EnrichmentError(
                f'documentation.{name}.sha256 differs from the frozen identity')
        if entry['url'] != DOCUMENTATION[name]['url']:
            raise EnrichmentError(
                f'documentation.{name}.url differs from the frozen identity')
    _exact(config, expected, 'abstract')
    budgets = config['budgets']
    if budgets['workers'] != 1:
        raise EnrichmentError('exactly one acquisition worker is permitted')
    _number(budgets['requests_per_second'], 'budgets.requests_per_second', 0.1, 1.0)
    _number(budgets['request_timeout_seconds'],
            'budgets.request_timeout_seconds', 1, 120)
    _integer(budgets['max_attempts_per_query'],
             'budgets.max_attempts_per_query', 1, 10)
    _number(budgets['backoff_base_seconds'],
            'budgets.backoff_base_seconds', 0, 60)
    _number(budgets['max_backoff_seconds'],
            'budgets.max_backoff_seconds', 0, 600)
    _integer(budgets['max_routes_per_paper'],
             'budgets.max_routes_per_paper', 1, 3)
    _integer(budgets['candidates_per_title_route'],
             'budgets.candidates_per_title_route', 1, 100)
    _integer(budgets['max_http_attempts_total'],
             'budgets.max_http_attempts_total', 1, 1000000)
    _number(budgets['active_invocation_seconds'],
            'budgets.active_invocation_seconds', 1, 86400)
    if budgets['jitter'] is not False:
        raise EnrichmentError('the single-worker path permits no jitter')
    if budgets['honor_retry_after'] is not True:
        raise EnrichmentError('retry instructions must be honored')
    allowances = config['source']['access']['daily_allowance_usd']
    ceilings = budgets['daily_cost_ceiling_usd']
    if ceilings.keys() != allowances.keys():
        raise EnrichmentError('daily ceilings must match access modes')
    for mode in allowances:
        ceiling = _number(ceilings[mode], f'daily ceiling {mode}', 0)
        allowance = _number(allowances[mode], f'daily allowance {mode}', 0)
        if ceiling > allowance:
            raise EnrichmentError(
                f'daily ceiling for {mode} exceeds the documented allowance')
    access = config['source']['access']
    if access['no_automatic_account_creation'] is not True:
        raise EnrichmentError('automatic account creation is forbidden')
    if access['no_automatic_paid_balance'] is not True:
        raise EnrichmentError('automatic paid balance is forbidden')
    review = config['review']
    for name in ('aggregate_usable_coverage_min',
                 'max_train_test_coverage_gap',
                 'venue_usable_coverage_min',
                 'max_label_stratum_coverage_gap',
                 'max_year_decade_coverage_gap',
                 'max_transient_deferred_fraction'):
        _number(review[name], f'review.{name}', 0, 1)
    _integer(review['min_label_stratum_size'],
             'review.min_label_stratum_size', 1)
    _integer(review['min_year_stratum_size'],
             'review.min_year_stratum_size', 1)
    if review['state'] != 'awaiting-review':
        raise EnrichmentError('feasibility state must remain awaiting-review')
    if review['phase4_authorized'] is not False:
        raise EnrichmentError('Phase 4 cannot be authorized by this configuration')
    _integer(config['seeds']['protocol_seed'], 'seeds.protocol_seed', 0)
    _integer(config['seeds']['audit_max_examples'],
             'seeds.audit_max_examples', 0, 1000)
    claims = config['claim_limits']
    if claims['final_performance'] != 'unmeasured':
        raise EnrichmentError('final performance must remain unmeasured')
    if claims['private_performance'] != 'unknown':
        raise EnrichmentError('Private performance must remain unknown')
    if claims['public_feedback_used'] is not False:
        raise EnrichmentError('Public feedback cannot be used')
    if claims['phase4_authorized'] is not False:
        raise EnrichmentError('Phase 4 cannot be authorized')
    if any(claims[key] is not True for key in (
            'no_enriched_fitting_or_encoding', 'no_kaggle_action',
            'no_automatic_change06')):
        raise EnrichmentError('feasibility prohibitions are frozen true')
    return config


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise EnrichmentError(f'duplicate JSON field {key!r}')
        result[key] = value
    return result


def load_config(path):
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding='utf-8'),
                            object_pairs_hook=_reject_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise EnrichmentError(
            f'cannot read abstract configuration {path}: {exc}') from exc
    return validate_config(config), sha256(path)


def reference_path(reference):
    path = Path(reference['path'])
    return path if path.is_absolute() else ROOT / path


def check_reference(reference, name):
    path = reference_path(reference)
    if not path.is_file():
        raise EnrichmentError(f'missing frozen reference {name}: {path}')
    if sha256(path) != reference['sha256']:
        raise EnrichmentError(
            f'frozen reference checksum drift: {name}: {path}')
    return path


def check_all_references(config):
    return {name: check_reference(reference, name)
            for name, reference in config['references'].items()}


def policy_fingerprints(config):
    """Hash the label-independent matching, content and query policies."""
    from ..splits import fingerprint
    return {
        'matching_policy': fingerprint(config['matching']),
        'content_policy': fingerprint(config['content']),
        'query_policy': fingerprint({
            'source': config['source'],
            'budgets': {key: value for key, value in config['budgets'].items()
                        if key not in ('workers', 'requests_per_second',
                                       'request_timeout_seconds')},
        }),
        'review_policy': fingerprint(config['review']),
        'preservation_policy': fingerprint(config['preservation']),
    }
