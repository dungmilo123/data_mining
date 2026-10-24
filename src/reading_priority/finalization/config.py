"""Closed Change 07 registry: four candidates, fixed rules and phase populations.

Only reference locations may differ between checkouts.  No grid, search or
candidate override field is accepted.  The registry is deliberately JSON
compatible so that ``prepare`` can publish it unchanged in ``candidates.json``.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from ..data import ROOT, sha256


class FinalizationError(ValueError):
    """Invalid finalization configuration, reference, boundary or evidence."""


PROTOCOL_VERSION = 'change07-finalization-v1'
CONFIGURATION_NAME = 'experiments/finalization.json'

REFERENCE_HASHES = {
    'foundation_config': {
        'path': 'experiments/foundation.json',
        'sha256': 'b815204f8022355910d8db7b1a16766bd47f210924b55c13e140cda9f26488fc'},
    'foundation_manifest': {
        'path': 'artifacts/change01/splits.json',
        'sha256': 'f34d8f700d7db2e8a74de4bcb0675fbf8174b3eaefd5e665a620c06bd2de97fd'},
    'foundation_baselines': {
        'path': 'artifacts/change01/baselines.json',
        'sha256': 'c749f2458445298b36b3b6837af6f210cf1d70c956fa83e8935cbcfd68cb908f'},
    'foundation_data': {
        'path': 'artifacts/change01/data-validation.json',
        'sha256': '7f101fdf6928cd13c79124791b8fd21a0c123fa31f6a16bb744cc4fd32b66942'},
    'classical_config': {
        'path': 'experiments/classical.json',
        'sha256': '57306bc585d0afc53c3d063ca50dc9aafe6ae1aa0c654eb36aadf8129bbce5e1'},
    'classical_inner': {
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
    'semantic_embeddings': {
        'path': 'artifacts/change03/cache-v2/embeddings/index.json',
        'sha256': 'a06f8e1d8cb8d252400ee678e630e20aac0bf6448a5592417feec852b4f175c3'},
    'semantic_models': {
        'path': 'artifacts/change03/cache-v2/models.json',
        'sha256': '3bba1435e7cacfc8e89b52ad3df781d955a0c9f9a73bafe59e3198d4a01527e2'},
    'semantic_acceptance': {
        'path': 'artifacts/change03/cache-v2/acceptance.json',
        'sha256': '29711a468a68eb00090b140f2304eb7dbf330ca7c9d1619d2f580cd486729b0b'},
    'ensemble_config': {
        'path': 'experiments/ensemble.json',
        'sha256': 'edae7f1b3611aa45cff69894b610ef1d8988faf1a5ef986f7a7b3148dab65bd1'},
    'ensemble_results': {
        'path': 'artifacts/change04/final/results.json',
        'sha256': '7ceb9383a26d6c051412b6f448a0497319e3accbdeccbbbf5beaf9d70099ad14'},
    'ensemble_comparison': {
        'path': 'artifacts/change04/final/comparison.json',
        'sha256': '2e26372dcff2d424352cdfa45a397343a4e9d09cc2fe52804085ea5b850238af'},
    'ensemble_acceptance': {
        'path': 'artifacts/change04/final/acceptance.json',
        'sha256': 'ac4ab4c6525e54806c7f725856e47b54f68766dec4cd5b5ab8c5805d9e94cc34'},
    'abstracts_acceptance': {
        'path': 'artifacts/change05/main-v5/acceptance.json',
        'sha256': '871333e901222b779bd02c2d6e5f7e01fccf4e36dccce86e20bb20bdc1fbc994'},
    'abstracts_feasibility': {
        'path': 'artifacts/change05/main-v5/feasibility.json',
        'sha256': 'b8f8eb99a4732d05793c0f344882457d6d891fed300909204d8b8c011d477a16'},
    'enriched_config': {
        'path': 'experiments/enriched_pilot.json',
        'sha256': 'd283cc5df3d4797e870f483d42535548678d2e22e0c46b35015736debb09c19b'},
    'enriched_references': {
        'path': 'artifacts/change06/pilot/references.json',
        'sha256': '2e0a6bf1f12920c87570282d0b75edb602858cb9e42c7630ac42f7e526ae8235'},
    'enriched_results': {
        'path': 'artifacts/change06/pilot/results.json',
        'sha256': '9f4680e4512599a11f906edf550391168762082e34fe2523d28f31881dc75a9d'},
    'enriched_analysis': {
        'path': 'artifacts/change06/pilot/analysis.json',
        'sha256': '54a1407c38f06ee8f30ae9a6d53d224e3cfa6d10bab015c478e12c153113a74b'},
    'enriched_acceptance': {
        'path': 'artifacts/change06/pilot/acceptance.json',
        'sha256': '0b247e00898db8047ec5f06cd5daef77892c2e073a40b0a323878f2442fd12bc'},
    'enriched_replay': {
        'path': 'artifacts/change06/replay/proof.json',
        'sha256': '5a2a1161c7c39433ba1d618b56e75ca565d3844a207b16889d0534d49a493594'},
}

OUTER_ORDER = tuple([f'development-matched-{index}' for index in range(5)]
                    + [f'development-general-{index}' for index in range(100, 105)])

CANDIDATES = (
    {
        'id': 'classical-char',
        'adapter': 'classical-fixed',
        'source_family_id': 'multiclass-logistic/char',
        'model_id': 'multiclass-logistic',
        'feature_id': 'char',
        'hyperparameter': 1.0,
        'policy': {'family': 'top-blend', 'fraction': '0.70', 'alpha': 1.0},
        'policy_semantics': 'ceiling count; expected-gain order; integer priorities',
        'required_encoders': [],
        'complexity_tier': 0,
        'derivation': 'most frequent complete tuple among the five accepted matched '
                      'outer choices (3/5); lexical tie-break unused',
    },
    {
        'id': 'semantic-krr-bge',
        'adapter': 'semantic-fixed',
        'source_family_id': 'kernel-ridge/bge',
        'head': 'kernel-ridge',
        'representation': 'bge',
        'gain_parameters': {'alpha': 1, 'gamma': 2},
        'inclusion_C': 1,
        'policy': {'family': 'top-blend', 'fraction': '0.70', 'alpha': 0.75},
        'policy_semantics': 'ceiling count; blend-only gain clipping; raw-gain order; '
                            'integer priorities',
        'required_encoders': ['bge'],
        'complexity_tier': 1,
        'derivation': 'most frequent complete tuple among the five accepted matched '
                      'outer choices (2/5); lexical tie-break unused',
    },
    {
        'id': 'historical-bge',
        'adapter': 'historical-fixed',
        'configuration_id': 'bge-only',
        'variant': 'full',
        'final_weights': {'mpnet': 0.0, 'bge': 1.0},
        'policy': {'family': 'historical-fixed', 'keep': 0.65, 'gain_weight': 0.8},
        'policy_semantics': 'half-up count; raw-rating order; linspace(10,1,m) priorities',
        'required_encoders': ['bge'],
        'complexity_tier': 2,
        'derivation': 'accepted Change 04 deployment configuration; no fold choice',
    },
    {
        'id': 'historical-full',
        'adapter': 'historical-fixed',
        'configuration_id': 'ensemble-full',
        'variant': 'full',
        'final_weights': {'mpnet': 0.25, 'bge': 0.75},
        'policy': {'family': 'historical-fixed', 'keep': 0.65, 'gain_weight': 0.8},
        'policy_semantics': 'half-up count; raw-rating order; linspace(10,1,m) priorities',
        'required_encoders': ['mpnet', 'bge'],
        'complexity_tier': 3,
        'derivation': 'accepted Change 04 deployment configuration; no fold choice',
    },
)

DECISION_RULES = {
    'name': 'D4-review-heuristic',
    'kind': 'engineering decision rule, not a significance test',
    'leader_tolerance': 1e-12,
    'leader_tie_break': 'lexical-candidate-id',
    'matched_deficit_floor': 0.005,
    'matched_deficit_sd_multiple': 1.0,
    'high_value_rate_tolerance': 0.02,
    'general_score_tolerance': 0.02,
    'null_high_value_handling': 'omit from rate mean',
    'tiers': ['classical-char', 'semantic-krr-bge', 'historical-bge',
              'historical-full'],
    'fallback': 'simplest distinct complete candidate by the same tiers',
    'public_score_input': 'forbidden',
}

AUDIT_RULES = {
    'name': 'D6-material-problem',
    'score_floor': 0.03,
    'score_sample_sd_multiple': 2.0,
    'recall_drop': 0.10,
    'high_value_rate_increase': 0.10,
    'high_value_labels': [4, 5],
    'empty_high_value_stratum': 'not-applicable',
    'promotion_by_final_score': 'forbidden',
    'retuning_after_final': 'forbidden',
}

POPULATIONS = {
    'development': {
        'fit_rows': 1898, 'predict_rows': 298, 'pool_rows': 2494,
        'outer_partitions': 10, 'inner_partitions': 30, 'reserved_rows': 298,
        'development_rows': 2196,
    },
    'confirmation': {
        'fit_rows': 2196, 'predict_rows': 298, 'reserved_rows': 298,
    },
    'submission': {
        'fit_rows': 2494, 'predict_rows': 596,
    },
    'shard_size': 256,
}

EXPECTED_MODAL_COUNTS = {
    'classical-char': 3,
    'semantic-krr-bge': 2,
}

ACCEPTED_IDENTITIES = {
    'foundation_manifest_checksum':
        'f34d8f700d7db2e8a74de4bcb0675fbf8174b3eaefd5e665a620c06bd2de97fd',
    'classical_configuration_checksum':
        '57306bc585d0afc53c3d063ca50dc9aafe6ae1aa0c654eb36aadf8129bbce5e1',
    'classical_comparator_matched_mean': 0.586131302208175,
    'classical_comparator_general_mean': 0.640852239717853,
    'semantic_configuration_checksum':
        'e8fc48346e2fd40ce4cb4b7ef5ddd09d0f679667b34e171ee81bf05ea6a008b7',
    'semantic_embedding_identity':
        '7c82c81f4dc7bd03ae0d18966f75d8662afe05958ba2f3e9eccfc35f31928ef7',
    'semantic_embedding_payload_identity': {
        'format': 'reading-priority-embedding-content-v2',
        'material_sha256':
            '38f191a41719f88d375dc256a216db887e4611a6848d07ae780bd3cf366a3633',
        'source_title_sha256':
            '5e86941afd10a777b5ea8161ad8926738ae2e4ea5435ca32edf65437c234a793',
        'encoders': [
            {'encoder': 'mpnet', 'payload_sha256':
                '309970fe705ebc20a8dca594717e3b7936134688929dd597a70384a320170150'},
            {'encoder': 'bge', 'payload_sha256':
                'b5e20fa7226ea5ac99814435a8d09271704af36108e0f19996e81822c77d64db'},
        ],
    },
    'semantic_krr_bge_matched_mean': 0.595542032781113,
    'semantic_krr_bge_general_mean': 0.6551186111966798,
    'ensemble_configuration_checksum':
        'edae7f1b3611aa45cff69894b610ef1d8988faf1a5ef986f7a7b3148dab65bd1',
    'historical_bge_matched_mean': 0.5998132290970506,
    'historical_bge_general_mean': 0.6586972460892639,
    'historical_full_matched_mean': 0.6005694266419083,
    'historical_full_general_mean': 0.6612518058571472,
    'abstracts_feature_input_identity':
        'a5ac711d6b23cadc80ac5cb8860851f6fd3d31cb8eb0bff9466953220e7502c9',
    'enriched_configuration_checksum':
        'd283cc5df3d4797e870f483d42535548678d2e22e0c46b35015736debb09c19b',
    'enriched_feature_input_identity':
        'a5ac711d6b23cadc80ac5cb8860851f6fd3d31cb8eb0bff9466953220e7502c9',
    'enriched_primary_outcome': 'negative',
    'enriched_secondary_outcome': 'negative',
}

COVERAGE = {
    'outer': 10, 'matched': 5, 'general': 5, 'inner': 30,
    'development_rows': 2196, 'confirmation_fit_rows': 2196,
    'confirmation_predict_rows': 298, 'submission_fit_rows': 2494,
    'submission_predict_rows': 596, 'candidates': 4,
}

SEEDS = {
    'numeric_threads': 1,
    'blas_threads': 1,
    'openmp_threads': 1,
    'protocol_seed': 20261025,
    'diagnostic_random_seed_base': 700000,
    'diagnostic_random_orders': 10,
}

TOLERANCES = {
    'scientific_identity': 0.0,
    'metric_replay_atol': 1e-12,
    'kernel_parity_atol': 1e-10,
    'kernel_parity_rtol': 1e-10,
    'vector_repeat_atol': 1e-6,
    'vector_repeat_rtol': 1e-6,
}

COMMAND_CONTRACT = [
    {'command': 'prepare', 'status': 'planned', 'claims_execution': False},
    {'command': 'compare', 'status': 'planned', 'claims_execution': False},
    {'command': 'decide', 'status': 'planned', 'claims_execution': False},
    {'command': 'evaluate-final', 'status': 'planned', 'claims_execution': False},
    {'command': 'generate', 'status': 'planned', 'claims_execution': False},
    {'command': 'validate-submission', 'status': 'planned', 'claims_execution': False},
    {'command': 'reproduce', 'status': 'planned', 'claims_execution': False},
    {'command': 'verify', 'status': 'planned', 'claims_execution': False},
    {'command': 'report', 'status': 'planned', 'claims_execution': False},
]

BOUNDARY_DOCUMENTATION = {
    'development': 'each original 1,898-row complement fits; its original 298-paper '
                   'development holdout is predicted and scored; reserved-final groups '
                   'are excluded; all eligible ICLP rows remain',
    'confirmation': 'all 2,196 development rows fit; exactly the original reserved 298 '
                    'IDs are predicted; both vectors are sealed before analytical '
                    'final-label access; one durable consumption event',
    'submission': 'all 2,494 training rows fit, including ICLP and previously reserved '
                  'papers; all 596 formatted-test IDs are predicted without labels; '
                  'learned state is fitted on training rows only',
    'assets': 'pinned MPNet/BGE revisions restored from verified local assets; no '
              'network acquisition, scholarly API or Kaggle call',
    'resources': 'dense Gram matrices are bounded by the declared phase row count and '
                 'never densify the vocabulary dimension',
}


def protocol_defaults():
    """Fresh JSON-compatible declaration of every frozen decision."""
    return {
        'version': 2,
        'protocol_version': PROTOCOL_VERSION,
        'references': deepcopy(REFERENCE_HASHES),
        'outer_order': list(OUTER_ORDER),
        'candidates': deepcopy(list(CANDIDATES)),
        'decision_rules': deepcopy(DECISION_RULES),
        'audit_rules': deepcopy(AUDIT_RULES),
        'populations': deepcopy(POPULATIONS),
        'expected_modal_counts': deepcopy(EXPECTED_MODAL_COUNTS),
        'accepted_identities': deepcopy(ACCEPTED_IDENTITIES),
        'coverage': deepcopy(COVERAGE),
        'seeds': deepcopy(SEEDS),
        'tolerances': deepcopy(TOLERANCES),
        'command_contract': deepcopy(COMMAND_CONTRACT),
        'boundary_documentation': deepcopy(BOUNDARY_DOCUMENTATION),
        'output_schema': {
            'references': 1, 'candidates': 1, 'preservation': 1,
            'development_results': 1, 'comparison': 1, 'errors': 1, 'resources': 1,
            'decision': 1, 'seal': 1, 'pre_final_checks': 1,
            'final_predictions': 1, 'final_evaluation': 1, 'final_audit': 1,
            'final_receipt': 1, 'consumption': 1, 'submission_configuration': 1,
            'submission_predictions': 1, 'submission_validation': 1,
            'submission_provenance': 1, 'clean_reproduction': 1,
            'execution_evidence': 1, 'acceptance': 1, 'report': 1,
        },
        'claims': {
            'final_performance': 'unmeasured',
            'private_performance': 'unknown',
            'public_feedback_used': False,
            'kaggle_action': 'none',
            'automatic_followup_change': False,
        },
    }


def _exact(actual, expected, location):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise FinalizationError(
                f'{location} must contain exactly {sorted(expected)}')
        for key, value in expected.items():
            _exact(actual[key], value, f'{location}.{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise FinalizationError(f'{location} must equal {expected!r}')
        for index, value in enumerate(expected):
            _exact(actual[index], value, f'{location}[{index}]')
    elif type(actual) is not type(expected) or actual != expected:
        raise FinalizationError(f'{location} must equal {expected!r}')


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FinalizationError(f'{name} must be numeric')
    value = float(value)
    if not math.isfinite(value):
        raise FinalizationError(f'{name} must be finite')
    if minimum is not None and value < minimum:
        raise FinalizationError(f'{name} below {minimum}')
    if maximum is not None and value > maximum:
        raise FinalizationError(f'{name} above {maximum}')
    return value


def _candidate_ids(config):
    return [candidate.get('id') for candidate in config['candidates']]


def validate_config(config):
    expected = protocol_defaults()
    if not isinstance(config, dict) or config.keys() != expected.keys():
        raise FinalizationError(
            f'finalization configuration must contain exactly {sorted(expected)}')
    if config['version'] != expected['version']:
        raise FinalizationError('unsupported finalization configuration version')
    for forbidden in ('grids', 'search', 'ablation', 'enrichment', 'abstracts'):
        if forbidden in config:
            raise FinalizationError(f'closed finalization configuration rejects {forbidden!r}')
    references = config['references']
    if not isinstance(references, dict) or references.keys() != REFERENCE_HASHES.keys():
        raise FinalizationError('references must name every frozen input')
    for name, reference in references.items():
        if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
            raise FinalizationError(f'references.{name} requires path and sha256')
        if not isinstance(reference['path'], str) or not reference['path'].strip():
            raise FinalizationError(f'references.{name}.path must be nonempty')
        if reference['sha256'] != REFERENCE_HASHES[name]['sha256']:
            raise FinalizationError(
                f'references.{name}.sha256 differs from frozen evidence')
        expected['references'][name]['path'] = reference['path']
    if list(config['outer_order']) != list(OUTER_ORDER):
        raise FinalizationError('outer order differs from the accepted ten partitions')
    if _candidate_ids(config) != [item['id'] for item in CANDIDATES]:
        raise FinalizationError('exactly the four declared candidates are required')
    if len(set(_candidate_ids(config))) != 4:
        raise FinalizationError('candidate ids must be unique')
    if config['decision_rules'] != DECISION_RULES:
        raise FinalizationError('decision rules differ from the frozen D4 rubric')
    if config['audit_rules'] != AUDIT_RULES:
        raise FinalizationError('audit rules differ from the frozen D6 thresholds')
    if config['accepted_identities'] != ACCEPTED_IDENTITIES:
        raise FinalizationError('accepted evidence identities differ')
    if config['boundary_documentation'] != BOUNDARY_DOCUMENTATION:
        raise FinalizationError('phase boundary documentation differs')
    _exact(config, expected, 'finalization')
    for name, rule in config['decision_rules'].items():
        if name in ('matched_deficit_floor', 'matched_deficit_sd_multiple',
                    'high_value_rate_tolerance', 'general_score_tolerance'):
            _number(rule, f'decision_rules.{name}', 0)
    for name in ('score_floor', 'score_sample_sd_multiple', 'recall_drop',
                 'high_value_rate_increase'):
        _number(config['audit_rules'][name], f'audit_rules.{name}', 0)
    if config['populations']['confirmation']['fit_rows'] != 2196:
        raise FinalizationError('confirmation fit population must be 2,196')
    if config['populations']['confirmation']['predict_rows'] != 298:
        raise FinalizationError('confirmation prediction population must be 298')
    if config['populations']['submission']['fit_rows'] != 2494:
        raise FinalizationError('submission fit population must be 2,494')
    if config['populations']['submission']['predict_rows'] != 596:
        raise FinalizationError('submission prediction population must be 596')
    if config['coverage']['development_rows'] != 2196:
        raise FinalizationError('development coverage must be 2,196')
    for command in config['command_contract']:
        if command.get('claims_execution') and not command.get('receipt_path'):
            raise FinalizationError(
                f'command {command.get("command")!r} claims execution without a receipt')
    return config


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise FinalizationError(f'duplicate JSON field {key!r}')
        result[key] = value
    return result


def load_config(path):
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding='utf-8'),
                            object_pairs_hook=_reject_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalizationError(f'cannot read finalization configuration {path}: {exc}') from exc
    return validate_config(config), sha256(path)


def reference_path(reference):
    path = Path(reference['path'])
    return path if path.is_absolute() else ROOT / path


def check_reference(reference, name):
    path = reference_path(reference)
    if not path.is_file():
        raise FinalizationError(f'missing frozen reference {name}: {path}')
    if sha256(path) != reference['sha256']:
        raise FinalizationError(f'frozen reference checksum drift: {name}: {path}')
    return path


def candidate(config, candidate_id):
    for item in config['candidates']:
        if item['id'] == candidate_id:
            return item
    raise FinalizationError(f'unknown candidate {candidate_id!r}')


def policy_parameters(candidate_config):
    policy = candidate_config['policy']
    if policy['family'] == 'top-blend':
        return {'fraction': policy['fraction'], 'alpha': policy['alpha']}
    if policy['family'] == 'historical-fixed':
        return {'keep': policy['keep'], 'gain_weight': policy['gain_weight']}
    raise FinalizationError(f'unsupported candidate policy {policy["family"]!r}')


def configuration_id(candidate_config):
    return int(candidate_config['complexity_tier'])
