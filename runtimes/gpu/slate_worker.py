"""Autoregressive slate decoder for the isolated GPU runtime.

Architecture
------------
Frozen per-paper content features (the same BGE/Qwen/SPECTER concatenation the
graph worker consumes) are projected by ``Linear(D, H) -> LayerNorm -> GELU ->
Dropout``.  A learned START vector and a learned initial state
``tanh(Linear(mean node encodings))`` seed a ``GRUCell(H, H)``.  After every
selected paper the cell consumes that paper's encoding; the first update
consumes START.  Additive pointer keys ``Linear(H, H)`` are precomputed once per
pool and a scalar score ``Linear(tanh(key_i + Linear(state)))`` competes with a
learned STOP key. A Bernoulli STOP gate compares STOP with the best remaining
paper; conditional continuation chooses a paper by its pointer softmax.
Selected papers are masked, so at most ``N`` unique papers can be selected.
Paper IDs never enter the model as numeric features; lexicographic ID order is
used only to break ties and to choose one deterministic representative per
normalized title group.

Training
--------
Every fitting episode contains one row per distinct normalized title group.
Eight episodes alternate 298/596 (general sizes are accepted for small runs);
a four-episode cycle uses the fixed test-like venue mix scaled by ``N/298``
with deterministic largest-remainder quotas (ICLP quota zero) for episodes
0,1 and a uniform full-fit draw for episodes 2,3, so ICLP is still trained.
Groups spanning venues contribute the deterministic lexicographically smallest
ID and its venue.

The teacher plan is ``slate.oracle_indices`` over the fitting episode only.
At every prefix the loss is the negative log probability *mass* of all
unselected candidates sharing the next teacher paper's grade, under the same
factorized continue/STOP law used for stochastic training. The STOP gate is
not normalized over candidate count. The state advances with the actual teacher
paper; the best prefix ends with a STOP target, including empty/all-grade-1
episodes. Losses are averaged across teacher steps.

``mode='imitation'`` trains on the teacher loss only.  ``mode='self-critical'``
keeps the identical model, sampler and optimiser but after
``warmup_epochs`` adds ``rl_weight * -(sample_reward - greedy_reward) *
sum(sampled log probabilities including STOP)``.  Both rollouts run in eval
mode, only the stochastic branch carries gradients, the exact canonical reward
is used on fitting labels and the advantage is detached.  Trajectory log
probabilities are summed, never averaged.

Execution
---------
A fresh model, AdamW optimiser and deterministic episode sampler are built from
``request.seed + fold.seed`` for every fold and refit, so a shorter epoch
override reproduces the unchanged prefix of the same trajectory.  CUDA is
required, CPU fallback, downloads, ``torch.compile``, AMP and TF32 are absent;
threads are capped at two, deterministic algorithms are enabled and GPU memory
is capped at the request fraction (hard cap 0.6).  Every fold's NPZ is loaded
once through ``graph_worker.load_fold_arrays`` after
``graph_worker.validate_fold``; relations are ignored.  Per-fold results carry
real ordered slates and measured peak GPU bytes, never fabricated gains,
probabilities or AUCs.  The worker never reads the original CSV or any
held-out truth.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
# Deterministic cuBLAS needs a reserved workspace before CUDA initialisation;
# torch is imported lazily so pure validation stays importable without it.
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from reading_priority.goal import slate as QUERY  # noqa: E402

MODES = ('self-critical', 'imitation')
MAX_THREADS = 2
MAX_MEMORY_FRACTION = 0.6
GRADIENT_CLIP = 1.0
MIX_VENUES = ('cav', 'lics', 'kr', 'lpnmr', 'iclp')
MIX_CYCLE = ('test-like', 'test-like', 'full-fit', 'full-fit')
HYPER_KEYS = (
    'epochs', 'hidden', 'dropout', 'lr', 'weight_decay', 'episodes',
    'warmup_epochs', 'rl_weight', 'mode', 'episode_sizes',
)
REQUEST_KEYS = (
    'seed', 'source_sha256', 'memory_fraction', 'groups', 'venues', 'hyper',
    'folds',
)
FORBIDDEN_REQUEST_KEYS = ('label', 'labels', 'rating', 'ratings', 'target',
                          'targets')
_GRAPH = None


# --- small validators ------------------------------------------------------

def _string(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name} must be a non-empty string, got {value!r}')
    return value


def _integer(value, name, minimum, maximum=None):
    if type(value) is not int:
        raise ValueError(f'{name} must be an integer, got {value!r}')
    if value < minimum or (maximum is not None and value > maximum):
        bound = f'>={minimum}' if maximum is None else f'in [{minimum}, {maximum}]'
        raise ValueError(f'{name} must be {bound}, got {value!r}')
    return value


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number, got {value!r}')
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f'{name} must be finite, got {value!r}')
    if minimum is not None and result < minimum:
        raise ValueError(f'{name} must be >= {minimum}, got {value!r}')
    if maximum is not None and result > maximum:
        raise ValueError(f'{name} must be <= {maximum}, got {value!r}')
    return result


def _id_map(value, name):
    if not isinstance(value, dict) or not value:
        raise ValueError(f'{name} must be a non-empty object mapping ID -> string')
    for pid, text in value.items():
        _string(pid, f'{name} ID')
        _string(text, f'{name}[{pid!r}]')
    return value


def validate_hyper(hyper):
    """Validate the exact slate hyperparameter object."""
    if not isinstance(hyper, dict):
        raise ValueError(f'hyper must be an object, got {type(hyper)!r}')
    missing = [key for key in HYPER_KEYS if key not in hyper]
    extra = [key for key in hyper if key not in HYPER_KEYS]
    if missing or extra:
        raise ValueError(
            f'hyper must have exactly {list(HYPER_KEYS)}; '
            f'missing={missing}, extra={extra}')
    if hyper['mode'] not in MODES:
        raise ValueError(f"hyper.mode must be one of {MODES}, got {hyper['mode']!r}")
    epochs = _integer(hyper['epochs'], 'hyper.epochs', 1)
    hidden = _integer(hyper['hidden'], 'hyper.hidden', 1)
    dropout = _number(hyper['dropout'], 'hyper.dropout', 0.0, 1.0)
    if dropout >= 1.0:
        raise ValueError('hyper.dropout must be < 1')
    lr = _number(hyper['lr'], 'hyper.lr', 0.0)
    if lr <= 0.0:
        raise ValueError('hyper.lr must be positive')
    weight_decay = _number(hyper['weight_decay'], 'hyper.weight_decay', 0.0)
    episodes = _integer(hyper['episodes'], 'hyper.episodes', 1)
    warmup = _integer(hyper['warmup_epochs'], 'hyper.warmup_epochs', 0)
    rl_weight = _number(hyper['rl_weight'], 'hyper.rl_weight', 0.0)
    sizes = hyper['episode_sizes']
    if not isinstance(sizes, list) or not sizes:
        raise ValueError(
            'hyper.episode_sizes must be a non-empty list of episode sizes, '
            f'got {sizes!r}')
    sizes = [_integer(value, f'hyper.episode_sizes[{index}]', 1)
             for index, value in enumerate(sizes)]
    return {'epochs': epochs, 'hidden': hidden, 'dropout': dropout, 'lr': lr,
            'weight_decay': weight_decay, 'episodes': episodes,
            'warmup_epochs': warmup, 'rl_weight': rl_weight,
            'mode': hyper['mode'], 'episode_sizes': sizes}


def validate_request(request):
    """Validate the whole request without touching NPZ archives or CUDA."""
    if not isinstance(request, dict):
        raise ValueError(f'request must be an object, got {type(request)!r}')
    forbidden = [key for key in FORBIDDEN_REQUEST_KEYS if key in request]
    if forbidden:
        raise ValueError(
            f'population-level label keys are forbidden: {forbidden}; only '
            'fit-only fold labels are accepted')
    missing = [key for key in REQUEST_KEYS if key not in request]
    extra = [key for key in request if key not in REQUEST_KEYS]
    if missing or extra:
        raise ValueError(
            f'request must have exactly {list(REQUEST_KEYS)}; '
            f'missing={missing}, extra={extra}')
    groups = _id_map(request['groups'], 'groups')
    venues = _id_map(request['venues'], 'venues')
    _integer(request['seed'], 'seed', 0)
    _string(request['source_sha256'], 'source_sha256')
    fraction = _number(request['memory_fraction'], 'memory_fraction', 0.0)
    if not 0.0 < fraction <= MAX_MEMORY_FRACTION:
        raise ValueError(
            f'memory_fraction must be in (0, {MAX_MEMORY_FRACTION}], '
            f'got {fraction}')
    hyper = validate_hyper(request['hyper'])
    graph = _graph_worker()
    folds = request['folds']
    if not isinstance(folds, list) or not folds:
        raise ValueError('folds must be a non-empty list')
    seeds = set()
    observed = {}
    for position, fold in enumerate(folds):
        graph.validate_fold(fold, position, groups, {'epochs': hyper['epochs']})
        seed = fold['seed']
        if seed in seeds:
            raise ValueError(f'fold seeds must be unique; repeated {seed!r}')
        seeds.add(seed)
        for pid, value in fold['labels'].items():
            previous = observed.setdefault(pid, value)
            if previous != value:
                raise ValueError(
                    f'fitting label for {pid!r} differs across folds '
                    f'({previous!r} vs {value!r})')
        for pid in list(fold['fit']) + list(fold['inner_evaluate']) + list(
                fold['evaluate']):
            if pid not in venues:
                raise ValueError(f'venues is missing paper ID {pid!r}')
    return hyper


def _graph_worker():
    """Load the sibling graph worker once; it imports torch lazily."""
    global _GRAPH
    if _GRAPH is None:
        path = Path(__file__).with_name('graph_worker.py')
        spec = importlib.util.spec_from_file_location('_slate_graph_worker', path)
        if spec is None or spec.loader is None:
            raise ImportError(f'cannot load graph worker from {path}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _GRAPH = module
    return _GRAPH


# --- venue mix / title groups ---------------------------------------------

def venue_quotas(size):
    """Canonical largest-remainder venue quotas from the shared pure module."""
    return QUERY.venue_quotas(size)


def group_pool(fit_ids, groups, venues):
    """Return deterministic title-group slots for one fitting pool.

    Each slot keeps the sorted members, the shared pure module's
    lexicographically smallest representative, its row index and venue.
    Missing metadata or duplicate IDs fail instead of shrinking the pool.
    """
    fit_ids = list(fit_ids)
    rows = {}
    members = {}
    for row, pid in enumerate(fit_ids):
        if pid not in groups:
            raise ValueError(f'groups is missing fitting ID {pid!r}')
        if pid not in venues:
            raise ValueError(f'venues is missing fitting ID {pid!r}')
        if pid in rows:
            raise ValueError(f'fit IDs contain duplicate {pid!r}')
        rows[pid] = row
        members.setdefault(groups[pid], []).append(pid)
    representatives = QUERY.group_representatives(fit_ids, groups)
    slots = []
    for title in sorted(representatives):
        representative = representatives[title]
        _string(venues[representative],
                f'venues[{representative!r}]')
        slots.append({'title': title, 'representative': representative,
                      'row': rows[representative],
                      'venue': venues[representative],
                      'members': tuple(sorted(members[title]))})
    return slots


def episode_seed(seed, epoch):
    """Epoch-independent deterministic sampler seed (distinct per epoch)."""
    return int(seed) * 1_000_003 + int(epoch)


def epoch_episodes(fit_ids, groups, venues, hyper, epoch, seed):
    """Canonical fitting-episode plan mapped to fitting row indices.

    Delegates the plan to ``slate.sample_episodes`` and rejects any result that
    violates the episode contract instead of repairing it silently.
    """
    plan = QUERY.sample_episodes(
        list(fit_ids), groups, venues, episodes=hyper['episodes'],
        sizes=tuple(hyper['episode_sizes']),
        seed=episode_seed(seed, epoch))
    rows = {pid: index for index, pid in enumerate(fit_ids)}
    representatives = QUERY.group_representatives(list(fit_ids), groups)
    episodes = []
    for index, episode in enumerate(plan):
        size = hyper['episode_sizes'][index % len(hyper['episode_sizes'])]
        if len(episode) != size:
            raise RuntimeError(
                f'episode {index} has {len(episode)} rows, expected {size}')
        if len(set(episode)) != len(episode):
            raise RuntimeError(f'episode {index} repeats a fitting row')
        titles = {groups[pid] for pid in episode}
        if len(titles) != len(episode):
            raise RuntimeError(f'episode {index} repeats a title group')
        for pid in episode:
            if pid not in rows:
                raise RuntimeError(f'episode {index} uses non-fitting ID {pid!r}')
            if representatives[groups[pid]] != pid:
                raise RuntimeError(
                    f'episode {index} uses a non-representative row {pid!r}')
        if index % len(MIX_CYCLE) < 2:
            quotas = venue_quotas(size)
            observed = {venue: 0 for venue in MIX_VENUES}
            for pid in episode:
                observed[venues[pid]] = observed.get(venues[pid], 0) + 1
            for venue, quota in quotas.items():
                if observed.get(venue, 0) != quota:
                    raise RuntimeError(
                        f'episode {index} venue {venue!r} count '
                        f'{observed.get(venue, 0)} != quota {quota}')
        episodes.append([rows[pid] for pid in episode])
    return episodes


def training_recipe(fit_ids, groups, venues, hyper):
    slots = group_pool(fit_ids, groups, venues)
    counts = {}
    for slot in slots:
        counts[slot['venue']] = counts.get(slot['venue'], 0) + 1
    return {
        'fit_rows': len(fit_ids),
        'title_groups': len(slots),
        'representative': 'lexicographically smallest fitting ID per title',
        'group_venues': dict(sorted(counts.items())),
        'episodes_per_epoch': hyper['episodes'],
        'episode_sizes': list(hyper['episode_sizes']),
        'mix_cycle': list(MIX_CYCLE),
        'test_like_quotas': {
            str(size): venue_quotas(size) for size in hyper['episode_sizes']},
        'full_fit': 'uniform over all fitting title groups; ICLP eligible',
        'warmup_epochs': hyper['warmup_epochs'],
        'mode': hyper['mode'],
    }


# --- teacher ---------------------------------------------------------------

def teacher_plan(ids, labels):
    """Canonical oracle prefix as indices into the original episode rows.

    ``slate.oracle_indices`` returns positions in the original ``ids`` list,
    ordered by grade descending and then lexicographic ID.  The worker consumes
    those positions directly for grading, masking and GRU state updates; it
    never sorts or reinterprets them a second time.
    """
    ids = list(ids)
    exact = {pid: labels[pid] for pid in ids}
    positions = list(QUERY.oracle_indices(ids, exact))
    if len(set(positions)) != len(positions):
        raise RuntimeError('oracle prefix repeats an episode row')
    if any(isinstance(position, bool)
           or not isinstance(position, (int, np.integer))
           or not 0 <= int(position) < len(ids)
           for position in positions):
        raise RuntimeError('oracle prefix positions must address episode rows')
    positions = [int(position) for position in positions]
    return positions


def teacher_mass(selected, grades, grade):
    """Boolean mask of unselected candidates sharing ``grade``.

    Works for NumPy arrays and device tensors; the caller owns the device.
    """
    if selected.shape != grades.shape:
        raise ValueError('selected and grades must align')
    mask = (~selected) & (grades == grade)
    if not bool(mask.any()):
        raise ValueError(f'teacher target grade {grade!r} has no mass')
    return mask


# --- model (torch imported lazily) ----------------------------------------

def _torch_modules():
    try:
        import torch
        from torch import nn
    except ModuleNotFoundError as error:
        raise RuntimeError(
            'slate_worker training requires PyTorch in the isolated GPU '
            'runtime') from error
    return torch, nn


def build_model(input_dim, hyper, device):
    """Build the autoregressive additive-pointer slate decoder."""
    torch, nn = _torch_modules()

    class SlateDecoder(nn.Module):
        def __init__(self, input_dim, hidden, dropout):
            super().__init__()
            self.project = nn.Sequential(
                nn.Linear(input_dim, hidden), nn.LayerNorm(hidden),
                nn.GELU(), nn.Dropout(dropout))
            self.start = nn.Parameter(torch.zeros(hidden))
            self.initial = nn.Linear(hidden, hidden)
            self.cell = nn.GRUCell(hidden, hidden)
            self.key = nn.Linear(hidden, hidden, bias=False)
            self.query = nn.Linear(hidden, hidden)
            self.score = nn.Linear(hidden, 1)
            self.stop_key = nn.Parameter(torch.zeros(hidden))

        def encode(self, features):
            return self.project(features)

        def initial_state(self, encodings):
            mean = encodings.mean(dim=0)
            state = torch.tanh(self.initial(mean))
            return self.cell(self.start.unsqueeze(0), state.unsqueeze(0)).squeeze(0)

        def pointer_keys(self, encodings):
            return self.key(encodings)

        def logits(self, keys, state, selected):
            query = self.query(state)
            scores = self.score(torch.tanh(keys + query)).squeeze(-1)
            stop = self.score(torch.tanh(self.stop_key + query)).squeeze(-1)
            # Autograd saves this mask. Later decoder steps mutate ``selected``;
            # retain the current mask only when a backward pass will need it.
            mask = selected.clone() if torch.is_grad_enabled() else selected
            scores = scores.masked_fill(mask, float('-inf'))
            return torch.cat([scores, stop.reshape(1)])

        def advance(self, encodings, state, index):
            return self.cell(encodings[index].unsqueeze(0),
                             state.unsqueeze(0)).squeeze(0)

    return SlateDecoder(input_dim, hyper['hidden'], hyper['dropout']).to(device)


def _canonical_order(ids):
    return sorted(range(len(ids)), key=lambda index: ids[index])


def _logits(model, keys, state, selected):
    torch, _ = _torch_modules()
    logits = model.logits(keys, state, selected)
    legal = torch.cat([logits[:keys.shape[0]].masked_select(~selected),
                       logits[-1:]])
    if not bool(torch.isfinite(legal).all()):
        raise RuntimeError('slate decoder produced non-finite logits')
    return logits


def rollout_greedy(model, encodings, ids, device):
    """Greedy ordered slate; STOP masks every selected node."""
    torch, _ = _torch_modules()
    ids = list(ids)
    if not ids:
        return []
    order = _canonical_order(ids)
    canonical = [ids[index] for index in order]
    encodings = encodings[torch.tensor(order, dtype=torch.long, device=device)]
    selected = torch.zeros(len(canonical), dtype=torch.bool, device=device)
    model.eval()
    with torch.inference_mode():
        state = model.initial_state(encodings)
        keys = model.pointer_keys(encodings)
        slate = []
        for _ in range(len(canonical) + 1):
            logits = _logits(model, keys, state, selected)
            action = int(torch.argmax(logits))
            if action == len(canonical):
                break
            slate.append(canonical[action])
            selected[action] = True
            if bool(selected.all()):
                break
            state = model.advance(encodings, state, action)
    if len(set(slate)) != len(slate) or not set(slate) <= set(ids):
        raise RuntimeError('greedy decoder returned an invalid slate')
    return slate


def rollout_sample(model, encodings, ids, device):
    """Stochastic ordered slate plus the summed log probability of every action."""
    torch, _ = _torch_modules()
    ids = list(ids)
    if not ids:
        return [], torch.zeros((), dtype=torch.float32, device=device)
    order = _canonical_order(ids)
    canonical = [ids[index] for index in order]
    encodings = encodings[torch.tensor(order, dtype=torch.long, device=device)]
    selected = torch.zeros(len(canonical), dtype=torch.bool, device=device)
    model.eval()
    state = model.initial_state(encodings)
    keys = model.pointer_keys(encodings)
    slate = []
    total = torch.zeros((), dtype=torch.float32, device=device)
    for _ in range(len(canonical) + 1):
        logits = _logits(model, keys, state, selected)
        distribution = torch.distributions.Categorical(
            logits=_policy_log_probs(logits))
        if bool(selected.all()):
            total = total + distribution.log_prob(
                torch.tensor(len(canonical), device=device))
            break
        action = int(distribution.sample())
        total = total + distribution.log_prob(
            torch.tensor(action, device=device))
        if action == len(canonical):
            break
        slate.append(canonical[action])
        selected[action] = True
        state = model.advance(encodings, state, action)
    if not bool(torch.isfinite(total)):
        raise RuntimeError('sampled trajectory log probability is non-finite')
    if len(set(slate)) != len(slate) or not set(slate) <= set(ids):
        raise RuntimeError('sampled decoder returned an invalid slate')
    return slate, total


def teacher_loss(model, encodings, ids, labels, grades=None):
    """Mass-target teacher loss over an episode's oracle prefix plus STOP."""
    torch, _ = _torch_modules()
    ids = list(ids)
    if grades is None:
        grades = torch.tensor(
            [labels[pid] for pid in ids], dtype=torch.long,
            device=encodings.device)
    elif grades.shape[0] != len(ids):
        raise ValueError('teacher grades must align with the episode IDs')
    plan = teacher_plan(ids, labels)
    selected_tensor = torch.zeros(
        len(ids), dtype=torch.bool, device=encodings.device)
    state = model.initial_state(encodings)
    keys = model.pointer_keys(encodings)
    losses = []
    for row in plan:
        logits = _logits(model, keys, state, selected_tensor)
        target = teacher_mass(selected_tensor, grades, grades[row])
        log_probability = _policy_log_probs(logits)
        log_mass = torch.logsumexp(
            log_probability[:len(ids)].masked_select(target), dim=0)
        if not bool(torch.isfinite(log_mass)):
            raise RuntimeError('teacher target log mass became non-finite')
        losses.append(-log_mass)
        selected_tensor[row] = True
        state = model.advance(encodings, state, row)
    logits = _logits(model, keys, state, selected_tensor)
    losses.append(-_policy_log_probs(logits)[-1])
    loss = torch.stack(losses).mean()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('teacher loss became non-finite')
    return loss, {'teacher_steps': len(plan)}


def _policy_log_probs(logits):
    """Two-stage STOP/conditional-paper law, independent of tied pool size."""
    torch, _ = _torch_modules()
    papers = logits[:-1]
    if bool(torch.isneginf(papers).all()):
        # Exhaustion leaves only STOP; this is a legal-action boundary, not
        # a minimum-count fallback or a numerical-error recovery path.
        return torch.cat([papers, logits[-1:] * 0])
    margin = logits[-1] - papers.max()
    log_continue = torch.nn.functional.logsigmoid(-margin)
    log_stop = torch.nn.functional.logsigmoid(margin)
    return torch.cat([
        torch.log_softmax(papers, dim=0) + log_continue,
        log_stop.reshape(1),
    ])


def policy_loss(sample_reward, greedy_reward, log_probability):
    """REINFORCE with a detached exact-metric self-critical baseline."""
    return -(float(sample_reward) - float(greedy_reward)) * log_probability


def decode_pool(model, features, ids, device):
    """Greedy ordered slate for one validation pool; empty pools stay empty."""
    torch, _ = _torch_modules()
    ids = list(ids)
    if not ids:
        return {'ids': [], 'slate': []}
    model.eval()
    with torch.inference_mode():
        encodings = model.encode(features)
        slate = rollout_greedy(model, encodings, ids, device)
    if len(set(slate)) != len(slate) or not set(slate) <= set(ids):
        raise RuntimeError('greedy decoder returned an invalid slate')
    return {'ids': ids, 'slate': slate}


# --- training --------------------------------------------------------------

def train_fold(request, fold, arrays, device):
    """Train one fresh slate decoder and return per-epoch inner/outer slates."""
    torch, _ = _torch_modules()
    device = torch.device(device)
    hyper = validate_hyper(request['hyper'])
    fit_ids = list(fold['fit'])
    inner_ids = list(fold['inner_evaluate'])
    evaluate_ids = list(fold['evaluate'])
    labels = {pid: int(fold['labels'][pid]) for pid in fit_ids}
    fit_labels = torch.from_numpy(np.asarray(
        [labels[pid] for pid in fit_ids], dtype=np.int64)).to(device)
    fit_x = torch.from_numpy(arrays.fit_x).to(device)
    inner_x = torch.from_numpy(arrays.inner_x).to(device)
    outer_x = torch.from_numpy(arrays.outer_x).to(device)
    epochs = hyper['epochs'] if fold.get('epochs') is None else int(fold['epochs'])
    fold_seed = int(request['seed']) + int(fold['seed'])

    torch.manual_seed(fold_seed)
    model = build_model(arrays.feature_dim, hyper, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hyper['lr'],
        weight_decay=hyper['weight_decay'])
    report = []
    try:
        for epoch in range(1, epochs + 1):
            started = time.time()
            model.train()
            episode_rows = epoch_episodes(
                fit_ids, request['groups'], request['venues'], hyper, epoch,
                fold_seed)
            total_loss = 0.0
            total_teacher = 0.0
            total_teacher_steps = 0
            total_reward = 0.0
            total_advantage = 0.0
            rl_episodes = 0
            for rows in episode_rows:
                index = torch.tensor(rows, dtype=torch.long, device=device)
                encodings = model.encode(fit_x[index])
                episode_ids = [fit_ids[row] for row in rows]
                episode_labels = {pid: labels[pid] for pid in episode_ids}
                teacher, teacher_log = teacher_loss(
                    model, encodings, episode_ids, episode_labels,
                    grades=fit_labels[index])
                loss = teacher
                rl_active = (hyper['mode'] == 'self-critical'
                             and epoch > hyper['warmup_epochs'])
                if rl_active:
                    model.eval()
                    rollout_encodings = model.encode(fit_x[index])
                    with torch.inference_mode():
                        greedy = rollout_greedy(
                            model, rollout_encodings, episode_ids, device)
                    sampled, log_probability = rollout_sample(
                        model, rollout_encodings, episode_ids, device)
                    sample_reward = QUERY.canonical_reward(
                        episode_ids, episode_labels, sampled)
                    greedy_reward = QUERY.canonical_reward(
                        episode_ids, episode_labels, greedy)
                    loss = teacher + hyper['rl_weight'] * policy_loss(
                        sample_reward, greedy_reward, log_probability)
                    total_reward += sample_reward
                    total_advantage += sample_reward - greedy_reward
                    rl_episodes += 1
                    model.train()
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(
                        f"fold {fold['seed']} epoch {epoch} produced a "
                        'non-finite loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRADIENT_CLIP)
                if not bool(torch.isfinite(norm)):
                    raise RuntimeError(
                        f"fold {fold['seed']} epoch {epoch} produced "
                        'non-finite gradients')
                optimizer.step()
                total_loss += float(loss.detach())
                total_teacher += float(teacher.detach())
                total_teacher_steps += teacher_log['teacher_steps']
                del encodings, teacher, loss, teacher_log
                if rl_active:
                    del rollout_encodings, log_probability
            model.eval()
            with torch.inference_mode():
                inner = decode_pool(model, inner_x, inner_ids, device)
                outer = decode_pool(model, outer_x, evaluate_ids, device)
            entry = {'epoch': epoch,
                     'loss': round(total_loss / len(episode_rows), 6),
                     'teacher_loss': round(total_teacher / len(episode_rows), 6),
                     'teacher_steps': total_teacher_steps,
                     'inner': inner,
                     'outer': outer}
            if rl_episodes:
                entry['self_critical'] = {
                    'episodes': rl_episodes,
                    'sample_reward': round(total_reward / rl_episodes, 6),
                    'mean_advantage': round(total_advantage / rl_episodes, 6)}
            report.append(entry)
            print(json.dumps({
                'fold': fold['seed'], 'epoch': epoch, 'loss': entry['loss'],
                'teacher_loss': entry['teacher_loss'],
                'inner_rows': len(inner_ids), 'outer_rows': len(evaluate_ids),
                'rl_episodes': rl_episodes,
                'peak_allocated_bytes': _peak(device)['peak_allocated_bytes'],
                'seconds': round(time.time() - started, 2)}), flush=True)
        return report
    finally:
        del optimizer, model, fit_x, inner_x, outer_x, fit_labels
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


# --- output ----------------------------------------------------------------

def architecture_summary(hyper):
    return {
        'name': 'autoregressive-slate-decoder-factorized-stop',
        'mode': hyper['mode'],
        'width': hyper['hidden'],
        'dropout': hyper['dropout'],
        'optimizer': 'AdamW',
        'lr': hyper['lr'],
        'weight_decay': hyper['weight_decay'],
        'max_epochs': hyper['epochs'],
        'episodes_per_epoch': hyper['episodes'],
        'episode_sizes': list(hyper['episode_sizes']),
        'warmup_epochs': hyper['warmup_epochs'],
        'rl_weight': hyper['rl_weight'],
        'teacher': 'oracle best prefix with factorized continue/grade-mass/STOP',
        'reward': 'reading_priority.metric.evaluate via slate_priorities',
        'decoding': 'hierarchical greedy; factorized STOP/conditional-paper sampling',
        'gradient_clip': GRADIENT_CLIP,
    }


def _peak(device):
    if device.type != 'cuda':
        return {'peak_allocated_bytes': 0, 'peak_reserved_bytes': 0}
    torch, _ = _torch_modules()
    return {'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
            'peak_reserved_bytes': int(torch.cuda.max_memory_reserved(device))}


def _refuse_existing(path):
    if Path(path).exists():
        raise FileExistsError(
            f'refusing to overwrite existing receipt {path}; use a fresh path')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--fold-dir', required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    threads = max(1, min(int(args.threads), MAX_THREADS))
    torch, _ = _torch_modules()
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    request = json.loads(Path(args.request).read_text(encoding='utf-8'))
    hyper = validate_request(request)
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is required for slate_worker; CPU fallback is disabled')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    fraction = float(request['memory_fraction'])
    torch.cuda.set_per_process_memory_fraction(fraction)

    fold_dir = Path(args.fold_dir)
    result_path = Path(args.result)
    _refuse_existing(result_path)
    for fold in request['folds']:
        _refuse_existing(fold_dir / f"fold-{fold['seed']}.json")
    fold_dir.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    folds = []
    training_pool = {}
    overall_peak = {'peak_allocated_bytes': 0, 'peak_reserved_bytes': 0}
    for fold in request['folds']:
        fold_started = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        arrays = _graph_worker().load_fold_arrays(fold, request['groups'])
        recipe = training_recipe(
            fold['fit'], request['groups'], request['venues'], hyper)
        training_pool[str(fold['seed'])] = recipe
        print(json.dumps({
            'fold': fold['seed'], 'arrays': arrays.path,
            'array_sha256': arrays.sha256, 'mode': hyper['mode'],
            'fit_rows': arrays.rows['fit'],
            'inner_rows': arrays.rows['inner'],
            'outer_rows': arrays.rows['outer'],
            'dimension': arrays.feature_dim,
            'title_groups': recipe['title_groups'],
            'source': request['source_sha256'],
        }), flush=True)
        rows = train_fold(request, fold, arrays, device)
        peak = _peak(device)
        for key in overall_peak:
            overall_peak[key] = max(overall_peak[key], peak[key])
        entry = {'seed': fold['seed'], 'digest': fold['digest'],
                 'source': request['source_sha256'], 'epochs': rows,
                 'wall_seconds': round(time.time() - fold_started, 2),
                 'training_pool': recipe, 'gpu_peak': peak}
        _graph_worker().write_json_atomic(
            fold_dir / f"fold-{fold['seed']}.json", entry)
        folds.append(entry)
        print(json.dumps({'fold': fold['seed'], 'epochs': len(rows),
                          'wall': entry['wall_seconds'],
                          'peak_allocated_bytes': peak['peak_allocated_bytes'],
                          'device': str(device)}), flush=True)
        del arrays
        torch.cuda.empty_cache()
    payload = {'architecture': architecture_summary(hyper),
               'source': request['source_sha256'], 'seed': request['seed'],
               'hyper': request['hyper'], 'device': str(device),
               'gpu': torch.cuda.get_device_name(device),
               'memory_fraction': fraction, 'threads': threads,
               'gpu_peak': overall_peak,
               'training_pool': training_pool,
               'wall_seconds': round(time.time() - started, 2),
               'folds': folds}
    _graph_worker().write_json_atomic(result_path, payload)
    print(json.dumps({'folds': len(folds), 'wall': payload['wall_seconds'],
                      'mode': hyper['mode'], 'device': str(device)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
