"""Protected atomic publication for pilot outputs."""
from __future__ import annotations

import json
from pathlib import Path

from ..abstract_enrichment.io import atomic_write, check_destination as checked
from ..abstract_enrichment.io import read_json as _read_json
from ..data import ROOT
from .config import PilotError, reference_path

CONFIG_PATH = ROOT / 'experiments/enriched_pilot.json'


def protected_paths(config):
    paths = [CONFIG_PATH]
    paths.extend(reference_path(reference) for reference in config['references'].values())
    paths.extend([
        ROOT / 'artifacts/change05/main-v5',
        ROOT / 'artifacts/change03/cache-v2',
        Path(config['model_dir']) if Path(config['model_dir']).is_absolute()
        else ROOT / config['model_dir'],
    ])
    return paths


def check_destination(path, config, extra=()):
    return checked(path, None, [*protected_paths(config), *extra])


def write_json(path, value, config, extra=()):
    return atomic_write(path, (json.dumps(
        value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'),
        None, [*protected_paths(config), *extra])


def write_markdown(path, text, config, extra=()):
    return atomic_write(path, text.encode('utf-8'), None,
                        [*protected_paths(config), *extra])


def read_json(path):
    try:
        return _read_json(path)
    except Exception as exc:
        raise PilotError(f'cannot read JSON {path}: {exc}') from exc
