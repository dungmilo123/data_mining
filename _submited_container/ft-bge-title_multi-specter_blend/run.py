"""Entry point for the ft-bge-title_multi-specter_blend submission.

With no arguments: build this model's submission CSV from config.json and
validate it. With arguments: pass them to the model CLI (manifest, evaluate,
finetune, encode-specter, blend-predictions, write-submission, ...).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR.parents[1] / 'src'))
sys.path.insert(0, str(MODEL_DIR))

from goal.cli import main  # noqa: E402


def default_arguments():
    config = json.loads((MODEL_DIR / 'config.json').read_text(encoding='utf-8'))
    return ['write-submission', '--candidate', config['candidate'],
            '--finetune', config['finetune'], '--epoch', str(config['epoch']),
            '--weight', str(config['weight']), '--policy', config['policy'],
            '--out', str(MODEL_DIR / config['output'])]


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:] or default_arguments()))
