"""Execute the three mandated acceptance commands and retain actual log receipts."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from ..data import ROOT, sha256
from .config import SelectionError
from .io import publish, source_identity, write_json


COMMANDS = [
    ['uv', 'run', '--frozen', 'python', '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.', '-v'],
    ['uv', 'run', '--frozen', 'python', 'scripts/prepare_data.py', '--check'],
    ['uv', 'run', '--frozen', 'python', 'scripts/foundation.py', 'verify-evaluator', '--seed', '20261023', '--cases', '1000'],
]


def execute(run):
    run = Path(run)
    receipts = []
    for number, command in enumerate(COMMANDS):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=1800)
        path = run / f'checks/{number:02d}.log'
        publish(path, result.stdout + result.stderr, run)
        receipts.append({'argv': command, 'cwd': str(ROOT), 'exit_code': result.returncode,
                         'log_path': str(path.relative_to(run)), 'log_sha256': sha256(path)})
    document = {'passed': all(r['exit_code'] == 0 for r in receipts), 'commands': receipts,
                'source': source_identity()}
    write_json(run / 'checks/index.json', document, run)
    if not document['passed']:
        raise SelectionError('mandatory checks failed; inspect retained command logs')
    return document


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    execute(parser.parse_args().run)
