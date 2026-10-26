#!/usr/bin/env python3
"""Clean authorized D replay with normal asset copies instead of hardlinks.

`reproduce-deployment` restores immutable accepted references as read-only
hardlinks. Model assets cannot be hardlinked because the pinned-asset verifier
correctly rejects aliased files, so this wrapper copies only `assets-v1`
normally. The fresh source/environments, encoder extraction and inclusion fit
remain independent; the resulting CSV is byte-compared with the published one.
"""
import argparse
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import reading_priority.representation_inclusion.deployment_reproduce as dr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment-run', required=True)
    parser.add_argument('--workdir', required=True)
    args = parser.parse_args()
    original_link_tree = dr.link_tree

    def link_or_copy(source, target, inodes):
        if Path(source).name == 'assets-v1':
            target = Path(target)
            if target.exists():
                raise RuntimeError(f'asset copy target exists: {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            return
        return original_link_tree(source, target, inodes)

    dr.link_tree = link_or_copy
    document = dr.reproduce_deployment(args.deployment_run, args.workdir)
    print(document['identity'])
    print(document['passed'])
    print(document['csv_sha256'])
    print(document['new_storage_bytes'])


if __name__ == '__main__':
    main()
