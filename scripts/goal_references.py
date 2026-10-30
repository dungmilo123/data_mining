"""Extract citation IDs from the already-audited, frozen OpenAlex snapshot.

No network and no generated text. Only confirmed supplied-paper identities are
used. Ambiguous/quarantined matches never transfer another paper's references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority import data
from reading_priority.goal import features


def work_id(value):
    return str(value).rstrip('/').rsplit('/', 1)[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=features.ABSTRACTS.parent)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/goal3/references.json')
    args = parser.parse_args()
    papers = list(data.load_papers(data.INPUTS['train.csv'], training=True).papers)
    papers += list(data.load_papers(data.INPUTS['test_formatted.csv']).papers)
    titles = {paper.id: paper.title for paper in papers}
    snapshot_rows = [json.loads(line) for line in
                     (args.snapshot / 'papers.jsonl').read_text(encoding='utf-8').splitlines()]
    accepted = {}
    for row in snapshot_rows:
        pid = row['id']
        if pid not in titles or row['title'] != titles[pid]:
            raise ValueError(f'snapshot title identity differs for {pid}')
        if row['accepted_work_id'] and row['match_status'] == 'confirmed' and not row['quarantine']:
            accepted[pid] = work_id(row['accepted_work_id'])
    wanted = set(accepted.values())
    works, choices, sources = {}, {}, {}
    for path in sorted((args.snapshot / 'responses').glob('*.json')):
        envelope = json.loads(path.read_text(encoding='utf-8'))
        text = envelope.get('body_text')
        if not text:
            continue
        body = json.loads(text)
        records = body.get('results', [body]) if isinstance(body, dict) else []
        for record in records:
            if not isinstance(record, dict) or not record.get('id'):
                continue
            wid = work_id(record['id'])
            if wid not in wanted:
                continue
            # Multiple frozen routes can contain the same work. The latest
            # retrieved response wins, with filename as a deterministic tie.
            choice = (str(envelope.get('retrieved_utc') or ''), path.name)
            if wid in choices and choices[wid] >= choice:
                continue
            refs = [work_id(value) for value in record.get('referenced_works') or []]
            if any(not value.startswith('W') or not value[1:].isdigit() for value in refs):
                raise ValueError(f'invalid OpenAlex reference identity in {path.name}')
            works[wid] = sorted(set(refs))
            choices[wid] = choice
            sources[wid] = {'response': path.name,
                            'response_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    references = {pid: works.get(accepted.get(pid), []) for pid in titles}
    queries = [{'id': paper.id, 'title': paper.title} for paper in papers]
    payload = {'source': 'OpenAlex frozen Change 05 snapshot', 'license': 'CC0',
               'source_url': 'https://openalex.org/',
               'snapshot_manifest_sha256': hashlib.sha256(
                   (args.snapshot / 'manifest.json').read_bytes()).hexdigest(),
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'queries': queries, 'identities': accepted, 'references': references,
               'selected_responses': sources}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, args.out)
    print(json.dumps({'out': str(args.out), 'confirmed_identities': len(accepted),
                      'works_in_responses': len(works),
                      'rows_with_references': sum(bool(v) for v in references.values()),
                      'references': sum(map(len, references.values()))}), flush=True)


if __name__ == '__main__':
    main()
