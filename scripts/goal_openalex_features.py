"""Extract approved OpenAlex aboutness metadata from confirmed frozen works.

No network or generation. Published OpenAlex Topics/Keywords are explicitly
user-approved external metadata, not permission for external LLM rating inference.
Keep legacy Concepts and Topics/Keywords separate for controlled ablations.
The legacy classifier's documented 0.32 cutoff removes low-confidence ancestors:
https://github.com/ourresearch/openalex-concept-tagging/tree/main/V3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reading_priority import data
from reading_priority.goal import features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identities', type=Path, default=ROOT / 'artifacts/goal3/references.json')
    parser.add_argument('--snapshot', type=Path, default=features.ABSTRACTS.parent)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/goal3/openalex-aboutness.json')
    args = parser.parse_args()
    identities = json.loads(args.identities.read_text())
    papers = list(data.load_papers(data.INPUTS['train.csv'], training=True).papers)
    papers += list(data.load_papers(data.INPUTS['test_formatted.csv']).papers)
    titles = {paper.id: paper.title for paper in papers}
    if {row['id']: row['title'] for row in identities['queries']} != titles:
        raise ValueError('confirmed identity cache differs from supplied titles')
    selected = identities['selected_responses']
    by_response = {}
    for wid, source in selected.items():
        by_response.setdefault(source['response'], set()).add(wid)
    concepts = {}
    topics_keywords = {}
    for filename, wanted in sorted(by_response.items()):
        path = args.snapshot / 'responses' / filename
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if any(selected[wid]['response_sha256'] != checksum for wid in wanted):
            raise ValueError(f'changed frozen response: {filename}')
        envelope = json.loads(raw)
        body = json.loads(envelope['body_text'])
        records = body.get('results', [body])
        for work in records:
            wid = str(work.get('id') or '').rstrip('/').rsplit('/', 1)[-1]
            if wid not in wanted:
                continue
            values = {}
            for concept in work.get('concepts') or []:
                cid = str(concept['id']).rstrip('/').rsplit('/', 1)[-1]
                score = float(concept['score'])
                if not cid.startswith('C') or not cid[1:].isdigit():
                    raise ValueError(f'invalid legacy concept ID: {cid}')
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f'invalid legacy concept score for {wid}')
                if score >= .32:
                    values[cid] = score
            concepts[wid] = values
            values = {}
            for category in ('topics', 'keywords'):
                for item in work.get(category) or []:
                    identifier = str(item['id'])
                    score = float(item['score'])
                    if not identifier or not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError(f'invalid {category} metadata for {wid}')
                    if score > 0:
                        values[f'{category[:-1]}:{identifier}'] = score
            topics_keywords[wid] = values
    payload = {'source': 'OpenAlex aboutness metadata, confirmed frozen Change 05 works',
               'license': 'CC0', 'concept_confidence_min': .32,
               'provenance_urls': {
                   'concepts': 'https://github.com/ourresearch/openalex-concept-tagging/tree/main/V3',
                   'topics': 'https://help.openalex.org/data/topics/',
                   'keywords': 'https://help.openalex.org/data/keywords/'},
               'identity_cache_sha256': hashlib.sha256(args.identities.read_bytes()).hexdigest(),
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'queries': identities['queries'],
               'concepts': {pid: concepts.get(identities['identities'].get(pid), {}) for pid in titles},
               'topics-keywords': {pid: topics_keywords.get(
                   identities['identities'].get(pid), {}) for pid in titles}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, sort_keys=True))
    temporary.replace(args.out)
    print(json.dumps({'out': str(args.out), 'coverage': {
        key: sum(bool(values) for values in payload[key].values())
        for key in ('concepts', 'topics-keywords')}, 'features': {
        key: len({feature for values in payload[key].values() for feature in values})
        for key in ('concepts', 'topics-keywords')}}))


if __name__ == '__main__':
    main()
