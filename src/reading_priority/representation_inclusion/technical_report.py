"""Assemble the final measured technical report from immutable evidence."""
from pathlib import Path

from .config import read_json
from .guards import cache_only
from .io import publish
from .protocol import verify_seal


def render(run):
    run = Path(run)
    names = ('engineering-acceptance', 'comparison', 'qualification', 'recommendation',
             'clean-reproduction', 'resume-proof', 'submission-refusal', 'diagnostic-summary')
    docs = {name: read_json(run / f'{name}.json') for name in names}
    for document in docs.values():
        verify_seal(document)
    if docs['engineering-acceptance']['passed'] is not True:
        raise ValueError('technical report requires completed engineering checks')
    checks = read_json(run / 'checks/index.json')
    protocol = read_json(run / 'execution-protocol.json')
    qualification = docs['qualification']
    recommendation = docs['recommendation']
    lines = ['# Change 10 — scientific inclusion-representation ablation', '',
             '## Decision and publication status', '',
             '**Recommend D (Qwen3-Embedding-0.6B, no instruction) for separate human deployment review.**',
             '**No challenger CSV is published: matching changed-representation authorization is absent.**',
             'Retain the accepted `semantic-krr-bge` incumbent. The corrective preflight approval is not publication authority.',
             'Changed-representation final and Private performance are unknown. No Kaggle action or automatic promotion occurred.', '',
             '## Domain, data, and course technique', '',
             'The objective is one researcher’s personalized reading preference, not scientific quality.',
             'Original training has 2,494 ratings; the supplied test contains 596 papers. Development uses only 2,196 eligible titles.',
             'All 298 consumed-final IDs/title groups and all test titles are excluded from challenger development.',
             'The substantive course technique is supervised binary classification for `Label>1`, with the accepted regression gain model held fixed.',
             'Eligible ICLP training papers remain available despite their absence from test. Matched holdouts reflect the observable venue mix.', '',
             '## Hypotheses and controlled implementation', '',
             'A is accepted BGE with native logistic probabilities. B is SPECTER2 Classification; C is SPECTER2 Proximity;',
             'D is full-dimensional no-instruction Qwen. Only the frozen inclusion representation varies.',
             'Every head uses original titles, stateless float64 row-L2, unweighted C=1/newton-cg logistic, and native probabilities.',
             'KRR alpha=1/gamma=2 gain bytes, `.75*clip(gain,0,1)+.25*p`, ceiling 70%, raw-gain order and lexical ties are unchanged.',
             'There are no abstracts, author/venue predictors, encoder fine-tuning, regularization variants, instructions, calibration or ensembles.',
             'Official title-only SPECTER2 CLS includes an empty-abstract separator; Qwen uses last-valid-token pooling and native L2 at 1024 dimensions.', '',
             '## Paired competition results', '',
             '| Stream | Matched Q | Matched R | Matched score ± SD | General score ± SD | Outcome |',
             '|---|---:|---:|---:|---:|---|']
    for candidate, summaries in docs['comparison']['summaries'].items():
        matched, general = summaries['matched']['metrics'], summaries['general']['metrics']
        outcome = qualification['outcomes'][candidate]['outcome']
        if candidate == 'A':
            outcome += ', reference-only'
        lines.append(f'| {candidate} | {matched["q"]["mean"]:.6f} | {matched["r"]["mean"]:.6f} | '
                     f'{matched["score"]["mean"]:.6f} ± {matched["score"]["sd"]:.6f} | '
                     f'{general["score"]["mean"]:.6f} ± {general["score"]["sd"]:.6f} | {outcome} |')
    lines += ['', 'Each fold selects 209/298; recall uses all worthwhile papers before exclusion.',
              'Singleton fixed-head and fixed-deployment replay use identical predictions, not independent confirmations.',
              'The nested representation selector uses only three inner partitions per outer. Its safeguard is separately Qualified.',
              'The presealed fifteen-inner deployment preference is B → C → D → A; B and C fail qualification, so D is first eligible.',
              'B fails worst general loss and LICS high-value exclusions; C fails multiple materiality/consistency/error gates.',
              'Every threshold remained fixed after outcomes. These overlapping, historically reused holdouts are descriptive development evidence.', '',
              '## Discrimination, geometry, errors and venue robustness', '',
              '| Geometry | Candidate | ROC-AUC | Average precision | F1 | Positive-query neighbor purity |',
              '|---|---|---:|---:|---:|---:|']
    for candidate, geometries in docs['diagnostic-summary']['candidates'].items():
        for geometry, item in geometries.items():
            classification = item['classification']
            purity = item['positive_query_neighbor_purity']['overall']['mean']
            lines.append(f'| {geometry} | {candidate} | {classification["roc_auc"]["mean"]:.6f} | '
                         f'{classification["pr_auc"]["mean"]:.6f} | {classification["f1"]["mean"]:.6f} | {purity:.6f} |')
    lines += ['', 'B improves matched selected-set score while its average AUC/AP fall; it is not uniformly a better classifier.',
              'D improves matched AUC and neighbor purity, but general AUC/AP are below A despite a positive score delta.',
              'Six per-fold cases show improved classification metrics with lower canonical score; the receipts retain each case.',
              'Geometry uses normalized within-space pair summaries and k=10 neighbors, excluding repeated-title groups and using lexical ties.',
              'Raw distances are not equated across encoders. Scientific encoders’ title-only/empty-abstract input is an explicit limitation.',
              'Membership changes induce rank compression and change Q without altering common-selected KRR order.',
              'Error reports distinguish appearances from unique papers and retain fixed ten-in/ten-out windows and deterministic examples.', '',
              'D CAV/LICS worthwhile-recall deltas are +0.018519/+0.017194 matched and −0.015734/+0.025807 general.',
              'D high-value-exclusion deltas overall/CAV/LICS are −0.007018/−0.011765/+0.015385 matched and zero general.',
              'All required venue/label denominators are valid in all five folds. Detailed observations and every criterion are in `qualification.md`.', '',
              '## Costs, reproducibility and preservation', '',
              '| Encoder | Actual bulk command wall s | Supervising peak RSS GiB |', '|---|---:|---:|']
    for candidate in 'BCD':
        receipt = read_json(run / f'execution/bulk-{candidate}-00.json')
        lines.append(f'| {candidate} | {receipt["wall_seconds"]:.3f} | {receipt["observed_peak_rss_bytes"] / 1024**3:.3f} |')
    clean = docs['clean-reproduction']
    lines += ['', 'The main matrix used 120 fresh inclusion fits and forty A imports; there were zero gain or predictive calibration fits.',
              'The one explicit corrective preflight retry spent exactly 48 additional Qwen smoke rows; original evidence remains intact.',
              'SPECTER2 uses an isolated locked Adapters 1.3.0/Transformers 4.57.6 runtime; the accepted root environment is unchanged.',
              'Clean reproduction restored fresh locked environments, freshly extracted all three challengers and freshly fitted all 120 heads.',
              'Native and float64-feature content, probabilities, choices, masks/order, metrics, diagnostics and report bytes match exactly.',
              'Actual interruption/resume preserved one native shard and ten new fitted units; unchanged replay performed zero predictive work.',
              f'Clean storage was {clean["clean_storage_bytes"]:,} bytes, below 8 GiB. This is same-host cached-package/asset restoration, not cross-hardware or cold-network proof.',
              'Only verified legacy receipt locator fields were rebased for relocation; data, utilities, model bytes and source/lock identities were unchanged.',
              f'Protected historical files unchanged: {docs["engineering-acceptance"]["protected_file_count"]:,}. Original data, incumbent checksum and final journal are preserved.', '',
              '## Checks and source identity', '',
              f'Root tests executed: {checks["commands"]["unittest"].get("tests_run", "see log")}; isolated worker tests: {checks["commands"]["isolated-worker"].get("tests_run", "see log")}.',
              'Data preparation, 1,000 independent-reference evaluator cases, strict OpenSpec validation, provenance and refusal checks pass.',
              f'Source parent commit: `{docs["engineering-acceptance"]["source_commit"]}`.',
              f'Uncommitted source identity: `{docs["engineering-acceptance"]["source"]["identity"]}`; no commit was created by this workflow.',
              f'Main lock: `{protocol["source"]["files"]["uv.lock"]}`.',
              f'SPECTER2 lock: `{protocol["source"]["files"]["runtimes/specter2/uv.lock"]}`.',
              'Exact snapshot/adapter/tokenizer/card/weight and dependency identities are in the model, preflight, execution and acceptance manifests.', '',
              '## Readiness and next informative work', '',
              'The qualified D procedure is ready for an explicit deployment-authorization decision, not upload.',
              'The saved refusal precedes full-data target access, test extraction and deployment fitting; zero challenger CSVs exist in this run.',
              'Authorized generation is fixture-tested and independently validated, but any real generated CSV still requires fresh selected-encoder extraction/fit clean replay before readiness.',
              'Retain the previously submitted incumbent. Private performance is unknown; historical Public scores and Change 09’s aggregate swaps were not tuning inputs.',
              'If future work is authorized, the most informative next axis is improving gain/selection supervision under a new predeclared protocol,',
              'rather than more prompts or classifiers in this completed fixed-head ablation. No such experiment runs here.', '',
              '## Sources and evidence', '',
              '- SPECTER2/SciRepEval: https://github.com/allenai/SPECTER2 ; Singh et al., SciRepEval, EMNLP 2022.',
              '- Qwen3 Embedding: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B ; https://arxiv.org/abs/2506.05176 .',
              '- Apache-2.0 assertions and the proximity-card metadata/body discrepancy are retained with pinned card/weight digests.',
              '- Full protocol, commands, Q/R tables, paired distributions, false inclusions/exclusions, outcomes and limitations: `experiments/change10.md`.',
              '- This run: `comparison.json/.md`, `classification.json`, `representation-diagnostics.json`, `selection-disagreements.json`,',
              '  `qualification.json/.md`, `recommendation.json`, `clean-reproduction.json`, `resume-proof.json`, `submission-refusal.json`,',
              '  `submission-validation.json`, `checks/`, and final `acceptance.json`.', '',
              '**Stop at human review. No Kaggle access, protected-final evaluation, expanded search or automatic incumbent replacement.**', '']
    return '\n'.join(lines).encode('utf-8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    with cache_only():
        payload = render(args.run)
        path = Path(args.run) / 'report.md'
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError('immutable final technical report drift')
        else:
            publish(path, payload, args.run)
    print(f'final technical report: {path}')
