"""Report replay exclusively from immutable scientific outputs."""
from __future__ import annotations

import statistics
from .config import read_json
from .guards import no_predictive_fits
from .io import check_destination, publish


def formatted(value):
    return 'undefined' if value is None else f'{value:.6f}'


def mean_defined(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def detailed_evidence(shift, comparison, diagnostics):
    """Tables remain traceable to saved predictions/statistics; no fitting."""
    from .statistics import family_of
    lines = ['## Detailed shift and error evidence', '',
             '| Observable feature | Development mean/rate | Test mean/rate |', '|---|---:|---:|']
    for name in ('author_missing', 'doi_missing', 'author_overlap_any', 'author_overlap_count', 'title_length', 'year'):
        values = []
        for population in ('development', 'test'):
            histogram = shift['distributions'][name][population]
            values.append(sum(float(key) * count for key, count in histogram.items()) / sum(histogram.values()))
        lines.append(f'| {name} | {values[0]:.6f} | {values[1]:.6f} |')
    lines += ['', 'Development author overlap includes self; test overlap uses only the development author-token vocabulary. '
              'Overlap is not identity matching or a supervised feature.', '',
              '| Semantic region | Development papers | Test papers |', '|---|---:|---:|']
    for region, counts in sorted(shift['semantic_regions'].items()):
        lines.append(f"| {region} | {counts['development']} | {counts['test']} |")
    support = shift['semantic']
    threshold = support['development_support']['quantiles']['0.9']
    outside = sum(value > threshold for value in support['test_nearest']) / len(support['test_nearest'])
    lines += ['', f"Mean distinct-title nearest cosine distance: development-to-development "
              f"{support['development_support']['mean']:.6f}; test-to-development {support['test_support']['mean']:.6f}. "
              f"{outside:.2%} of test papers exceed the development 90th-percentile distance ({threshold:.6f}). "
              'Semantic region counts and this distance screen describe support, not conditional-label equivalence.', '',
              f"Density-weight median/p90/p99/max: {shift['density']['summary']['quantiles']['0.5']:.6f} / "
              f"{shift['density']['summary']['quantiles']['0.9']:.6f} / "
              f"{shift['density']['summary']['quantiles']['0.99']:.6f} / {shift['density']['summary']['max']:.6f}.", '',
              '### Paired effect variability', '',
              '| Geometry | Variant | Delta median | Delta sample SD | Worst delta |', '|---|---|---:|---:|---:|']
    for family, variants in comparison['summary']['families'].items():
        for variant in ('B1', 'B2', 'B3'):
            delta = variants[variant]['paired_delta']['score']
            lines.append(f"| {family} | {variant} | {delta['median']:+.6f} | {delta['sample_sd']:.6f} | {delta['min']:+.6f} |")
    consistency = comparison['summary']['ranking_consistency']
    lines += ['', f"Cross-partition mean Kendall tau: {formatted(consistency['mean_kendall_tau'])}; "
              f"mode ranking {' > '.join(consistency['mode_ranking'])} in {consistency['mode_count']}/15 partitions. "
              'This is descriptive stability across overlapping populations, not independent evidence.', '',
              '### Inclusion calibration (the shared p head)', '',
              '| Geometry | Mean AUC | Mean log loss | Mean Brier | Mean ECE |', '|---|---:|---:|---:|---:|']
    for family in ('test-aware', 'matched', 'general'):
        rows = [r for r in diagnostics['partitions'] if family_of(r['id']) == family]
        means = [mean_defined([r['inclusion'][key] for r in rows]) for key in ('roc_auc', 'log_loss', 'brier')]
        means.append(mean_defined([r['inclusion']['reliability']['ece'] for r in rows]))
        lines.append(f"| {family} | {' | '.join(formatted(v) for v in means)} |")
    lines += ['', 'The inclusion probabilities are identical across all four variants; these are not extra classifier comparisons. '
              'Slope/intercept and reliability bins are diagnostic-only in `diagnostics.json`.', '',
              '### Test-aware gain calibration and pair ordering', '',
              '| Score | Calibration population | Mean MAE | Mean residual | Mean slope | Mean distinct-label pair accuracy |',
              '|---|---|---:|---:|---:|---:|']
    diagnostic_rows = [r for r in diagnostics['partitions'] if family_of(r['id']) == 'test-aware']
    for score in ('g', 'c', 'e'):
        population = 'positive_only' if score == 'c' else 'all'
        calibration = [r['gain_calibration'][score][population] for r in diagnostic_rows]
        values = [mean_defined([r[field] for r in calibration]) for field in ('mae', 'mean_residual')]
        values.append(mean_defined([r['line']['slope'] for r in calibration]))
        values.append(mean_defined([r['ordering'][score]['pairwise_accuracy']['value'] for r in diagnostic_rows]))
        lines.append(f"| {score} | {population} | {' | '.join(formatted(v) for v in values)} |")
    lines += ['', 'Conditional c has a positive-only target population: its MAE is not directly comparable with all-paper g/e MAE. '
              'Pair accuracy excludes equal-label pairs and awards prediction ties 0.5. Full decile tables, calibration intercepts and residual strata are retained.', '',
              '### Selection errors and high-value recall', '',
              '| Geometry | Variant | Rating-1 inclusions (appearances) | Rating 2/3/4/5 exclusions (appearances) | Mean high-value recall |',
              '|---|---|---:|---|---:|']
    for family in ('test-aware', 'matched', 'general'):
        rows = [r for r in comparison['partitions'] if family_of(r['id']) == family]
        for variant in ('A', 'B1', 'B2', 'B3'):
            error = [r['variants'][variant]['errors'] for r in rows]
            counts = [sum(e['false_exclusions'][str(y)] for e in error) for y in range(2, 6)]
            recall = mean_defined([e['high_value_recall']['value'] for e in error])
            lines.append(f"| {family} | {variant} | {sum(e['rating1_false_inclusions'] for e in error)} | "
                         f"{' / '.join(map(str, counts))} | {formatted(recall)} |")
    lines += ['', 'Counts are paper appearances in five overlapping partitions, not unique-paper counts. '
              'B1 preserves A selection errors exactly. B2 and B3 share selection errors exactly. '
              'Undefined stratum denominators retain explicit reasons in the saved JSON.', '',
              '| Test-aware venue | A worthwhile recall | B3 worthwhile recall | A high-value recall | B3 high-value recall |',
              '|---|---:|---:|---:|---:|']
    rows = [r for r in comparison['partitions'] if family_of(r['id']) == 'test-aware']
    for venue in ('cav', 'lics', 'kr', 'lpnmr'):
        cells = []
        for field in ('worthwhile_recall', 'high_value_recall'):
            for variant in ('A', 'B3'):
                cells.append(mean_defined([r['variants'][variant]['strata']['venue'][venue][field]['value'] for r in rows]))
        lines.append(f"| {venue} | {' | '.join(formatted(v) for v in cells)} |")
    lines += ['', '| Test-aware stratum | A worthwhile recall | B3 worthwhile recall | A high-value recall | B3 high-value recall |',
              '|---|---:|---:|---:|---:|']
    for kind, groups in [('support_tercile', range(3)), ('cluster', range(8))]:
        for group in groups:
            cells = []
            for field in ('worthwhile_recall', 'high_value_recall'):
                for variant in ('A', 'B3'):
                    cells.append(mean_defined([r['variants'][variant]['strata'][kind][str(group)][field]['value'] for r in rows]))
            lines.append(f"| {kind}:{group} | {' | '.join(formatted(v) for v in cells)} |")
    lines += ['', '### Ordering and mask changes', '',
              '| Geometry | Mean B1/A rank Spearman (fixed mask) | Mean B2/A Jaccard | Mean additions/removals |',
              '|---|---:|---:|---:|']
    for family in ('test-aware', 'matched', 'general'):
        rows = [r for r in diagnostics['partitions'] if family_of(r['id']) == family]
        rank = mean_defined([r['fixed_mask_B1_vs_A']['rank_spearman']['value'] for r in rows])
        jaccard = statistics.mean(r['fixed_order_B2_vs_A']['jaccard'] for r in rows)
        added = statistics.mean(len(r['fixed_order_B2_vs_A']['added']) for r in rows)
        lines.append(f'| {family} | {formatted(rank)} | {jaccard:.6f} | {added:.2f} |')
    lines += ['', 'Venue, KMeans cluster and frozen support-tercile error/residual tables are in the comparison/diagnostics JSON. '
              'These conditional-on-global-mask rates are not separate competition scores.', '',
              '### Bootstrap composition sensitivity (B3 minus A)', '',
              '| Partition | Mean resampled N | Delta p2.5 | Delta p97.5 |', '|---|---:|---:|---:|']
    for row in diagnostics['partitions']:
        bootstrap = row['bootstrap']
        low, high = bootstrap['intervals']['B3']['delta_percentiles']
        lines.append(f"| {row['id']} | {bootstrap['mean_resampled_n']:.2f} | {low:+.6f} | {high:+.6f} |")
    lines += ['', 'These paired union-of-distinct-paper resamples are non-independent within-partition diagnostics, '
              'never qualification evidence. B1/B2 intervals are also saved.', '',
              '### Nondeployable oracle headroom', '',
              '| Geometry | Mean oracle order, A mask | Mean oracle selection, fixed g order |', '|---|---:|---:|']
    for family in ('test-aware', 'matched', 'general'):
        rows = [r for r in diagnostics['partitions'] if family_of(r['id']) == family]
        order = statistics.mean(r['oracles']['fixed_mask_order']['A']['score'] for r in rows)
        selection = statistics.mean(r['oracles']['fixed_order_selection']['g']['score'] for r in rows)
        lines.append(f'| {family} | {order:.6f} | {selection:.6f} |')
    lines += ['', 'Oracles use reporting truth and are conditional, nondeployable, nonadditive bounds. They cannot tune or qualify.', '',
              '### Deterministic representative errors', '']
    first = diagnostics['partitions'][0]
    truth = comparison['partitions'][0]['truth']
    for variant in ('A', 'B3'):
        examples = first['examples'][variant]
        for category, ids in examples.items():
            lines.append(f"- {first['id']} {variant} {category}: "
                         + (', '.join(f'{i} (rating {truth[i]})' for i in ids) or 'none'))
    lines.append('')
    return lines


def render_report(config, protocol, shift, matching, reliability, comparison, diagnostics, decision):
    lines = ['# Change 11 — validation reliability and conditional priority', '',
             f"Protocol: `{protocol['identity']}`. Private performance is **unknown**.", '',
             '## Observable shift (label-free)', '',
             'Population: 2,196 development and 596 test papers; zero reserved-final analytical rows.', '',
             '| Domain variant | Grouped OOF AUC | Log loss |', '|---|---:|---:|']
    for name, row in shift['domain'].items():
        lines.append(f"| {name} | {row['auc']:.6f} | {row['log_loss']:.6f} |")
    lines += ['', f"Density effective sample size: **{shift['density']['ess']:.2f}/2196**; "
              f"clipped fraction {shift['density']['clipped_fraction']:.4f}. Odds are clipped at the 99th percentile and mean-normalized; they never weight a predictive fit.",
              '', 'Feature imbalance SMDs (development minus test):', '',
              *[f'- {key}: {value}' for key, value in shift['standardized_differences'].items()], '',
              'Full venue/year/venue-year, missingness, author-token overlap, PCA, nearest-neighbour support, '
              'cluster counts and C-sensitivity evidence: the frozen partition namespace’s `shift.json`. '
              'Author overlap is diagnostic, not an author-aware predictor. Pooled PCA/KMeans explicitly use visible test covariates.', '',
              'These are observations about X. P(Label|X) and Public/Private membership remain unmeasured; even low domain AUC cannot establish equal hidden-label behaviour.', '',
              '## Test-aware matching', '',
              'Five outer partitions contain 298 validation / 1,898 training papers; each has three 298 / 1,600 inner partitions. '
              'Venue quotas remain CAV 109, LICS 94, KR 76, LPNMR 19, ICLP 0; all eligible ICLP papers remain in training. '
              'Year quotas are exact under the recorded merge level; title groups remain intact. '
              'Weights and largest-remainder year targets are label-blind and frozen.', '',
              '| Outer | Selected-vs-test AUC | Band | Mean nearest-test-to-selected distance |', '|---|---:|---|---:|']
    for row in matching['partitions']:
        if '-inner-' not in row['id']:
            lines.append(f"| {row['id']} | {row['domain']['test']['auc']:.6f} | {row['band']} | {row['test_to_selected_nearest']['mean']:.6f} |")
    lines += ['', f"Outer validation union: **{matching['outer_overlap']['union']} unique papers** in "
              f"{matching['outer_overlap']['paper_appearances']} appearances. Pairwise overlaps, once-only counts, 36 SMDs, selected-vs-training domain diagnostics and nearest coverage are in `matching.json`.", '',
              'These are overlapping sensitivity partitions, not independent holdouts or fresh confirmations. '
              'Exact quota matching does not remove semantic support limitations; every strong/moderate/limited band is descriptive, never a promotion gate.', '',
              '## A-only reliability, reported before conditional outer evidence', '',
              '| Geometry | Mean score | Sample SD | Min–max |', '|---|---:|---:|---|']
    for family, values in reliability['summary']['families'].items():
        row = values['A']['metrics']['score']
        lines.append(f"| {family} | {row['mean']:.6f} | {row['sample_sd']:.6f} | {row['min']:.6f}–{row['max']:.6f} |")
    sd = reliability['summary']['families']['test-aware']['A']['metrics']['score']['sample_sd']
    lines += ['', f"The test-aware A score sample SD is {sd:.6f}. The historical +0.003–+0.005 gains "
              f"are {'smaller than' if sd > .005 else 'not uniformly smaller than'} this composition spread. "
              'Between-partition A dispersion is context, not an uncertainty interval for a paired model effect. '
              'The new construction adds observable-population sensitivity evidence, not an independent estimate of Private performance. '
              'Historical matched/general evaluations remain references with selection exposure.', '',
              'The optional 596-paper simulation is omitted: the primary 298-paper spread is directly measured, while a 1,600-training simulation adds a confound. See `simulation-omission.json`.', '',
              '## Conditional gain: ordering versus selection', '',
              '| Geometry | Variant | Q | R | Score | Paired score delta | Positive folds |', '|---|---|---:|---:|---:|---:|---:|']
    for family, values in comparison['summary']['families'].items():
        for variant, record in values.items():
            metric, delta = record['metrics'], record['paired_delta']['score']
            lines.append(f"| {family} | {variant} | {metric['q']['mean']:.6f} | {metric['r']['mean']:.6f} | "
                         f"{metric['score']['mean']:.6f} | {delta['mean']:+.6f} | {delta['positive']}/5 |")
    lines += ['', 'B1 is ordering-only (A mask), B2 selection-only (raw-g order), and B3 combines both. '
              'All select exactly 209/298; exclusions have priority zero. Conditional parameters are selected only by inner B3 scores and sealed before new outer scoring. '
              'The nested sensitivity stream cannot rescue a failing fixed-deployment stream.', '',
              f"Sealed deployment conditional configuration: `{comparison['partitions'][0]['conditional_parameters']}`.", '',
              f"Actual unique predictive fits: {comparison['predictive_fit_count']} (cap 135). No encoder runs or predictive calibration fits.", '',
              '### Conditional versus unconditional predictive signal', '',
              '| Geometry | Score | Mean positive-only Spearman | Evaluable partitions |', '|---|---|---:|---:|']
    from .statistics import family_of
    for family in ('test-aware', 'matched', 'general'):
        for score in ('g', 'c', 'e'):
            values = [r['ordering'][score]['positive_only_spearman']['value'] for r in diagnostics['partitions']
                      if family_of(r['id']) == family and r['ordering'][score]['positive_only_spearman']['value'] is not None]
            mean = f'{statistics.mean(values):.6f}' if values else 'undefined'
            lines.append(f'| {family} | {score} | {mean} | {len(values)} |')
    lines += ['', '### Test-aware per-outer nested sensitivity (nonqualifying)', '',
              '| Variant | Mean score | Mean paired delta | Positive partitions |', '|---|---:|---:|---:|']
    for variant in ('A', 'B1', 'B2', 'B3'):
        rows = comparison['nested_sensitivity']
        scores = [r['variants'][variant]['metrics']['score'] for r in rows]
        deltas = [r['variants'][variant]['metrics']['score'] - r['variants']['A']['metrics']['score'] for r in rows]
        lines.append(f'| {variant} | {statistics.mean(scores):.6f} | {statistics.mean(deltas):+.6f} | {sum(d > 1e-12 for d in deltas)}/5 |')
    lines += ['', 'The full predictive-signal evidence is in `diagnostics.json`: raw g/c/e decile calibration and residuals; '
              'conditional c calibration on positives versus all-paper diagnostics; inclusion AUC/log loss/Brier/ECE/slope/intercept; '
              'positive-only average-rank Spearman; distinct-label pair accuracy; fixed-mask rank changes and fixed-order additions/removals; '
              'rating-wise errors, high-value recall, venue/cluster/support strata and deterministic examples. Undefined denominators carry reasons. '
              'Better calibration or correlation alone cannot promote a model.', '',
              'Paired grouped bootstrap uses 2,000 replicates, seed 20261111, and the union of distinct papers from resampled title groups. '
              'Both variants use the same sets. Mean resampled N and percentile intervals are saved per partition. '
              'They are non-independent composition diagnostics, not Private confidence intervals or qualification evidence. '
              'Oracle order/selection bounds are nondeployable and nonqualifying.', '',
              *detailed_evidence(shift, comparison, diagnostics),
              '## Recommendation', '',
              f"**{decision['outcome']} — {decision['variant']}**. {decision['reason']}.", '',
              ('The measured ordering-only, selection-only and combined effects do not justify the added conditional-model complexity.'
               if decision['outcome'] == 'retain-incumbent' else
               'The sole recommended variant clears every predeclared engineering safeguard; Private improvement remains unproven.'), '',
              'All gates were frozen before outcomes: +0.008 test-aware mean, 4/5 positive, positive median, '
              'mean at least one paired-delta sample SD, matched/general and worst-fold safeguards, CAV/LICS recall, '
              'overall/per-venue high-value exclusions, complete decomposition and clean reproduction. '
              'Decision precedence is B3, then B1/B2 by test-aware mean with the 0.001 B1 simplicity tie. '
              'The evidence determines whether complexity is justified; a sub-material or unsafe advantage is retained as a negative result.', '',
              '## Reproduction and limits', '',
              'Commands from the repository root (each output namespace is immutable):', '', '```bash',
              'uv sync --frozen',
              'RUN=artifacts/change11/replay-v1', 'PARTITIONS=artifacts/change11/replay-partitions-v1',
              'WORKDIR=/tmp/opencode/change11-replay-v1']
    for stage in ('prepare', 'audit-shift', 'build-partitions', 'audit-partitions', 'freeze-partitions',
                  'fit-conditional', 'tune-conditional', 'reliability', 'compare', 'diagnose',
                  'reproduce', 'qualify', 'report', 'verify'):
        suffix = ' --workdir "$WORKDIR"' if stage == 'reproduce' else ''
        lines.append(f'uv run --frozen python scripts/reliability.py {stage} --run "$RUN" --partitions "$PARTITIONS"{suffix}')
    lines += ['```', '', 'Exact command arrays and logs are retained in execution/check/reproduction receipts. '
              'Clean reproduction uses a fresh relocated locked environment, no copied Change 11 partitions/predictions/decisions, '
              'and only authenticated historical BGE/utility assets. Memberships, fresh fits, metrics, diagnostics and projected gates/decision must match. '
              'This is a same-host locked-runtime reproduction, not a cross-hardware claim.', '',
              'No CSV, Kaggle action, automatic incumbent replacement, new final evaluation or automatic Change 12 is produced. '
              'The consumed final journal and historical evidence are preservation-checked. Stop at human review. Private performance is unknown.', '']
    return '\n'.join(lines)


def report(config, protocol, run, partitions):
    with no_predictive_fits():
        documents = [read_json(partitions / name) for name in ('shift.json', 'matching.json')]
        documents += [read_json(run / name) for name in ('reliability.json', 'comparison.json', 'diagnostics.json')]
        decision = read_json(run / 'recommendation.json')
        text = render_report(config, protocol, *documents, decision)
        path = run / 'report.md'
        check_destination(path, run, must_be_new=False)
        if path.exists() and path.stat().st_nlink != 1:
            raise ValueError('report cache aliases are forbidden')
        if path.exists():
            if path.read_text(encoding='utf-8') != text:
                raise ValueError('report replay drift')
        else:
            publish(path, text.encode('utf-8'), run)
    return {'state': 'report-complete', 'predictive_fits': 0, 'encodes': 0}
