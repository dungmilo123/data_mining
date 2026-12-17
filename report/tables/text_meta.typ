#figure(
  table(
    columns: (28%, 16%, 16%, 40%),
    align: (left, right, right, left),
    table.header([*Field*], [*Train fill rate*], [*Test fill rate*], [*Characteristics / decision*]),
    [title], [100.0%], [100.0%], [mean 8.4 / 8.3 words],
    [venue], [100.0%], [100.0%], [5 train venues, 4 test venues (no ICLP)],
    [year], [100.0%], [100.0%], [train 2016--2026, test 2016--2025],
    [authors], [92.3%], [93.1%], [not used; no signal reported],
    [doi], [100.0%], [100.0%], [not used as a feature],
    [abstract (enriched)], [89.9%], [90.1%], [not used; text hurt in experiments],
    [keywords (enriched)], [93.5%], [95.0%], [not used; list-like text],
    [topics (enriched)], [74.1%], [68.0%], [not used; list-like text],
    [Exact duplicate titles in train], [5 groups / 14 rows], [---], [0 test titles exactly match a train title],
  ),
  caption: [Missingness and basic text/metadata characteristics of the raw competition CSVs and enriched copies. Fill rate is the share of non-empty values.],
) <tab:textmeta>