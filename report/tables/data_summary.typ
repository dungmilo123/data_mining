#figure(
  table(
    columns: (1fr, auto),
    align: (left, right),
    table.header([*Quantity*], [*Value*]),
    [Training papers / test papers], [2494 / 596],
    [Worthwhile training papers (Label \> 1)], [1591 (63.8%)],
    [Normalized duplicate title groups in train], [6 groups, 16 rows],
    [Duplicate groups with conflicting labels], [2],
    [Non-paper rows (is\_paper == false)], [90 train / 17 test],
    [Labels among non-paper training rows], [1: 85, 2: 1, 3: 2, 4: 1, 5: 1],
    [Enriched CSV columns (train / test)], [46 / 45],
    [Local metric: recommend everything (train)], [0.530 (Q 0.360, R 1.000)],
    [Local metric: perfect order over all papers (train)], [0.591 (Q 0.420, R 1.000)],
    [Local metric: perfect selection + order (train)], [0.759 (Q 0.611, R 1.000)],
  ),
  caption: [Data-quality summary computed from the committed CSV files, and reference metric values computed on all 2,494 training rows.],
) <tab:datasummary>