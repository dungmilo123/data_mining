#figure(
  text(size: 9pt)[
    #table(
      columns: (22%, 38%, 10%, 9%, 9%, 12%),
      align: (left, left, right, right, right, right),
      table.header([*Protocol*], [*Setting*], [*Score*], [*Q*], [*R*], [*Mean selected*]),
      [Development cross-fit], [L2 0.05, cutoff tuned], [0.66062], [0.5513], [0.8250], [n/a],
      [Development], [L2 0.05, fixed 64%], [0.65696], [0.5502], [0.8152], [319.0],
      [Grouped-title nested], [L2 0.05, learned weights/fraction], [0.65789], [0.5587], [0.8001], [308.0],
      [Grouped-title nested], [equal weights 0.2, learned cutoff], [0.65555], [0.5642], [0.7825], [300.2],
      [Grouped-title nested], [L2 0.04 baseline], [0.65760], [0.5595], [0.7976], [307.0],
      [Venue-matched nested], [L2 0.05, learned weights/fraction], [0.62214], [0.4943], [0.8400], [393.0],
      [Venue-matched nested], [equal weights 0.2, learned cutoff], [0.62004], [0.4893], [0.8474], [399.6],
      [Venue-matched nested], [L2 0.04 baseline], [0.62238], [0.4944], [0.8406], [393.0],
    )
  ],
  caption: [Evaluation results for ``khoalemodel_pair_l2'' from its committed JSON files. The development cross-fit uses fold predictions from models trained without the scored fold, but the ensemble weights and selection rule were fitted on all development folds; the grouped-title and venue-matched protocols refit weights and selection inside each outer split and are the fairer comparisons. Mean selected is the mean number of positive priorities per held-out fold (about 499 rows for grouped-title folds, 596 rows for venue-matched draws).],
) <tab:brancheval>