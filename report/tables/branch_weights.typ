#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, right, left),
    table.header([*Component*], [*Weight*], [*Training / features*]),
    [#raw("tfidf_ridge")], [15.57%], [Word (1--2) and char\_wb (3--5) TF-IDF Ridge (alpha 10) on estimated gain],
    [#raw("minilm_venue_rank")], [28.68%], [MiniLM-L6 pairwise ranker on ``venue | title''; seed 137, boundary bonus 1.5],
    [#raw("mpnet_svr")], [14.39%], [MPNet RBF-kernel SVR on frozen title vectors; C 1.2, epsilon 0.045],
    [#raw("specter2_dual_svr")], [13.73%], [SPECTER2 dual-kernel SVR (55% proximity, 45% regression; bonus 0.45); C 2.5, epsilon 0.02],
    [#raw("bge_small_rank")], [27.63%], [BGE-small pairwise ranker on title; seed 42, boundary bonus 0.9],
  ),
  caption: [Ensemble components and weights in ``khoalemodel_pair_l2/config.json'' (sum 1.0). Both neural rankers average epochs 3 and 4 after four training epochs with AdamW, learning rate 4e-5, batch 48 and a pairwise logistic loss.],
) <tab:branchweights>