#figure(
  table(
    columns: (auto, 1fr, auto, auto, auto, auto),
    align: (center, left, right, right, right, right),
    table.header([*Ver.*], [*Method*], [*Cross-fit*], [*Q / R*], [*Selected test*], [*Public LB*]),
    [v1], [Title ensemble: Ridge, SVR, kNN, logistic regression], [0.6518], [0.5443 / 0.8155], [373 (62.6%)], [0.66185],
    [v2], [v1 + MiniLM MSE fine-tune (weight 2.5)], [0.6565], [0.5500 / 0.8151], [377 (63.3%)], [0.66478],
    [v3a], [v2 with ranking-loss fine-tune (fallback)], [0.6597], [0.5561 / 0.8115], [363 (60.9%)], [0.66804],
    [v3c], [v3a with three ranking fine-tunes (historical main; stale docs)], [0.6604], [0.5571 / 0.8118], [355 (59.6%)], [0.67141],
  ),
  caption: [Reference submissions recorded in each container's "score.json". Cross-fit is the shared 5-fold seed-42 protocol; public leaderboard values are external feedback on 298 rows and were not used for tuning.],
) <tab:models>