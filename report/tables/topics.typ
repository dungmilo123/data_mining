#figure(
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.header([*Title topic pattern*], [*Matches*], [*Share of train*], [*Mean label*], [*Worthwhile*]),
    [Explainable AI], [5], [0.2%], [4.80], [100.0%],
    [Neural / deep learning], [61], [2.4%], [4.23], [95.1%],
    [Machine learning], [38], [1.5%], [3.61], [89.5%],
    [Answer set / logic programming], [297], [11.9%], [3.61], [90.9%],
    [Probabilistic reasoning], [137], [5.5%], [3.37], [88.3%],
    [Planning / agents], [103], [4.1%], [2.64], [76.7%],
    [Verification / synthesis], [330], [13.2%], [2.21], [61.2%],
  ),
  caption: [Training-label signal of simple keyword patterns matched on the title (case-insensitive regular expressions). A title can match several patterns; these are descriptive, not model features.],
) <tab:topics>