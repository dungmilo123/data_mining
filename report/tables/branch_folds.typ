#figure(
  text(size: 8.5pt)[
    #table(
      columns: (auto, auto, auto, auto, auto),
      align: (left, center, center, right, right),
      table.header([*Protocol*], [*Fold*], [*Weights (%)*], [*Fraction*], [*Pairs*]),
      [Grouped], [1], [19.4, 25.6, 12.9, 14.3, 27.8], [0.62], [505559],
      [Grouped], [2], [12.4, 25.3, 13.8, 21.1, 27.4], [0.61], [505559],
      [Grouped], [3], [17.8, 21.6, 10.7, 11.4, 38.5], [0.63], [505372],
      [Grouped], [4], [21.5, 21.0,  1.0, 24.5, 32.0], [0.61], [505351],
      [Grouped], [5], [19.8, 25.5, 10.2, 14.3, 30.2], [0.62], [506108],
      [Venue-matched], [1], [24.7, 20.9,  8.4, 15.6, 30.4], [0.70], [460264],
      [Venue-matched], [2], [16.3, 29.0, 12.1, 18.1, 24.5], [0.63], [461924],
      [Venue-matched], [3], [14.0, 24.1, 10.4, 19.0, 32.4], [0.64], [458102],
      [Venue-matched], [4], [13.7, 21.2, 19.9, 18.3, 26.9], [0.66], [457732],
      [Venue-matched], [5], [18.5, 18.5, 12.0, 20.4, 30.7], [0.67], [459506],
    )
  ],
  caption: [Outer-fold refits recorded in ``confirm.json'' and ``matched.json''. Weight column order is TF-IDF Ridge, MiniLM ranker, MPNet SVR, SPECTER2 SVR, BGE-small ranker.],
) <tab:branchfolds>