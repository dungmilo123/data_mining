#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (center, right, right, right, right, right, right),
    table.header([*Venue*], [*Train n*], [*Train share*], [*Test n*], [*Test share*], [*Train mean label*], [*Train worthwhile*]),
    [KR], [661], [26.5%], [151], [25.3%], [2.73], [73.2%],
    [CAV], [657], [26.3%], [221], [37.1%], [2.12], [54.3%],
    [LICS], [604], [24.2%], [187], [31.4%], [1.94], [52.3%],
    [ICLP], [456], [18.3%], [0], [0.0%], [2.94], [74.3%],
    [LPNMR], [116], [4.7%], [37], [6.2%], [3.14], [81.9%],
  ),
  caption: [Venue distribution and training-label statistics. ICLP appears 456 times in training but is absent from the 596 test papers; CAV and LICS are over-represented in test.],
) <tab:venues>