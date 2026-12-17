#figure(
  text(size: 8pt)[
    #set par(justify: false)
    #table(
      columns: (16%, 22%, 12%, 14%, 8%, 28%),
      align: (left, left, right, right, right, left),
      table.header([*Date*], [*Method*], [*Score*], [*Delta*], [*Public*], [*Status*]),
      [2026-11-09], [title-emb\_ensemble (v1)], [0.6518], [—], [0.66185], [kept (baseline)],
      [2026-11-09], [mse-ft-minilm\_ensemble (v2)], [0.6565], [+0.0047], [0.66478], [kept],
      [2026-11-10..11], [rank-ft-minilm\_ensemble (v3a)], [0.6597], [+0.0032], [0.66804], [kept (fallback; previous best)],
      [2026-11-11], [mse+rank-ft (v3b)], [0.6574], [−0.0023], [—], [dropped (old backup only)],
      [2026-11-11], [rank-ft-boundary-b2], [0.6570 / 0.6579], [−0.0027 / −0.0018], [—], [dropped],
      [2026-11-11], [rank-ft-seed-s100], [0.6576 / 0.6577], [−0.0021 / −0.0020], [—], [kept (v3c component)],
      [2026-11-11], [rank-ft-bge-small], [0.6590 / 0.6592], [−0.0007 / −0.0005], [—], [kept (v3c component)],
      [2026-11-11], [rank-ft-3avg\_ensemble (v3c)], [0.6604], [+0.0007], [0.67141], [best (historical main; stale log)],
      [2026-11-11], [setfit-contrastive], [0.6426 / 0.6508], [−0.0171 / −0.0089], [—], [dropped],
      [2026-11-11], [no-publication-status], [0.6583], [−0.0013], [—], [dropped (neutral; column kept)],
      [2026-11-11], [rank-ft-bge-base-freeze8], [0.6572 / 0.6606], [−0.0025 / +0.0009], [—], [dropped (+0.0002 vs v3c)],
      [2026-11-11], [v3c-plus-more], [0.6592–0.6595], [−0.0005 to −0.0002], [—], [dropped],
      [2026-11-11], [title-abstract-ridge], [0.6610], [+0.0013], [—], [dropped (+0.0006 vs v3c, noise)],
      [2026-11-11], [rank-ft-more-seeds], [0.6559 / 0.6544 / 0.6589], [−0.0038 / −0.0053 / −0.0008], [—], [dropped (blend Spearman up, score not)],
    )
  ],
  caption: [Rows with a numeric score in the append-only "method-log.md". Dashes are left as recorded; deltas are against the best method at the time, and the project notes place the noise level of one cross-fit score at about 0.007. Status labels are taken from the stale log, where the v3c row is still called main; that row is marked historical here.],
) <tab:methodlog>