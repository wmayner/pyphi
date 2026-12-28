Units and states are written in one way in all summaries, tables and plots:

- The labels of a set of units are joined if they are single letters, as in `AB`.
  If any label of a substrate is longer, a comma separates them, as in `V1,MT`,
  where `V1MT` was printed before. Where the state of the units is known, upper and
  lower case show it.
- A bar separates several sets, such as the parts of a partition or the
  distinctions of a relation: `2 parts: AB | C; cut C→A, C→B`.
- States are tuples, such as `(1, 0, 0)`.

Indices are shown only for units without labels. The default of
`config.infrastructure.label_separator` is now `None`, which stands for this rule.
Set it to `""` to join all labels as before.
