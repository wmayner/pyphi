`unit_labels` of a system, a transition, an analysis, a cause or effect, a distinction and a
partition now has the labels of the units in `unit_indices` only, in the same order. Before,
it had those of the whole network. All labels are in `system.substrate.unit_labels`. In code
that looked up a unit with `system.unit_labels[i]`, use `system.unit_labels.index2label(i)`,
because `[i]` counts within the system. Complexes, distinctions and cause-effect structures
now have `unit_labels` too.
