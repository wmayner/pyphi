`plot_distribution` names the units under the bars only if it is given their labels, as
`unit_labels=`. Without them it used to call the units of every array A, B, and so on, so
that the plot of a system of V1 and MT said `AB`. `system.plot()` now gives the right names.
The names for the legend are `series_labels=` (`labels=` before), and a missing one is an
error; the distribution without a name used to be left out of the plot. `plot_repertoires`
uses the settings recorded in the analysis and can draw into two axes given as `ax=`.
