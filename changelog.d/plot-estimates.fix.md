The plot of `phi_posterior` names the maximal complexes by the labels of their units, which
`PhiPosterior` now keeps in `unit_labels`, and calls the system value of IIT 3.0 Φ. Its
legend gives both quantiles and says how often φₛ exceeds the `threshold`. Before, the
labels of the lines overlapped the title, and only the 5% quantile was given. The histogram
has fewer bars if there are few draws. If there are more than 15 different complexes, the
rarest are combined.

`plot_coverage` marks the states that were never observed. Before, they had red bars
without height. It also labels the states if there are more than 64.
