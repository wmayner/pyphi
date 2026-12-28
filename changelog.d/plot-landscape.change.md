`plot_landscape` and `plot_optimization` write quantities as symbols, such as
"signed φₛ", instead of the names of the columns, and call the system value of IIT 3.0
Φ. The best value so far of an optimization is drawn as steps. A given `fig` is no longer
ignored if the plot needs two panels: `plot_landscape(fig=..., show_margins=True)` and
`plot_trajectory(fig=...)` without `show_states=False` raise an error.
