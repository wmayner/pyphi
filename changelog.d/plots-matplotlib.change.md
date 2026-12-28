All Matplotlib plots take `figsize=`, `theme=` and `ax=`, and every argument after the data is
keyword-only. `fig=` is gone from `plot_tpm` and `plot_dynamics`; give `ax=`. The plots of
Ising units open a figure of their own, as the others do. `plot_tpm` names its axes, and its
figure is larger if there are more states. `substrate.plot()` writes a state as `011`, where it
used to write `(0, 1, 1)`. Colors of a `Theme` can be written as `rgb(...)` for these plots too.
