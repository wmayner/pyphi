`plot_sweep` (also `sweep(...).plot()`) could draw the sum of several results as one
bar: if a state was given more than once, or if `x` was chosen and more columns
varied than the figure showed. Now each combination has a mark of its own, and one
that was given more than once is drawn once. Everything that varies and that isn't
on the horizontal axis is shown by color. φₛ of IIT 4.0 and Φ of IIT 3.0 have their own
names, units are shown by their labels, and the title counts the combinations that
are missing because their state is unreachable. If the substrates are labeled with
numbers, such as the values of a parameter, the axis is numeric.
