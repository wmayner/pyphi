`plot_system` and `plot_graph` open a figure of their own unless they are given `ax=`. They
used to draw over the current figure, so that two networks drawn one after the other became
one picture. The units are on a circle in their order, clockwise from the left. They used to
be placed at random, which also changed the random numbers that `numpy.random` gave next. An
arrow means that the next state of one unit depends on the other, for a system as for a
substrate, and connections that are cut are left out. The units of a substrate, which has no
state, are white. Labels are black, which can be read on every color.
