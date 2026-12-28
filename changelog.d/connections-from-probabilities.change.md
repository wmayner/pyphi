`substrate.cm` and the table of connections on the card of a `Substrate` always show the
connections that are in the probabilities. Without `cm=`, every unit appeared to be connected
to every other. The argument `cm` is now only a check. Two substrates with the same
probabilities are equal, whatever `cm` they were given, and a saved substrate no longer
contains it. `to_networkx`, `to_graphml` and `to_adjacency` have no argument `connectivity`
any more, and `pyphi.examples.basic_substrate` has no argument `cm`.
