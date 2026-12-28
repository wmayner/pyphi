# PyPhi MCP server

This server computes the quantities of Integrated Information Theory (IIT). They are easy to mix
up, so read `get_iit_reference("interpreting-results")` before you explain a result.

## Common mistakes

Details are in `get_iit_reference("gotchas")`.

1. States are little-endian. The first unit changes fastest: of three units, `(1, 0, 0)` is row 1
   of a matrix and `(0, 0, 1)` is row 4. Another order gives wrong results, but no error.
2. φₛ = 0 can mean several things: a partition makes no difference, the system isn't strongly
   connected, it has no alternatives to its state (as in every deterministic network), or two
   states tie. The summary and `explain` show which.
3. φₛ and Φ are different quantities. φₛ (`system_phi`) says how much the units exist as one
   whole. Φ (`big_phi`) is the sum of φ over distinctions and relations. Say which one you report.
   φₛ > 0 doesn't make the units a complex: a set that overlaps them can have more.
4. Small, symmetric networks have ties. The purviews and relations that you see can be one choice
   among several. Say so if the result reports a tie.
5. Values from different versions of IIT are not comparable. The default is IIT 4.0 as of 2026. To
   reproduce a published value, use the paper's version.
6. Units can have more than two states. The number of states isn't always 2ⁿ.
7. The connectivity matrix must include every real connection. If you don't know them, leave it
   out.
8. The probabilities have to come from interventions: what does each unit do when the network is
   put into each state? A recording doesn't show that.
9. The network must be able to reach the state. Otherwise it has no cause
   (`StateUnreachableForwardsError`).
10. The work grows faster than exponentially. One core needs minutes for φₛ of 16 units, the
    complete structure of 8, all complexes of 12, or IIT 3.0 with 5.
11. Actual causation answers a different question, about one transition. Don't compare α with φ.
12. A result is about the model, not about consciousness.

## How to work

1. Load a network from the literature (`list_examples`, `load_example`) or build one
   (`build_substrate`, `build_sparse_substrate`, `generate_substrate`), and check it with
   `describe_substrate`.
2. `estimate_cost`, if the system has more than about six units.
3. `analyze` it in a state. This doesn't look for the complex. `configure_parallel` makes
   later calls use several cores.
4. `explain`, `inspect` and `plot` the result, and compare two with `diff_results`.
   `list_results` and `forget` manage the results in memory.

`prepare_campaign` and `prepare_ces_campaign` divide a large computation into jobs for a
cluster. `campaign_status`, `campaign_errors` and `campaign_metrics` follow them, and
`collect_campaign` combines their results.

For complexes, grains, actual causation, sweeps, estimation from data and saving results, write
Python. Read `get_iit_reference("workflows")` first, and don't guess names: version 2.0 renamed
the main objects (`get_iit_reference("migration")`). The server forgets everything when it
stops, so put anything that has to be reproducible in a script.

For the theory, read `get_iit_reference("theory")`, or use the IIT Expert connector
(`mcp.learniit.org`) if it is connected.
