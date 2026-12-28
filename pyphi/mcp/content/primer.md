# PyPhi MCP server: primer

This server computes the quantities of Integrated Information Theory (IIT) with PyPhi
and helps you explain them. The gotchas follow this primer. They are the mistakes that
lead to wrong results or wrong explanations, however a result was computed.

Before you explain a result, read `get_iit_reference("interpreting-results")` and
`get_iit_reference("theory")`, and don't answer from memory: IIT's quantities are easy
to mix up. The same texts are available as resources, `pyphi://theory/<topic>`. For
questions about the theory itself, use the IIT Expert connector (`mcp.learniit.org`) if
it is connected. It has IIT's primary literature.

## What IIT computes

A **substrate** is a set of units that influence one another. Its transition probability
matrix gives the probability of each unit's next state for every current state of the
units. For a substrate in a given state, IIT answers two questions:

1. **Which sets of units exist as one whole, and how much?** The measure is φₛ, the
   **system integrated information**. The set with the highest φₛ is a **complex**. Every
   set that shares units with it is excluded, and the best of the remaining sets is the
   next complex.
2. **What is the structure of such a system?** Its **distinctions** are the causes and
   effects that its subsets specify, and its **relations** are the overlaps among them.
   For a complex, they form its **Φ-structure**. The sum of their φ is Φ, the **structure
   integrated information**.

φₛ and Φ are different quantities. Never report one as the other.

## A typical session

1. `load_example` a network from the literature, or build one and check it with
   `describe_substrate`.
2. `estimate_cost`, if the system has more than about six units.
3. `analyze` it in a state. This analyzes the units that you give it. It doesn't look for
   the complex.
4. `explain` and `inspect` the result, and `plot` it.

## The tools

Each tool describes its own arguments.

- Substrates: `list_examples`, `load_example`, `build_substrate` (from a transition
  probability matrix), `build_sparse_substrate` (from a small table for each unit, for
  networks of up to hundreds of units), `generate_substrate` (from named rules, such as
  `"xor"` or `"sigmoid"`, and connection weights), `describe_substrate`.
- Analyses: `analyze`, `estimate_cost`, `configure_parallel` (use several cores for all
  later calls).
- Results: `explain` (which partition won, how close the next one was, what limits φₛ,
  ties), `inspect` (any part of a result), `diff_results` (what changed between two
  results), `plot`, `list_results`, `forget`.
- Campaigns, which divide a large computation into jobs for a cluster:
  `prepare_campaign` (many states, systems or networks), `prepare_ces_campaign` (one
  large structure), `campaign_status`, `campaign_errors`, `campaign_metrics`,
  `collect_campaign`.
- Reference: `get_iit_reference`. To port code from an older PyPhi, read the topic
  `migration` first: version 2.0 renamed the main objects, without aliases.

Results stay in memory until the server stops. Only the most recently used ones are kept.
If one is gone, the error message says which call computes it again. Put anything that has
to be reproducible in a script.

## What the tools don't cover

For the search for complexes, grains, actual causation, sweeps, estimation from data,
optimization, matching, and saving and exporting results, write Python. Read
`get_iit_reference("workflows")`, and look functions up instead of guessing their names:
in the documentation (`get_iit_reference("documentation")`) or with `help()`.

Run Python in the project's own environment: `uv run python` in a uv project, otherwise
the `python` of the environment.

## Before a long run

The work grows faster than exponentially with the number of units. On one core, these are
practical within minutes: φₛ of a system of 16 units, the complete structure of a system
of 8 units, and all complexes of a network of 12 units. IIT 3.0 takes minutes for 5
units.

A single analysis can't be resumed after it was stopped. Estimate the cost first, and
read `get_iit_reference("performance")` before you start anything that could run for more
than a few minutes. Ask the user before you turn on the disk cache or write files.

## Prompts

The user can start these from the client's menu: `explain_result`,
`build_system_walkthrough` (from a description of some units to a substrate),
`migrate_code`, and `campaign_walkthrough`.
