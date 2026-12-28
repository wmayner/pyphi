# What to use for which task

The tools of this server build a network, analyze one system at a time, and explain, compare and
plot the results. PyPhi can do more. Write a Python script for the tasks below, and for anything
whose results have to be kept (`get_iit_reference("reproducible-work")`).

The last column gives the page that explains the task with examples that run. Its address, for
the user, is `https://pyphi.readthedocs.io/en/latest/` followed by `<page>.html`. To read its
Markdown source yourself, follow the same address with `_sources/<page>.md.txt`.

## Networks

| Task | In Python | Page |
| --- | --- | --- |
| Use a table of transition probabilities | `pyphi.Substrate(tpm, cm=cm, unit_labels=labels)` | `howto/build-substrate` |
| Choose a rule and inputs for each unit | `pyphi.substrate_generator.create_substrate(units)` | `howto/build-substrate` |
| Start from connection weights | `pyphi.substrate_generator.build_substrate(functions, weights)` | `howto/build-substrate` |
| Describe a large network with few inputs per unit | `pyphi.Substrate.from_factors(factors, parents)` | `howto/large-systems` |
| Estimate a network from data, and the uncertainty of φₛ | `pyphi.estimate_substrate(...)`, `pyphi.phi_posterior(...)` | `howto/estimate-from-data` |
| Simulate a network | `substrate.simulate(...)`, `pyphi.dynamics.mean_dynamics(...)` | `howto/dynamics` |
| Fix a unit in one state, or cut connections | `substrate.inactivate(...)`, `substrate.lesion(...)` | `howto/compare-results` |
| Export the connections as a graph | `substrate.to_networkx()` | `howto/export` |
| Find symmetries, or test whether two networks are the same | `pyphi.automorphism.substrate_automorphisms(substrate)`, `are_substrates_isomorphic(a, b)` | `reference/api` |

## Analyses

| Task | In Python | Page |
| --- | --- | --- |
| Find the complexes of a network | `substrate.complexes(state)`, `substrate.maximal_complex(state)` | `tutorials/recursive-exclusion` |
| Find the grain of units and time at which a system exists | `pyphi.analyze(substrate, state, grains=True)` | `howto/grain-search` |
| Find out what caused an event | `pyphi.actual.Transition(...)`, `pyphi.actual.account(transition)` | `tutorials/actual-causation` |
| Analyze many states, systems or networks, or compare versions of IIT | `pyphi.sweep(...)` | `howto/sweep` |
| Analyze the states that a network passes through | `pyphi.analyze_trajectory(substrate, states)` | `howto/dynamics` |
| See how φ depends on a parameter | `pyphi.landscape_section(...)` | `howto/landscape` |
| Find the parameters with the highest φₛ | `pyphi.optimize(...)` | `howto/landscape` |
| Study perception and matching | `pyphi.matching` | `howto/matching` |
| Divide a long computation into jobs | `pyphi.campaign` | `howto/campaigns` |

`sweep` and `analyze_trajectory` compute only φₛ by default, and everything with `compute=None`.
They, `landscape_section`, `optimize` and `phi_posterior` accept `parallel=True`.

## Results

| Task | In Python | Page |
| --- | --- | --- |
| See why φ has its value | `result.explain()` | `howto/read-result` |
| Compare two results of the same kind | `a.diff(b)` | `howto/compare-results` |
| Find the strongest relations, even among millions | `analysis.relations.strongest(k=10)` | `howto/query-relations` |
| Get a table | `result.to_pandas()` | `howto/export` |
| Save a result and read it back | `pyphi.save(result, path)`, `pyphi.load(path)` | `howto/save-load` |
| Find out whether a result depends on a tie | `analysis.sia.ties`, `analysis.ces.reading_status` | `howto/tie-breaking` |

`explain()` and `diff()` exist for an analysis, its φₛ (`analysis.sia`), its structure
(`analysis.ces`), a distinction, and a distinction's cause or effect. A complex has only
`explain()`.
