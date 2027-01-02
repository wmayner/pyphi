# Functions by task

The last column lists the documentation page covering each task with runnable examples. For the
user, its URL is `https://pyphi.readthedocs.io/en/latest/<page>.html`; to read its Markdown source
directly, use `https://pyphi.readthedocs.io/en/latest/_sources/<page>.md.txt`.

## Networks

| Task | Use | Page |
| --- | --- | --- |
| Build a substrate from a transition probability matrix | `pyphi.Substrate(tpm, cm=cm, unit_labels=labels)` | `howto/build-substrate` |
| Specify a rule and inputs for each unit | `pyphi.substrate_generator.create_substrate(units)` | `howto/build-substrate` |
| Build a substrate from connection weights | `pyphi.substrate_generator.build_substrate(functions, weights)` | `howto/build-substrate` |
| Specify a large sparse network (few inputs per unit) | `pyphi.Substrate.from_factors(factors, parents)` | `howto/large-systems` |
| Estimate a substrate from data and quantify φₛ uncertainty | `pyphi.estimate_substrate(...)`, `pyphi.phi_posterior(...)` | `howto/estimate-from-data` |
| Simulate network dynamics | `substrate.simulate(...)`, `pyphi.dynamics.mean_dynamics(...)` | `howto/dynamics` |
| Clamp a unit to a state or lesion connections | `substrate.inactivate(...)`, `substrate.lesion(...)` | `howto/compare-results` |
| Export connectivity as a graph | `substrate.to_networkx()` | `howto/export` |
| Find symmetries or test substrate isomorphism | `pyphi.automorphism.substrate_automorphisms(substrate)`, `are_substrates_isomorphic(a, b)` | `reference/api` |

## Analyses

| Task | Use | Page |
| --- | --- | --- |
| Find the complexes of a network | `substrate.complexes(state)`, `substrate.maximal_complex(state)` | `tutorials/recursive-exclusion` |
| Search for the spatiotemporal grain at which a system exists | `pyphi.analyze(substrate, state, grains=True)` (add `subset=...` to restrict candidates while keeping the rest as background) | `howto/grain-search` |
| Identify actual causes and effects of a transition | `pyphi.actual.Transition(...)`, `pyphi.actual.account(transition)` | `tutorials/actual-causation` |
| Analyze multiple states, systems, or networks, or compare IIT versions | `pyphi.sweep(...)` | `howto/sweep` |
| Analyze a trajectory of states | `pyphi.analyze_trajectory(substrate, states)` | `howto/dynamics` |
| Evaluate how φ varies with a parameter | `pyphi.landscape_section(...)` | `howto/landscape` |
| Optimize parameters to maximize φₛ | `pyphi.optimize(...)` | `howto/landscape` |
| Study perception and matching | `pyphi.matching` | `howto/matching` |
| Split a long computation into batch or cluster jobs | `pyphi.campaign` | `howto/campaigns` |

`sweep` and `analyze_trajectory` compute only φₛ by default; pass `compute=None` to compute the
full structure. Both functions, along with `landscape_section`, `optimize`, and `phi_posterior`,
accept `parallel=True`.

## Results

| Task | Use | Page |
| --- | --- | --- |
| Inspect what determines φ | `result.explain()` | `howto/read-result` |
| Compare two results of the same type | `a.diff(b)` | `howto/compare-results` |
| Retrieve the strongest relations, even among millions | `analysis.relations.strongest(k=10)` | `howto/query-relations` |
| Export results as a table | `result.to_pandas()` | `howto/export` |
| Save and reload a result | `pyphi.save(result, path)`, `pyphi.load(path)` | `howto/save-load` |
| Check whether a result involves a tie | `analysis.sia.ties`, `analysis.ces.reading_status` | `howto/tie-breaking` |

`explain()` and `diff()` are available on an analysis, its φₛ (`analysis.sia`), its structure
(`analysis.ces`), individual distinctions, and a distinction's cause or effect. A complex provides
only `explain()`.
