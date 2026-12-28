# API reference

This page has two parts: the functions and classes for everyday work, by task, and all
modules with what each is for. The networks in `pyphi.examples` have
[a page of their own](examples.md), and so do [the settings](configuration.md).

## By task

After `import pyphi`, everything in this table is available without further imports.

| Task | Functions and classes |
| --- | --- |
| Describe a network | {class}`pyphi.Substrate`, {func}`pyphi.substrate_generator.build_substrate`, {func}`pyphi.substrate_generator.create_substrate`, {mod}`pyphi.examples` |
| Estimate a network from data | {func}`pyphi.estimate_substrate`, {func}`pyphi.phi_posterior` |
| Simulate or change a network | {meth}`Substrate.simulate <pyphi.substrate.Substrate.simulate>`, {meth}`~pyphi.substrate.Substrate.lesion`, {meth}`~pyphi.substrate.Substrate.intervene`, {meth}`~pyphi.substrate.Substrate.inactivate` |
| Analyze a system | {func}`pyphi.analyze`, which returns an {class}`pyphi.Analysis` |
| Compute single quantities of a system | {class}`pyphi.System` |
| Find the complexes of a network | {meth}`Substrate.complexes <pyphi.substrate.Substrate.complexes>` |
| Analyze many states, systems or networks | {func}`pyphi.sweep`, {func}`pyphi.analyze_trajectory`, {class}`pyphi.campaign.Campaign` |
| Know the work in advance | {func}`pyphi.estimate_analysis` |
| Restrict an analysis that is too large | {class}`pyphi.CESScope` |
| Find the grain with the highest φₛ | {func}`pyphi.macro.complexes`, {class}`pyphi.macro.SearchBounds` |
| Vary the parameters of a network | {func}`pyphi.landscape_section`, {func}`pyphi.optimize` |
| Find what caused what in a transition | {class}`pyphi.Transition`, {mod}`pyphi.actual` |
| Study perception and matching | {class}`pyphi.matching.PerceptualSystem`, {func}`pyphi.matching.matching` |
| Plot results | {func}`pyphi.visualize.plot_ces`, and [more plots](#plots) |
| Save and load results | {func}`pyphi.save`, {func}`pyphi.load` |
| Change settings | {doc}`pyphi.config <configuration>`, and the [presets](../howto/earlier-versions.md) `pyphi.iit4_2026`, `pyphi.iit4_2023` and `pyphi.iit3` |

```{eval-rst}
.. autosummary::
   :toctree: _autosummary

   pyphi
   pyphi.analyze
   pyphi.Analysis
   pyphi.analyze_trajectory
   pyphi.TrajectoryAnalysis
   pyphi.sweep
   pyphi.SweepResult
   pyphi.optimize
   pyphi.OptimizationResult
```

## Networks

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.substrate
   pyphi.substrate_generator
   pyphi.examples
   pyphi.estimate
   pyphi.dynamics
   pyphi.graph
   pyphi.connectivity
   pyphi.convert
   pyphi.timescale
   pyphi.labels
```

## Analyses

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.analysis
   pyphi.system
   pyphi.sweeps
   pyphi.campaign
   pyphi.scope
   pyphi.cost
   pyphi.macro
   pyphi.actual
   pyphi.matching
   pyphi.landscape
   pyphi.optimization
```

These classes are part of {mod}`pyphi.campaign` too:

```{eval-rst}
.. autosummary::
   :toctree: _autosummary

   pyphi.campaign.Campaign
   pyphi.campaign.CampaignPlan
   pyphi.campaign.CampaignBackend
```

These functions and classes are part of {mod}`pyphi.matching` too:

```{eval-rst}
.. autosummary::
   :toctree: _autosummary

   pyphi.matching.MatchingAnalysis
   pyphi.matching.MatchingResult
   pyphi.matching.exact_matching
   pyphi.matching.ExactMatchingResult
```

## Results

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.models
   pyphi.relations
   pyphi.visualize
   pyphi.serialize
   pyphi.provenance
   pyphi.display
   pyphi.numerics
   pyphi.exceptions
   pyphi.warnings
```

(plots)=
### Plots

{func}`pyphi.visualize.plot_system` plots a network, {func}`pyphi.visualize.plot_tpm` its
transition probabilities and {func}`pyphi.visualize.plot_repertoires` the repertoires of a
system. These are for cause-effect structures and other results:

```{eval-rst}
.. autosummary::
   :toctree: _autosummary

   pyphi.visualize.plot_ces
   pyphi.visualize.highlight_phi_fold
   pyphi.visualize.plot_complexes
   pyphi.visualize.plot_diff
   pyphi.visualize.plot_sweep
   pyphi.visualize.plot_trajectory
   pyphi.visualize.plot_landscape
   pyphi.visualize.plot_optimization
   pyphi.visualize.plot_phi_posterior
   pyphi.visualize.plot_edge_probability
   pyphi.visualize.plot_coverage
   pyphi.visualize.plot_perception
   pyphi.visualize.plot_differentiation
   pyphi.visualize.plot_matching
   pyphi.visualize.HypergraphGeometry
```

## Settings and rules of the analysis

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.conf
   pyphi.formalism
   pyphi.partition
   pyphi.measures
   pyphi.resolve_ties
   pyphi.condensation
```

These are part of {mod}`pyphi.conf` too:

```{eval-rst}
.. autosummary::
   :toctree: _autosummary

   pyphi.conf.ConfigurationError
   pyphi.conf.fallback
   pyphi.conf.parallel_kwargs
   pyphi.conf.reject_unknown_kwargs
```

## Running

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.parallel
   pyphi.cache
   pyphi.log
   pyphi.mcp
```

These functions of {mod}`pyphi.cache` show what is in the caches and empty them:

```{eval-rst}
.. autosummary::
   :toctree: _autosummary

   pyphi.cache.info
   pyphi.cache.clear
   pyphi.cache.clear_all
```

## Building blocks

These modules contain what the classes above are built from. You need them only to extend
PyPhi or to compute an intermediate quantity yourself.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.core
   pyphi.distribution
   pyphi.direction
   pyphi.automorphism
   pyphi.validate
```
