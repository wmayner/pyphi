# API reference

The modules a user of PyPhi works with, grouped by what they do. Each entry
opens the module's page: its functions, classes, and submodules. Modules
that only serve the package's internals (import deferral, registries,
protocols, type aliases, utilities) are not listed.

## The top-level namespace

`import pyphi` gives the everyday API in one place:
{class}`~pyphi.substrate.Substrate`, {class}`~pyphi.system.System`,
{class}`~pyphi.direction.Direction`,
{class}`~pyphi.core.tpm.factored.FactoredTPM`,
{class}`~pyphi.core.tpm.joint.JointTPM`, {func}`~pyphi.analyze`,
{func}`~pyphi.analyze_trajectory`, {func}`~pyphi.sweep`,
{class}`~pyphi.scope.CESScope`,
{class}`~pyphi.scope.AxisScope`,
{func}`~pyphi.cost.estimate_analysis`,
{class}`~pyphi.cost.AnalysisEstimate`,
{func}`~pyphi.landscape.landscape_section`,
{class}`~pyphi.landscape.LandscapeSection`,
{func}`~pyphi.landscape.perturb`,
{class}`~pyphi.landscape.Perturbation`,
{func}`~pyphi.landscape.weight_axis`,
{func}`~pyphi.optimization.weight_axes`,
{func}`~pyphi.optimize`, {func}`~pyphi.estimate.estimate_substrate`,
{func}`~pyphi.estimate.phi_posterior`, {func}`~pyphi.serialize.save`,
{func}`~pyphi.serialize.load`, {func}`~pyphi.log.enable_logging`,
{class}`~pyphi.actual.Transition`, `examples`,
{doc}`config <configuration>`, and the
{doc}`formalism presets <../howto/earlier-versions>`
(`iit4_2026`, `iit4_2023`, `iit3`). The
analysis entry points and their result classes appear below under their
top-level names. For links to their source code, open the defining entries
in {mod}`pyphi.analysis`, {mod}`pyphi.sweeps` or {mod}`pyphi.optimization`.

The [example networks](examples.md) page shows every registered example
rendered from the objects themselves.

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

## Substrates and systems

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.substrate
   pyphi.system
   pyphi.substrate_generator
   pyphi.examples
   pyphi.estimate
   pyphi.labels
   pyphi.connectivity
   pyphi.convert
   pyphi.validate
```

## Analysis

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.analysis
   pyphi.sweeps
   pyphi.scope
   pyphi.cost
   pyphi.conf
   pyphi.formalism
   pyphi.partition
   pyphi.direction
   pyphi.relations
   pyphi.resolve_ties
   pyphi.condensation
   pyphi.macro
   pyphi.actual
   pyphi.landscape
   pyphi.optimization
   pyphi.dynamics
```

### Perception and matching

Use {class}`~pyphi.matching.PerceptualSystem` to build the system and
{func}`~pyphi.matching.matching` to estimate matching by sampling.
For an exact calculation use {func}`~pyphi.matching.exact_matching`.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.matching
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
   pyphi.display
   pyphi.numerics
   pyphi.measures
   pyphi.serialize
   pyphi.provenance
   pyphi.graph
   pyphi.visualize
   pyphi.exceptions
   pyphi.warnings
```

### Hypergraph layout

```{eval-rst}
.. autosummary::
   :toctree: _autosummary

   pyphi.visualize.HypergraphGeometry
   pyphi.visualize.render.hypergraph.check_star_min_degree
```

## Infrastructure

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.parallel
   pyphi.cache
   pyphi.campaign
   pyphi.mcp
   pyphi.log
```

### Configuration helpers

See {doc}`configuration` for the available settings and
{doc}`../howto/configure` for examples of scoped overrides.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary

   pyphi.conf.ConfigurationError
   pyphi.conf.fallback
   pyphi.conf.parallel_kwargs
   pyphi.conf.reject_unknown_kwargs
```

## Lower-level building blocks

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :recursive:

   pyphi.core
   pyphi.distribution
   pyphi.timescale
   pyphi.automorphism
```
