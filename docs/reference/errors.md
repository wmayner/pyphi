# Errors and warnings

What each error and warning means, and how to resolve it. Most error messages
identify the specific unit, state, or setting at fault, so read the full message
first.

PyPhi's own exceptions are in {mod}`pyphi.exceptions` and its warnings in
{mod}`pyphi.warnings`.

## Building a network

`ConditionallyDependentError`
: In a state-by-state matrix, the next states of two units are correlated even
  when the current state is known. This usually indicates that a common cause is
  missing from the model. Add the missing unit, or construct the matrix from each
  unit's individual input–output function. Excessive rounding of matrix entries
  can also trigger this error. {doc}`../theory/conditional-independence` explains
  the requirement and how to address each case.

`InvalidTPM`
: An entry is not a valid probability, or a row of a state-by-state matrix does
  not sum to 1. The message identifies the offending row and its corresponding
  state.

`ValueError: cannot interpret a TPM with shape …`
: The number of rows does not match the number of units. A state-by-unit matrix
  for *n* binary units has 2ⁿ rows and *n* columns. If your matrix has one row
  per unit instead, pass its transpose, `tpm.T`. See {doc}`../conventions`.

`ValueError: Connectivity matrix is under-specified`
: The connectivity matrix indicates that a connection is absent, but the
  transition probabilities depend on it. The message lists the missing
  connections and notes whether the matrix may be transposed: `cm[i, j]` is the
  connection *from* unit `i` *to* unit `j`. Otherwise, add the missing
  connections or omit `cm=`; {ref}`the results are identical
  <substrate-connections>` without it.

(state-unreachable)=
## Choosing a state

`StateUnreachableForwardsError`
: No previous state of the network leads to the specified state. IIT evaluates a
  system's causes, and an unreachable state has none. This is common in
  deterministic networks: in a network of three XOR gates, half of the states can
  never occur. Choose a reachable state, or check the
  {ref}`order of the rows <little-endian-convention>` in your matrix. To list all
  unreachable states, use `pyphi.sweep(substrate, states="all").skipped`.

`StateUnreachableBackwardsError`
: The same condition, detected while computing the causes of a system given its
  background units.

`TransitionUnreachableError`
: In {doc}`actual causation <../tutorials/actual-causation>`, the second state
  cannot follow the first. The message lists the units whose second state is
  impossible. Check the order of the two states.

To handle all three errors together (for example, in a script that iterates over many
states), catch their common base class, `StateUnreachableError`.

`ValueError: state … has … entries but the substrate has … units`
: A state always covers the whole network, including units outside the system you
  are analyzing.

## Running an analysis

`ValueError: direction must be Direction.CAUSE or Direction.EFFECT`
: The direction was passed as a string. Use `pyphi.Direction.CAUSE` or
  `pyphi.Direction.EFFECT`.

`WrongDirectionError`
: A cause was constructed from the analysis of an effect, or vice versa. This can
  occur only when instantiating these objects directly.

`AttributeError: 'System' object has no attribute 'phi'`
: A system must be analyzed first. `system.sia().phi` returns φₛ,
  `system.ces().big_phi` returns Φ, and `pyphi.analyze(substrate, state)` computes
  both.

`AttributeError: IIT 3.0 has no structure integrated information`
: Results computed under IIT 3.0 have a single Φ, in `.phi`. See
  {doc}`../howto/earlier-versions`.

(unresolved-composition)=
`UnresolvedCompositionError`
: Many distinctions are tied, and PyPhi could not prove which combination gives
  the largest Φ within its search budget. The best structure found is attached to
  the exception as `.distinctions`. Setting `allow_greedy_composition=True`
  accepts an unproven heuristic choice only when a heuristic fallback is
  permitted; it does not apply when selection requires an exact answer (for
  example, when resolving tied system states with positive φₛ or selecting among
  overlapping candidate complexes). See {doc}`../howto/tie-breaking`.

`IntractableCauseInversionError`
: To compute causes, PyPhi averages over the previous states of the units outside
  the system. In this network, the resulting intermediate table would be too large
  because the substrate is too densely connected for its size. See
  {ref}`many-inputs`.

`IntractableMacroTransitionError`
: Computing the transition probabilities of a macro unit would require too large a
  table. Use a macro unit with fewer micro constituents or a smaller micro grain.

`NonConvergenceError`
: {func}`pyphi.dynamics.settle` found no fixed point. Either the states enter a
  cycle, which the message shows, or `max_steps` was too small.

`WorkLimitExceeded`
: The calculation would exhaust memory or run too long and was stopped before
  starting. The message specifies which limit was exceeded and how to reduce the
  workload. {func}`pyphi.sweep` allows up to 10 million combinations,
  {func}`pyphi.estimate_substrate` up to 22 binary units, a
  {doc}`search across grains <../howto/grain-search>` up to one million systems
  (`SearchBounds.max_systems`), and perceptual differentiation and matching up to
  roughly one billion shared relations across structures.

`BoundViolationError`
: A computed value exceeded a proven upper bound, indicating a bug in PyPhi. This
  check runs only when `validate_phi_bounds` is enabled. Please
  [report it](https://github.com/wmayner/pyphi/issues).

## Settings

`ConfigurationError`
: A setting has an unknown name or is incompatible with the active configuration.
  Settings that belong to a specific version of IIT must be changed together using
  a preset. The message suggests the appropriate call. See
  {doc}`../howto/configure`.

`UnregisteredValueError`
: A setting names a measure, a partition scheme, or a rule that does not exist.
  The message lists the available names. This is a subclass of
  `ConfigurationError`.

`MeasureNotCompatibleError`
: The chosen measure is not compatible with the active version of IIT. With
  `validate_config=False`, PyPhi does not perform this check, though some
  combinations cannot be computed.

## Installation

`MissingOptionalDependenciesError`
: The feature requires an optional extra named in the error message, such as
  `pyphi[visualize]` for plots. See {ref}`install-pyphi`.

`ModuleNotFoundError: No module named 'pyphi'`
: PyPhi is not installed in the Python environment you are using. In a notebook,
  check which kernel is selected.

`AttributeError: module 'pyphi' has no attribute 'Substrate'`
: PyPhi 1.x is installed, which is still what `pip install pyphi` provides. See
  {ref}`install-pyphi` to install PyPhi 2.0, or {doc}`../migration/index`.

`AttributeError: module 'pyphi' has no attribute 'Network'`
: The code was written for PyPhi 1.x. See {doc}`../migration/migration-2.0` for
  the updated names.

## Warnings

Most of PyPhi's warnings are subclasses of `PyPhiWarning`. A single filter
suppresses all of them:
`warnings.filterwarnings("ignore", category=pyphi.warnings.PyPhiWarning)`.

`… candidate systems were dropped from the search`
: In a {doc}`grain search <../howto/grain-search>`, some candidate systems could
  not have reached their current state. The result covers the remaining
  candidates.

`… current states were never observed`
: Part of an {doc}`estimated network <../howto/estimate-from-data>` comes from the
  prior alone.

A `RuntimeWarning` ending with "please report this" indicates that two
implementations for computing the same quantity disagreed. PyPhi falls back to the
slower, simpler implementation. Please
[open an issue](https://github.com/wmayner/pyphi/issues) with the network and
state.
