# Errors and warnings

What each error means and what to do about it. Most messages already say which
unit, state or setting is wrong, so read to the end of the message first.

PyPhi's own exceptions are in {mod}`pyphi.exceptions` and its warnings in
{mod}`pyphi.warnings`.

## Building a network

`ConditionallyDependentError`
: In a state-by-state matrix, the next states of two units are correlated even
  when the current state is known. That usually means a common cause is missing
  from the model. Add the missing unit, or build the matrix from each unit's own
  input–output function. The entries can also be rounded too much.
  {doc}`../theory/conditional-independence` explains the requirement and what to do
  in each case.

`InvalidTPM`
: An entry is not a probability, or a row of a state-by-state matrix doesn't sum
  to 1. The message gives the row and the state it belongs to.

`ValueError: cannot interpret a TPM with shape …`
: The number of rows doesn't match the number of units. A state-by-unit matrix
  for *n* binary units has 2ⁿ rows and *n* columns. If yours has a row for each
  unit instead, give its transpose, `tpm.T`. See {doc}`../conventions`.

`ValueError: Connectivity matrix is under-specified`
: The connectivity matrix says that a connection is absent, but the transition
  probabilities depend on it. The message lists the connections, and says if the
  matrix is transposed: `cm[i, j]` is the connection *from* unit `i` *to* unit
  `j`. Otherwise add the missing connections, or leave out `cm=`.
  {ref}`The results are the same <substrate-connections>` without it.

(state-unreachable)=
## Choosing a state

`StateUnreachableForwardsError`
: No state of the network leads to the one you asked about. IIT asks what a
  system's causes were, and such a state cannot have had any. This is common in
  networks without noise: in a network of three XOR gates, half of the states can
  never occur. Choose a state that can, or check the
  {ref}`order of the rows <little-endian-convention>` in your matrix. To list the
  impossible states, use `pyphi.sweep(substrate, states="all").skipped`.

`StateUnreachableBackwardsError`
: The same problem, found while computing the causes of a system given the units
  around it.

`TransitionUnreachableError`
: In {doc}`actual causation <../tutorials/actual-causation>`, the second state
  cannot follow the first. The message lists the units whose second state is
  impossible. Check the order of the two states.

To handle these three errors together, for example in a script that goes through many
states, catch `StateUnreachableError`. All of them are of that kind.

`ValueError: state … has … entries but the substrate has … units`
: A state always covers the whole network, including units outside the system you
  are analyzing.

## Running an analysis

`ValueError: direction must be Direction.CAUSE or Direction.EFFECT`
: The direction was given as text. Use `pyphi.Direction.CAUSE` or
  `pyphi.Direction.EFFECT`.

`WrongDirectionError`
: A cause was created from the analysis of an effect, or the reverse. This can
  only happen if you create these objects yourself.

`AttributeError: IIT 3.0 has no structure integrated information`
: Results computed under IIT 3.0 have a single Φ, in `.phi`. See
  {doc}`../howto/earlier-versions`.

(unresolved-composition)=
`UnresolvedCompositionError`
: Many distinctions are tied, and PyPhi could not prove which combination gives
  the largest Φ within its search budget. The best structure found is on the
  exception, as `.distinctions`. To accept an unproven choice, set
  `allow_greedy_composition=True`. See {doc}`../howto/tie-breaking`.

`IntractableCauseInversionError`
: For the causes, PyPhi averages over the previous states of the units outside the
  system. In this network, that would take too large a table, because it is too densely
  connected for its size. See {ref}`many-inputs`.

`IntractableMacroTransitionError`
: The transition probabilities of a macro unit would need too large a table. Use a unit
  with fewer micro constituents or a smaller micro grain.

`NonConvergenceError`
: {func}`pyphi.dynamics.settle` found no fixed point. Either the states enter a
  cycle, which the message shows, or `max_steps` was too small.

`WorkLimitExceeded`
: The calculation would fill the memory or take too long, and was stopped before it
  began. The message says what to reduce. {func}`pyphi.sweep` takes up to 10 million
  combinations, {func}`pyphi.estimate_substrate` up to 22 binary units, a
  {doc}`search across grains <../howto/grain-search>` a million systems
  (`SearchBounds.max_systems`), and perceptual differentiation and matching about a
  billion relations that several of the structures have in common. The
  {doc}`MCP server <../howto/mcp-server>` has lower limits for everything that takes
  long. Confirm such a request, or run it from Python.

`BoundViolationError`
: A computed value exceeded a proven upper bound, which would be a bug in PyPhi.
  It is only checked when `validate_phi_bounds` is on. Please
  [report it](https://github.com/wmayner/pyphi/issues).

## Settings

`ConfigurationError`
: A setting has an unknown name, or doesn't fit the others. Settings that belong to
  a version of the theory have to be changed together, with a preset. The message
  suggests the call to use. See {doc}`../howto/configure`.

`UnregisteredValueError`
: A setting names a measure, a set of partitions or a rule that doesn't exist. The
  message lists the names to choose from. This is a kind of `ConfigurationError`.

`MeasureNotCompatibleError`
: The chosen measure doesn't belong to the active version of the theory. With
  `validate_config=False`, PyPhi doesn't check this, but some combinations can't be
  computed.

## Installation

`MissingOptionalDependenciesError`
: The feature needs an optional extra, which the message names: for example,
  `pyphi[visualize]` for plots. See {ref}`install-pyphi`.

`ModuleNotFoundError: No module named 'pyphi'`
: PyPhi isn't installed in the Python environment you are using. In a notebook,
  check which kernel is selected.

`AttributeError: module 'pyphi' has no attribute 'Substrate'`
: You have PyPhi 1.x, which is still what `pip install pyphi` gives. See
  {ref}`install-pyphi` for PyPhi 2.0, or {doc}`../migration/index`.

## Warnings

Most of PyPhi's warnings are of the kind `PyPhiWarning`. One filter hides them all:
`warnings.filterwarnings("ignore", category=pyphi.warnings.PyPhiWarning)`.

`StateTieFallbackWarning`
: The system specifies several tied states, and there are too many interchangeable
  units to choose between them independently of the order of the units. The choice
  can affect Φ. Check a second order of the units before relying on it.

`MechanismFallbackWarning`
: So many partitions of this mechanism tie that the fast search gave up, and PyPhi
  is checking every partition instead. The result is still exact, but it can take
  much longer.

`… candidate systems were dropped from the search`
: In a {doc}`grain search <../howto/grain-search>`, some candidates could not have
  reached their state. The result covers the others.

`… current states were never observed`
: Part of an {doc}`estimated network <../howto/estimate-from-data>` comes from the
  prior alone.

`… is the PyPhi 1.x spelling of this option`
: The uppercase name still works, but will stop working in a later version. Use the
  lowercase name.

A `RuntimeWarning` that ends with "please report this" means that two ways of
computing the same value disagreed. PyPhi then uses the slower and simpler one.
Please [open an issue](https://github.com/wmayner/pyphi/issues) with the network
and state.
