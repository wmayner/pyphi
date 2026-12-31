# test/

## Where a test belongs

Put a test next to the others of the module or object that it tests. The folders
are those of `pyphi/`. Besides these, `test/integration/` compares whole analyses
with papers, stored results and an independent implementation, and `test/tools/`
tests the scripts, the release process and the instructions for contributors.

## Nightly property tests

Keep PR runs small with ``max_examples=example_budget(n)`` from
``test.hypothesis_utils``. An explicit constant would override the nightly
profile. Tests without a per-test limit inherit the active profile.
Run ``uv run --all-extras pytest -m hypothesis --slow --hypothesis-profile=nightly --hypothesis-show-statistics``
to draw up to 1,000 examples of each property. Small finite domains can
finish earlier. The scheduled job explores fresh examples on every run.

Use ``binary_transition()`` for a reachable predecessor and successor pair,
or ``small_system()`` for an initialized System. Pass ``fully_connected=False``
to vary connectivity or ``levels=POSITIVE_LEVELS`` when the test needs full
support. The strategies draw individual entries of each conditional law,
so Hypothesis can shrink the law while keeping the transition reachable.
Leave state validation on. Use ``unit_subset`` and ``mechanism_purview_pair``
to draw queries in the system's unit order.

Check optimized searches against exhaustive small instances, including
ties and margins. For caches and checkpoint files, compare sequences of
operations against an independent model with a fresh store per example.
Keep a deterministic regression for each confirmed counterexample.

## Mutation testing

Run `just mutation` when changing a rule of the calculation or its tests. It
makes the errors listed in `test/data/planted-errors.txt` one at a time and
checks that a test notices each. For a new rule, add an error to the list. Run
`just mutation --sample 100 --since main` for random edits in the lines that a
branch changed, and look for a missing test behind each edit that no test
notices. See `docs/mutation-testing.md`.

## Regression checks for scientific results

Choose the checks that exercise what changed. Reproduce the failure on the
old code, then keep the smallest fast example in the default suite. Include
a case that would expose a shortcut returning zero, an empty result or an
uncertified answer for every input.

- **Numerical boundaries.** Sweep sizes on both sides of the first failure
  or algorithm switch. Vary axis order, memory layout and factor order.
  Try exact zeros, tiny positive likelihoods and a mixture of both. Compare
  with direct enumeration on small systems, using `math.fsum` or
  `Fraction.from_float` for a reference independent of the optimized path.
  At large sizes check invariants such as row sums. Block an unintended
  dense allocation *before* calling the code, as in `test/macro/test_macro_tpm.py`.
- **Rules of IIT 4.0.** `test/reference/iit4.py` follows the papers equation
  by equation, in exact arithmetic, with all ties. If a rule or a search
  changes, add a network on which it matters to
  `test/integration/test_iit4_reference.py`. Don't import anything from PyPhi
  into the reference, and don't change it to agree with PyPhi unless a paper
  says so.
- **Valid inputs.** Compare equivalent calls using indices, labels and
  objects where supported, with the units in any order. Use asymmetric data
  and check the individual answers in both directions. Exercise real
  worker dispatch with `forced_dispatch` when execution crosses a process
  boundary. See `test/test_unit_order.py`.
- **Bounds and certificates.** Check the flag and the promised inequality
  against the same quantity on the same system, state and formalism. A
  certified upper bound must be `>=` the reference, a certified lower
  bound `<=`, with no tolerance. For a tight outward rounding guarantee,
  show that the adjacent float toward the interior would fail, as in
  `test/integration/test_bounds.py`. Include a counterexample where the
  certificate must be withheld, as in `test/test_scoped_analysis.py`.
- **Coverage with optional dependencies.** Install all extras to run the
  tests. Without an extra, the tests that need it fail with an error that
  names the extra or the missing package. Keep optional imports local to the
  tests or fixtures that need them so independent checks still run.
- **Cost estimates.** Count work in the executing code independently of
  the estimator. For example, `test/test_cost.py` counts states scored,
  even when one vectorized call scores many states. Test the limit and
  just over it, including fallback paths. Make expensive work fail if
  reached after refusal, as in `test/mcp/test_server.py`.

## Performance regressions the φ goldens cannot see

Tests don't measure how fast something is. The nightly benchmarks in `benchmarks/`
do, and compare each night with the one before. A few tests have a limit, many times
the time that they need, where a mistake would make the work grow exponentially or
never end. For a large case, test the result against a formula
or a symmetry, as in `test_majority_ring_matches_its_closed_form`, and vary the size
of the system independently of the size of a mechanism.

`test/integration/test_perf_counters.py` counts the calls into `pyphi/` that some
analyses make, and fails when one makes 5% more than the number stored there. This
shows repeated work, and caches that no longer find their entries. It can't show that
the same calls have become slower. When a change is meant to alter the numbers,
`just call-counts` prints new ones.

Declare a new cache-key type in `test/cache/test_key_hashes.py`. If its hash stops
separating different keys, every lookup becomes a linear scan. Tests in that file look at
the keys that the caches receive during real analyses.

The tests in a process share the tables of partitions and other combinatorial
objects. Repertoires belong to one `System`, so a test that counts how often they
are computed needs a new one.

Check memory separately. `test_averages_over_all_states_keep_few_repertoires` in
`test/cache/test_cache.py` checks that an average over all states of a system doesn't
keep a repertoire for each state.

Fixture size is its own axis. The golden zoo tops out at four units, so costs
driven by the size of the whole system rather than of a mechanism are invisible
to it; the `specified_state` grain and the ring fixtures in
`test/golden/perf_fixtures.py` exist for that range and are perf-only (no φ
goldens, absent from `ALL_FIXTURES`).

When adding a guard here, verify it fails against the reverted defect. A pin
that cannot move is not a gate.

The TPMs of macro units have to be the exact result, rounded once.
`test_macro_tpms_match_their_definition` in `test/macro/test_macro_tpm.py` compares
them with a sum over all sequences of micro states, in fractions. The networks in
`test/macro/test_macro_histories.py`, `test_macro_background.py` and
`test_binary_replay.py` are those where floats would give another last digit, or a
probability of 0 instead of a tiny one. Others have too many sequences to list.

## Cross-cutting scale and contract invariants

`test/integration/test_scale_and_contract_invariants.py` codifies five
cross-cutting regression gates that small-N unit tests routinely miss:

- **Large-N numerical stability (`N = 14-16`, `precision = 13`)**: non-dyadic
  sums and extreme probability scales in marginalizers, macro TPMs, and
  dynamics must stay within `1e-14` without strided-sum drift or underflow.
- **Boundary sizes (`N ∈ {33, 63, 64, 100}`)**: exercises sparse rings across
  the `uint32` mask cliff (`32 → 33`) and NumPy's 64-axis cliff (`63 → 64`),
  checking compact parity and early guard errors.
- **Adversarial-but-valid inputs**: named states, NumPy scalars, and duplicate
  explicit scopes across `analyze`, `sweep`, `simulate`, `macro_tpms`,
  `Campaign`, and `save`/`load`.
- **Zero-tolerance bound and certificate soundness**: `exact <= upper_bound`
  and certified `scoped <= exact` with zero slack, plus persistence of
  `specified_state_certified` and `partition_score`. PyPhi searches systems of up
  to 12 units exactly even with `mip_search="UPPER_BOUND"`, so a test of the other
  search on a small system has to lower `_upper_bound_mip.MAX_EXACT_UNITS`.
- **Estimator parity and base-install gates**: ensures `estimate_analysis`
  accounts for congruent specified-state search, scopes, and `UPPER_BOUND`,
  while `.github/workflows/test.yml` (`test-no-xarray`) enforces zero skips
  across the server-free MCP test modules on a base install without `mcp`.

## Formalism pinning (tests that assert φ values)

A φ value is only meaningful relative to a formalism. Any test that asserts a
φ value must **pin its formalism explicitly** — never rely on the ambient
default. Pin with the complete preset-sourced context managers
(`IIT_3_CONFIG`, `IIT_4_CONFIG` in `test/conftest.py`, sourced from
`pyphi.conf.presets`), not a hand-listed subset of `iit.*` fields: setting
`iit.version` alone leaves the measures on the ambient default — the
partial-pin trap that silently recomputes under a different formalism when the
default changes. Tests that compute φ at module-fixture setup must pin inside
the fixture (a function-scoped autouse pin does not wrap module-fixture setup).

Flipping the default from IIT 4.0 (2026) to IIT 4.0 (2023) changes both
`IITConfig.version` and `IITConfig.system_phi_measure` in
`pyphi/conf/formalism.py`. Recheck defaults in
`conf/test_config_layers.py`, validation in `conf/test_config_writes.py`
and complete presets in `conf/test_presets.py`.

Regenerate tutorial examples that demonstrate default behavior and run the
suite, including doctests, after changing the default.
