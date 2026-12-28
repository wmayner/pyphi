# test/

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

Run `just mutation` when changing numerical comparisons or the functions
and witnesses in `scripts/mutation.py`. If an edit survives, look for
a valid input that distinguishes it and add that case to the tests selected
in `[tool.mutmut]`. Use `just mutation-survey --base main --per-file 5` to
sample edits elsewhere in a branch. See `docs/mutation-testing.md` for the
review procedure.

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
  objects where supported. For iterable arguments, try a tuple, a fresh
  generator and one iterator shared across arguments. Use asymmetric data
  and check the individual answers in both directions. Exercise real
  worker dispatch with `forced_dispatch` when execution crosses a process
  boundary. See `test/test_system_phi_max.py`.
- **Bounds and certificates.** Check the flag and the promised inequality
  against the same quantity on the same system, state and formalism. A
  certified upper bound must be `>=` the reference, a certified lower
  bound `<=`, with no tolerance. For a tight outward rounding guarantee,
  show that the adjacent float toward the interior would fail, as in
  `test/integration/test_bounds.py`. Include a counterexample where the
  certificate must be withheld, as in `test/test_scoped_analysis.py`.
- **Coverage with optional dependencies.** Run `uv run pytest -rs` with
  and without the relevant extra. Check the collected test names and
  skip reasons. Keep optional imports local to the tests or fixtures
  that need them so independent checks still run.
- **Cost estimates.** Count work in the executing code independently of
  the estimator. For example, `test/test_cost.py` counts states scored,
  even when one vectorized call scores many states. Test the limit and
  just over it, including fallback paths. Make expensive work fail if
  reached after refusal, as in `test/mcp/test_server.py`.

## Performance regressions the φ goldens cannot see

`uv run pytest -m perf` runs the wall-time checks in
`test/integration/test_perf_budget.py`. Run these checks without
coverage. Keep numerical assertions alongside the timings. Include cases
that vary system size independently of mechanism size.

Measure the timed callable on fresh systems, warm up once, then record the
median of seven runs in milliseconds. Keep the output checks independent
of calibration. Investigate a regression before changing a reference.
The budget is six times the reference with a 100 ms minimum. Only a
missed budget triggers retries, and three misses fail the test.

`test/integration/test_perf_counters.py` pins deterministic cProfile call
counts for the frames in `test/golden/perf.py::FRAMES`, which cover two
regression classes. *Redundant work* — the same operation performed more often
than necessary — is counted at PyPhi frames. *Cost per operation* — the same
operations, each more expensive — is counted at the frames dictionary collision
handling passes through (`Mapping.__eq__`, `FrozenMap.__getitem__`), because a
cache-key type whose hash stops separating distinct keys leaves every PyPhi
count identical while making each cache operation a linear scan. A new
cache-key type must also be declared in
`test/data_structures/test_hash_quality.py`, whose companion test instruments
registered caches at admission during real analyses and checks arguments on
misses of module-level `functools` caches. A coarse performance gate also
counts all calls into `pyphi/`, allowing 5% above each baseline, including
macro search, complexes, and `analyze()`.

The suite shares pure combinatorial caches and content-keyed repertoire
entries. Use fresh systems and explicit cache scopes for tests that
measure misses or eviction.

Check memory separately. Cache *occupancy* is asserted directly in
`test/cache/test_transient_repertoires.py`: a full-state sweep must admit a
number of entries that scales with the unit count, not the state count.

Fixture size is its own axis. The golden zoo tops out at four units, so costs
driven by the size of the whole system rather than of a mechanism are invisible
to it; the `specified_state` grain and the ring fixtures in
`test/golden/perf_fixtures.py` exist for that range and are perf-only (no φ
goldens, absent from `ALL_FIXTURES`).

When adding a guard here, verify it fails against the reverted defect. A pin
that cannot move is not a gate.

The temporal midpoint tests in `test/macro/test_macro_histories.py`
check both directions of forward reachability. Keep the guard against
expanding a multi-frame truth table in place even in an integer retry.
A six-bit one-frame child has only 64 entries, but at five frames
the parent's expanded table would contain over a billion.

`test/macro/test_binary_replay.py` checks the common binary convention
at the public identity unit and both Eq. 4 layouts. The smaller entry
is the input to exact subtraction. Keep both the ordinary and the
underflow paths covered. A normal result can still land on the wrong
side of the last bit. Check normalized rows for agreement and preserve
direct micro readings on repeated rows accepted only within tolerance.
The posterior budget regression lowers the limits on a real elimination
and checks recovery when one more cell is available.

## Cross-cutting scale and contract invariants

`test/integration/test_scale_and_contract_invariants.py` codifies five
cross-cutting regression gates that small-N unit tests routinely miss:

- **Large-N numerical stability (`N = 14-16`, `precision = 13`)**: non-dyadic
  sums and extreme probability scales in marginalizers, macro TPMs, and
  dynamics must stay within `1e-14` without strided-sum drift or underflow.
- **Boundary sizes (`N ∈ {33, 63, 64, 100}`)**: exercises sparse rings across
  the `uint32` mask cliff (`32 → 33`) and NumPy's 64-axis cliff (`63 → 64`),
  checking compact parity and early guard errors.
- **Adversarial-but-valid inputs**: non-positional integer alphabets (`(1, 0)`,
  `(-1, 1)`), one-shot iterators (including shared iterators), NumPy scalars,
  and duplicate explicit scopes across `analyze`, `sweep`, `simulate`,
  `macro_tpms`, `Campaign`, and `save`/`load`.
- **Zero-tolerance bound and certificate soundness**: `exact <= upper_bound`
  and certified `scoped <= exact` with zero slack, plus persistence of
  `specified_state_certified` and `partition_score`.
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
