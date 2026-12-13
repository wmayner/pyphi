# test/

## Performance regressions the φ goldens cannot see

`uv run pytest -m perf` runs the wall-time checks in
`test/integration/test_perf_budget.py`. Default CI runs them in each
untraced job. The coverage job excludes `perf` because tracing changes
the timing. The golden cases check every stored layer using the same
comparator as the regression suite. The SIA cases pin state ties, the
eight-unit black-box example and the exact and factored ring searches.
Two preflight cases guard the capped and scoped estimates separately.
Two generator cases time directed and joint partitions and pin their counts.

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
`pyphi/conf/formalism.py`. The release audit found 25 affected cases. The 14
partially pinned cases now use complete presets or were duplicate bounds
cases removed with their unreachable measure/version combination.

Recheck the following configuration tests when changing the shipping default.

- In `conf/test_config_layers.py`, five tests read the default directly:
  `TestIITConfig.test_defaults`, `TestFormalismConfig.test_iit_defaults_visible_through_formalism`,
  `TestConfigSnapshot.test_construction`, `TestGlobalConfigFacade.test_layered_reads_work`,
  and `test_default_formalism_is_iit4_2026`.
- In `conf/test_config_writes.py`, four validation scenarios assume the other
  fields still carry their 2026 defaults: `test_version_alone_raises_on_item_assignment`,
  `TestEveryWritePathIsChecked.test_item_write_of_a_measure` and
  `.test_layer_replacement`, and
  `TestDocumentedVersionSwitches.test_loading_a_file_that_sets_the_version_alone_raises`.
- In `conf/test_presets.py`,
  `TestPresetsKeepComputationStrategy.test_a_replaced_iit_config_equal_to_a_preset_applies_as_given`
  compares a replacement built from the default with a complete preset.

Regenerate tutorial examples that demonstrate default behavior and run the
suite, including doctests, after changing the default.
