(upgrading-from-rc)=
# Upgrade from a release candidate

This page is for code and results from the release candidates of PyPhi 2.0, rc1 to rc4.
Files that they saved can't be loaded ([Files](#files-of-release-candidates)). Some analyses
give different values now, some calls raise an error, and many names have changed without an
alias.

(audit-earlier-analyses)=
## Results to compute again

Compute a result again if one of these applies to it.

- **φ close to zero, or tied partitions, under IIT 4.0.** Any positive φ now counts, however
  small it is, so a system with a very small $\varphi_s$ can be a complex. A partition that
  makes no difference always wins over one with a small effect.
- **Units with different numbers of states.** A cut connection now counts as log₂ *k*
  bits when partitions are normalized, where *k* is the number of states of the unit it
  comes from. In rc4 every connection counted the same. The minimum partition can change,
  and with it the distinctions, the relations and Φ.
- **Actual causes and effects.** They could be too large, because α was rounded before the
  candidates were compared, so that some ties were missed. If two inputs of a noisy OR gate
  are ON, for example, PyPhi could report both together as the cause of its output, although
  each of them alone has the same α. Now it reports one of them, and `extended_purview`
  lists both.
- **`subset=` or `formalism=` passed to a method, in rc1 to rc3.** `Substrate.sia`,
  `complexes`, `maximal_complex`, `irreducible_sias`, `all_sias` and `System.sia` ignored
  both. They analyzed the whole substrate, with the version of IIT that was configured.
- **A version of IIT set on its own, in rc3.** Writing
  `pyphi.config["formalism.iit.version"] = "IIT_4_0_2023"` changed the version recorded with
  the results, but not the measures they were computed with. This is an error now. Use
  `formalism="IIT_4_0_2023"` or the preset.
- **Searches over grains.** The search no longer discards systems that can be reached only
  through the past of the background. It compares a candidate unit only with units that
  update at least as often as it does (Marshall et al. 2026, Eq. 17). Candidates with
  $\varphi_s = 0$ no longer take part in exclusion. A macro unit or a system counts once,
  even if it can be described in several ways. The copies used to tie, so that none of them
  was a complex. This happened with `apportionment="ENUMERATE"`, and if both `max_depth` and
  `max_update_grain` were above 1. For all these reasons, the search can find other complexes.
- **Complexes among your own `candidates=`, in rc3.** If you gave a system twice, for
  example as `(1, 2)` and `(2, 1)`, the two copies excluded each other, and the search could
  miss the complex. `candidates=("A", "B")` is now one candidate with two units, where rc3
  read it as two candidates.
- **Very small transition probabilities.** PyPhi now keeps them exactly when it converts a
  state-by-state TPM, and it rejects a TPM whose units depend on each other within a time
  step even if the probabilities involved are tiny. Check posteriors of rare states, TPMs
  over several steps, and connections that you inferred from small differences.
- **Networks from rules.** In `build_substrate`, the gates `"and"`, `"or"`, `"nand"`, `"nor"`,
  `"parity"` and `"nparity"` ignore the size of the weights now. With weights other than 1,
  they used to be other gates. For example, `"or"` with two weights of 0.5 was ON only if both
  inputs were ON. The old rules for `"and"` and `"or"` are called `"logical_and"` and
  `"logical_or"`. The rule `"sor"` ignored its `floor`. In `create_substrate`, units that you
  numbered from 1 instead of 0 got the wrong inputs. This is an error now.
- **A measure given to a call under IIT 3.0**, as in
  `system.find_mip(..., mechanism_measure="L1")`. It was ignored, and φ was computed with the
  configured measure.
- **Your own measures, partition schemes and tie rules.** With `disk_cache_results`, a result
  could come from an earlier version of your function. With `parallel=True`, PyPhi used its own
  function if yours had the same name.
- **`config.override` around a `yield`.** If two such blocks overlapped, the settings of one of
  them could stay active for the rest of the session. `analysis.config` shows which settings a
  result was computed with. Blocks that end in the wrong order are an error now.
- **Perception and matching.** Whether a stimulus triggers a distinction now depends on the
  *relative* increase in probability, so rare events can count. Stimuli are checked for
  their length, their unit order and the state of each unit.

Then check how certain a structure is. `ces.reading_status` is `"indeterminate"` if several
different structures have the same Φ, and the one you get is only a representative
({doc}`/howto/tie-breaking`).

## Results that look different

- **Tables.** `to_pandas()` always gives a `DataFrame` with a plain index. For a single
  object it has one row, where it used to be a `Series`, so read a value with
  `df["phi"].iloc[0]`. The `mechanism` of a distinction and the θ of a landscape are columns
  now, and `set_index("mechanism")` restores the old form.
- **`SweepResult.df`** always starts with the columns `substrate`, `formalism`, `subset` and
  `state`, where a sweep over several of them used to have a `MultiIndex`. `subset` contains
  sorted unit indices. `subsets=("A", "B")` is one subset with two units. If you give a
  subset or a version twice, it runs once, but a repeated state gives a row each time. The
  result of your own `compute` function is in the column `value`.
- **`System.distinctions()`** returns only the distinctions that are {term}`congruent` with
  the state that the system specifies, as in `ces.distinctions`. It used to return all of
  them, so their number and the sum of their $\varphi$ could be too high for the structure.
  `System.all_distinctions()` still does.
- **States.** A purview's label shows the state that the mechanism specifies, where rc3
  showed the current state. Under IIT 3.0, `sia.current_state` is the state of the system,
  where rc3 gave the state of the whole substrate.
- **Partitions** have the same short description in all tables, such as
  `2 parts: AB | C; cut C→AB`.
- **Labels** of several letters are separated by commas in a set of units: `V1,MT`, where rc3
  wrote `V1MT`. Single letters are still joined, as in `AB`. The state of a unit whose label
  has no letters is a subscript, as in `7₀`.
- **`a.diff(b)`** lists a relation whose φ changed as `relation_changed`, where rc3 listed it
  as lost and as gained.
- **`sia.runner_up`** is `None` if $\varphi_s = 0$, because one partition that makes no
  difference is enough to show that. For the current version of IIT, its values are those
  before the requirement for intrinsic information. `gap` is new.
- **φ and Φ under IIT 3.0** aren't rounded to six decimal places any more. For the basic
  example, Φ is 2.3125, where rc4 gave 2.312499.
- **Labels of macro units** are the labels of their constituents, such as `AB`, instead of
  `n0` and `n1`.
- **An empty purview** can have the reason `TPM_REDUCIBLE`, which means that the
  transition probabilities already rule out every candidate.
- **Tied partitions when φ = 0.** A result with φ = 0 lists only one minimum partition,
  because one is enough to show that φ is 0. With `shortcircuit_sia=False`, the ties used to
  include every partition that makes no difference. Ties with φ > 0 are still complete.

## Calls that are errors now

- **Unknown arguments.** Methods that ignored an argument they didn't know now raise a
  `TypeError`. This includes the tools of the MCP server and misspelled options of a unit
  function in `build_substrate`.
- **Unknown or impossible settings** raise a `ConfigurationError` when you write them, where
  rc3 raised a `KeyError` or accepted them. Examples are a wrong option name, an unregistered
  measure, and `parallel_workers = 0`.
- **Changed presets.** `pyphi.iit3`, `pyphi.iit4_2023` and `pyphi.iit4_2026` can't be
  modified. Copy one with `dict(pyphi.iit3)` and pass it to `config.override`. `formalism=`
  accepts only the original presets, where rc3 ignored your changes.
- **States that can't occur.** `System.sia()` and `System.ces()` raise
  `StateUnreachableForwardsError`, where rc3 gave Φ = 0. So do the searches for complexes,
  where rc3 found none. {doc}`/reference/errors` explains it.
- **Results from another system.** `ces(sia=..., distinctions=...)` checks that what you pass
  was computed for the same system. If it comes from an older file, which can't show this,
  add `allow_unverified=True`.
- **Structures that can't be determined** raise `UnresolvedCompositionError`, unless you
  accept an approximation with `allow_greedy_composition=True`.
- **A string as a subset.** Write `subset=("A", "B")`, because `subset="AB"` is an error.
- **An iterator, such as a generator, as a set of units or as a state.** Give a list or a
  tuple.
- **`System.sia()` of a system with a partition.** The release candidates dropped the
  partition without saying so. To do the same, call `system.apply_partition(None).sia()`.
- **A mechanism or purview with a unit outside the system.** The release candidates raised a
  `KeyError` for some of these, and gave φ = 0 or a repertoire for others.
- **Integers as names of states**, such as `state_space=((1, 2), (1, 2))`. An integer in a
  state is always the position of the unit's state in its list, as it is in results. Names
  are strings, such as `("OFF", "ON")`.
- **IIT 3.0 quantities.** `cause_info`, `effect_info` and `cause_effect_info` raise a
  `TypeError` outside IIT 3.0, unless you give a `repertoire_distance=`.
- **`background_conditioning="CONDITION_CURRENT_STATE"`** can't be used in a search over
  grains, because the cause probabilities of a macro system aren't defined for it.

## Names and arguments

### Systems and substrates

| Release candidates | 2.0 |
| --- | --- |
| `System.from_substrate(substrate, state, nodes)` | `System(substrate, state, subset=nodes)` |
| `System(substrate, state, node_indices)`, positional or as `node_indices=`; `Substrate.sia(state, indices)` and `ces`, positional or as `indices=` | `subset=`, keyword-only. The `TypeError` says so |
| `Node`, `NodeLabels`, `node_labels`, `node_indices`, `n_nodes`, `from_nodes`/`to_nodes`, `state_by_node`, `single_micro_nodes_with_selfloops_have_phi`; `MacroSystem.units`, `Complex.units`, `ExcludedCandidate.units` | `Unit` (`substrate.units`) / `UnitState` (`system.units`), `UnitLabels`, `unit_labels`, `unit_indices`, `n_units`, `from_units`/`to_units`, `state_by_unit`, `single_micro_units_with_selfloops_have_phi`; `macro_units` on `MacroSystem`, `Complex`, and `ExcludedCandidate`. Saved v1–v3 files still load |
| `candidates=` positional on `Substrate.complexes`, `maximal_complex`, `all_sias`, `irreducible_sias` | keyword-only; it also accepts subsets of units |
| `pyphi.substrate.complexes(substrate, state)`, and `maximal_complex`, `all_sias` and `irreducible_sias` in the same module | the methods of the substrate, such as `substrate.complexes(state)` |
| `pyphi.substrate.reachable_systems(substrate, indices, state)` | `reachable_systems(substrate, state, subset=...)` |
| `create_substrate(..., labels=)` | `unit_labels=` |
| the gates `"and_gate"` and `"or_gate"` of `build_substrate` | `"and"` and `"or"`, which take any number of inputs |
| `System.apply_cut` and `Transition.apply_cut`, the only name rc3 had for the method | `apply_partition`. The `AttributeError` gives the new name |
| `system.distinctions(congruent=True)` | `system.distinctions()` |
| `system.distinctions()`, which returned all distinctions | `system.all_distinctions()` |
| `system.phi_max(mechanism)` | `system.distinction(mechanism).phi` |
| `system.cause_mip`, `effect_mip`, `phi_cause_mip`, `phi_effect_mip`, `phi`; `unconstrained_cause_repertoire`, `expand_cause_repertoire`, `forward_cause_repertoire`, `unconstrained_forward_cause_repertoire`, `forward_cause_probability`, and the same names with `effect` | `find_mip`, `unconstrained_repertoire`, `expand_repertoire`, `forward_repertoire`, `unconstrained_forward_repertoire` and `forward_probability`, with a `Direction` as the first argument. The `AttributeError` gives the replacement |
| `pyphi.formalism.find_mip(system, ...)`, and in the same way `find_mice`, `mic`, `mie`, `distinction`, `evaluate_partition`, `sia`, `phi_max` and the others in `pyphi.formalism.queries` | the methods of the system, such as `system.find_mip(...)`. The two rows above replace those that no longer have a method. The functions ignored an option that they didn't have; the methods raise a `TypeError`. For `mechanism_measure` in `find_mice` or `distinction`, set the option `mechanism_phi_measure` instead |
| `connectivity_matrix` of a substrate or a system, `system.tpm_size` | `cm`, `substrate.size` |
| `system.partition_indices`, `system.partition_node_labels` | `system.unit_indices`, `system.unit_labels` |
| `System.from_indices`, `Substrate.state_from_indices` | not needed, because an integer in a state is always a position |
| `pyphi.condensation.iit3_exclusion_cascade(candidates)`; `gated_exclusion_cascade(pending, evaluate_batch)` with `PendingCandidate` | `exclusion_cascade(candidates, evaluate)`, which follows the configured version of IIT; a `Candidate` whose φₛ isn't known has `phi=None` and can have an upper bound, `ceiling` |
| `pyphi.condensation.exclusion_records(accepted, candidates)`; `CondensationOutcome.failed_cliques` | `find_complexes(...)`, which finds the complexes and lists what each one excludes; `CondensationOutcome.ties` |
| `pyphi.resolve_ties.resolve_iit3_complex_tie(...)` | removed; it only reported that IIT 3.0 has no rule for ties between systems |
| `pyphi.resolve_ties.partitions(...)`, `sias(...)` | removed. The searches apply the rules in `mip_tie_resolution` and `sia_tie_resolution` themselves |
| `pyphi.resolve_ties.resolve`, `states` and `purviews` with `operation=` or `default=` | leave both out. They return a tuple of the objects with the largest value |

### Transition probabilities, repertoires and measures

| Release candidates | 2.0 |
| --- | --- |
| `FactoredTPM(..., backend=...)` | Leave `backend` out. It only stored a name |
| `tpm.infer_edge(a, b)` | `tpm.infer_cm()[a, b]` |
| `tpm.condition_factor(i, fixed)` | `tpm.condition(fixed).factor(i)` |
| `tpm.is_deterministic()` | `np.isin(np.asarray(tpm), (0, 1)).all()` |
| `tpm.tpm_indices()` | `range(tpm.n_units)` |
| `pyphi.core.tpm.marginalization.effect_marginal(tpm, background)` | `tpm.condition(background)` |
| `pyphi.convert.nodes2indices(system.nodes)`, `nodes2state(system.nodes)` | `system.unit_indices`, `system.proper_state` |
| `pyphi.distribution.uniform_distribution(n)` | `pyphi.distribution.max_entropy_distribution(range(n), range(n))` |
| `pyphi.connectivity.is_full(cm, a, b)` | `block = cm[np.ix_(a, b)]`, then `block.any(axis=0).all() and block.any(axis=1).all()`, if neither `a` nor `b` is empty |
| `with pyphi.core.repertoire_algebra.transient_repertoires():` | `with pyphi.config.override(cache_repertoires=False):`, which doesn't use stored repertoires either |
| `pyphi.distribution.unflatten(repertoire, purview, n)` | `repertoire.reshape(pyphi.distribution.repertoire_shape(range(n), purview), order="F")` |
| the measures `"KLM"` and `"BLD"` | `"AID"`, the same measure |
| the measures `"IIT_4.0_SMALL_PHI"`, `"IIT_4.0_SMALL_PHI_NO_ABSOLUTE_VALUE"` and `"APMI"`; `pyphi.measures.distribution.approximate_specified_state` | removed. No version of IIT uses them |
| the measure `"INTRINSIC_DIFFERENTIATION"`, its registry `pyphi.measures.distribution.state_aware_measures`, and `pyphi.measures.protocols.StateAwareMeasure` | `pyphi.measures.distribution.intrinsic_differentiation(p, state)`. No version of IIT accepted it as a measure |
| `may_yield_non_disconnecting_cuts`, an attribute of a function that yields partitions of a system | not needed. Partitions that leave the system strongly connected are never considered |
| `pyphi.partition.complete_joint_partition(mechanism, purview)` | `JointPartition(Part((), purview), Part(mechanism, ()))`, with both names from `pyphi.models.partitions` |
| `pyphi.partition.atomic_joint_partition(units)` | `JointPartition(*(Part((unit,), (unit,)) for unit in units))` |
| `pyphi.substrate_generator.utils.weighted_inputs(...)` | `weights, states = pyphi.substrate_generator.utils.inputs(...)`, then `weights * states` |

### Results and tables

| Release candidates | 2.0 |
| --- | --- |
| `StateSpecification.intrinsic_information`, `runner_up_intrinsic_information` | `intrinsic_specification`, `runner_up_intrinsic_specification` |
| `System.intrinsic_information(...)`, `pyphi.core.repertoire_algebra.intrinsic_information`, `pyphi.formalism.iit4.system_intrinsic_information` | `System.intrinsic_specification`, `repertoire_algebra.intrinsic_specification`, `iit4.system_intrinsic_specification` |
| `ria.purview_state`, `mice.purview_state`, and the `purview_state` column of `to_pandas()` | `current_state` |
| `distinction.cause.ria`, `distinction.effect.ria` | `distinction.cause`, `distinction.effect`. Each is itself a `RepertoireIrreducibilityAnalysis` |
| `MaximallyIrreducibleCause(ria)`, `MaximallyIrreducibleEffect(ria)` | `MaximallyIrreducibleCause.from_analysis(ria)`, `MaximallyIrreducibleEffect.from_analysis(ria)` |
| `Distinctions(concepts=...)`, `.concepts` | `Distinctions(distinctions=...)`; the object is a sequence of distinctions, so iterate or index it |
| `analysis.ces` under IIT 3.0 was a `ResolvedDistinctions` (`len(analysis.ces)`, `analysis.ces.phis`) | always a `CauseEffectStructure`; the distinctions are `analysis.ces.distinctions` |
| `pyphi.models.Concept`, `System.null_concept`, and the short `pyphi.convert` names (`b2l`, `sbn2sbs`, ...), which rc3 kept as aliases | removed. {doc}`migration-2.0` has the new names |
| `SystemIrreducibilityAnalysis.to_pandas()` column `system` | `subset` |
| `pyphi.models.pandas.record_to_series` | removed; `to_pandas()` always returns a `DataFrame` |
| `AnalysisEstimate.compute == "full"` | `None`, as the `compute=` argument spells the full analysis |
| `AnalysisEstimate.distinction_units` | `distinction_seconds`. The times of the other steps are `system_partition_seconds` and `specified_state_seconds` |

### Plots

| Release candidates | 2.0 |
| --- | --- |
| The Matplotlib plots returned a graph, a figure, axes or a tuple | all return `(fig, ax)`; `plot_repertoires` no longer returns the repertoires and `plot_system` no longer returns a graph |
| `plot_system`, `plot_graph` and `ising.plot_sigmoid` drew into the current axes | they make a new figure; give `ax=` to draw into yours |
| `plot_tpm(tpm, (5, 5))` and other options given by position | keyword-only, as in `plot_tpm(tpm, figsize=(5, 5))` |
| `fig=` in `plot_tpm`, `plot_dynamics` and `plot_distribution` | removed; use `ax=` |
| `plot_distribution(..., label=, labels=)` | `unit_labels=` (the labels of the units, as a sequence) and `series_labels=` |
| `fig=` in `plot_trajectory(..., show_states=True)`, `plot_landscape(..., show_margins=True)` and `plot_phi_posterior` was ignored or drawn over | a `ValueError` if the figure needs several panels |
| `pyphi.visualize.projection.CESProjection(nodes=..., edges=..., ...)`, put together by hand | `pyphi.visualize.project_ces(ces)` |
| `plot_ces` raised a `ValueError` for a structure without distinctions | returns a figure that says so; `project_ces` still raises |
| `Theme(face_colorscale=...)` | removed; the bars of the spectrum view have the `accent_color` |
| `Theme(role_colors=...)` | removed; the scatter view uses `accent_color`, `warning_color`, `highlight_color` and `neutral_color` |

### Workflows

| Release candidates | 2.0 |
| --- | --- |
| the module `pyphi.estimate` (`from pyphi.estimate import estimate_substrate`) | `pyphi.inference`. `pyphi.estimate_substrate`, `pyphi.phi_posterior` and the classes keep their top-level names |
| `pyphi.analyze`, `pyphi.sweep` and `pyphi.optimize` as modules (`from pyphi.sweep import SweepResult`) | the modules are `pyphi.analysis`, `pyphi.sweeps` and `pyphi.optimization`; the classes are also `pyphi.Analysis`, `pyphi.SweepResult` and `pyphi.OptimizationResult`. The functions keep their top-level names |
| `analyze(..., parallel_kwargs={...})`; `parallel_kwargs=` on `Substrate.complexes` and the `pyphi.macro` search functions | `parallel=True`, `False` or `None`, and `progress=`. Finer tuning goes through the per-level options in `config.infrastructure`, with `pyphi.config.override`. `bounds=` and `prune=` on the search functions are keyword-only |
| `sweep(..., seed=)` | removed, because no random numbers are drawn; record a seed with `pyphi.provenance.save_data(..., seed=)` |
| `campaign.prepare(..., directory=d)`, `campaign.prepare_ces(..., directory=d)` | `Campaign.sweep(...).write(d, backend="htcondor")`, `Campaign.ces(...).write(d, backend="htcondor")`, with `from pyphi.campaign import Campaign`. `container_image=` and `request_disk=` belong to `HTCondorBackend`, which can take the place of `"htcondor"`. `seed=` and `ordering=` are gone |
| `campaign.status(d)`, `campaign.collect(d)`, `campaign.scope_report(d)` | methods: `Campaign.open(d).status()`, `.collect()`, `.scope_report()` |
| `units_per_job=` in `campaign.prepare` and `campaign.prepare_ces`, in work units; `pyphi.cost.units_for_runtime`, `pyphi.cost.runtime_seconds`, `pyphi.cost.SECONDS_PER_UNIT` | `seconds_per_job=` in `Campaign.sweep` and `Campaign.ces`. All estimates are in seconds now, so nothing has to be converted |
| `infeasible_threshold=` in the same functions, in work units | `warn_above=`, in seconds. The default is a day |
| `pyphi.sweep(compute=...)` accepted `"sia"`, `"ces"` or a callable | also `"distinctions"`, `"all_distinctions"` and `None` (the full analysis), as in `analyze` |
| `optimize(..., direction="minimize")`; `OptimizationResult.direction` | `goal="minimize"`; `OptimizationResult.goal` |
| `optimize(..., objective=)`; `OptimizationResult.objective_name` | `quantity=` (a callable is still accepted; `objective=` raises a `TypeError`); `quantity_name`. `best_objective` and the `objective` column of the trajectory keep their names |
| `optimize(...)` had the default `quantity="signed_normalized_phi"`, the normalized $\varphi_s$ | the default is `quantity="signed_phi"`, so the search maximizes $\varphi_s$ |
| `OptimizationResult.config_snapshot`; the entries `selection` and `verified_mip_search` of `OptimizationResult.settings` | `OptimizationResult.config`, which holds all settings of the analyses |
| `landscape_section(...)` left out parameter values for which the state can't be reached | raises an error, unless you give `on_unreachable="skip"` |
| `analyze_trajectory(..., unreachable=...)` and `phi_posterior(..., on_unreachable="record")` | unified as `on_unreachable="raise"` / `"skip"` across workflows |
| `pyphi.estimate_analysis`, `pyphi.phi_posterior` | take `formalism=`; `phi_posterior` also takes `progress=` |
| `SubstratePosterior.sample(...)` with neither or both of `seed` and `rng` raised a `ValueError` | raises a `TypeError` |
| `dynamics.simulate(tpm, initial_state, timesteps, clamp, rng, seed)` and `dynamics.mean_dynamics(tpm, repetitions, seed)` with `seed` or `rng` positional; `rng` won when both were given | `seed=` and `rng=` are keyword-only on both, and giving both raises a `TypeError` |

### Macro systems

| Release candidates | 2.0 |
| --- | --- |
| `MacroSystem.from_substrate(...)`, which always raised a `TypeError` | `MacroSystem.from_micro(...)` |
| `MacroSystem(substrate, state, node_indices, ...)` | `MacroSystem(substrate, state, macro_units=..., ...)` with `subset=` keyword-only; `MacroSystem.from_micro` is preferred |
| `pyphi.macro.SearchBounds(max_constituents=...)` | `SearchBounds(max_micro_units=...)`, because it limits the micro units in a macro unit, whose constituents can be macro units too |
| `pyphi.macro.estimate_search(bounds, n, limit)`; `SearchBounds.estimate(substrate, limit)` | `estimate_search(substrate, *, bounds=None)`; `SearchBounds.estimate(substrate)`. There is no `limit`, because counting takes well under a second |
| `SearchEstimate.assemblies_upper_bound`; `SearchEstimate.truncated` | `distinct_systems_upper_bound`, which was the same number; `truncated` is removed, because the counts are always complete |
| `SearchEstimate.construction_keys_upper_bound` | removed; it counted tables that a search no longer computes |
| `ExcludedCandidate.gated`; `EvaluationRecord.gated` | `candidate.phi is None` |
| `DecompositionVerdict(constituents, background_apportionment, verdict)` | a required `micro_grain` field (the candidate's update grain τ) comes before `verdict`, and `intrinsic_units(...).verdicts` holds one verdict per decomposition and update grain, where rc3 held one per decomposition |

### Actual causation and perception

| Release candidates | 2.0 |
| --- | --- |
| `TransitionSystem.from_substrate(substrate, before_state, after_state, cause_indices, effect_indices, direction, partition)` | `cause_system` or `effect_system` of a `Transition(substrate, before_state, after_state, cause_indices, effect_indices, partition=...)`. Both are `System` objects |
| `pyphi.actual.events(..., nodes)`, and `indices=` on `true_events` and `extrinsic_events` | `subset=` on all three, keyword-only |
| `major_complex=` on `true_events` and `extrinsic_events` | `maximal_complex=` |
| `MatchingResult.world_differentiation`, `noise_differentiation`, with a value for each trial | `world_by_trial`, `noise_by_trial`. The old names now give the means |
| `MatchingResult.subsequence`, the window `(a, b)` with the largest estimate | `window_length`. All windows of one length have the same expected value, so PyPhi averages over them |
| `Transition(..., partition, noise_background)` positional; `PerceptualSystem(substrate, system_indices, sensory_indices)`; `TriggeredTPM(array, sensory_indices, ...)`; `build_triggered_tpm(substrate, sensory_indices, ...)` | `partition=`, `noise_background=`, `system_indices=` and `sensory_indices=` are keyword-only |
| `actual.directed_account(transition, direction)`; `Transition.find_mice` | `actual.account(transition, direction)`; `Transition.find_causal_link` |
| `allow_neg` positional on `Transition.find_causal_link` and `find_mip`; `mechanisms`, `purviews` and `allow_neg` positional on `actual.directed_account` | keyword-only, on `actual.account` in place of `directed_account` |
| `actual.sia(..., **kwargs)` and the `System` mechanism queries (`find_mip`, `find_mice`, ...) with `reduce_func`, `shortcircuit_func`, `map_func` or other parallel-map options | `actual.sia` takes `parallel=` and `progress=`; the `System` queries take `parallel`, `progress`, `chunksize` and `sequential_threshold`. Anything else raises a `TypeError` |

### Configuration, examples and imports

| Release candidates | 2.0 |
| --- | --- |
| `ConfigSnapshot.as_kwargs()` and `FormalismConfig.as_kwargs()` (rc1–rc4) | removed (flat kwargs dropped colliding fields like `version`); pass `config.override(snapshot)` directly or use `snapshot.as_overrides()` |
| The tie rule `"NONE"`, for example in `purview_tie_resolution` | removed, because it compared nothing. Leave it out of a list of rules. If it was the only rule, PyPhi took the first candidate instead of the best, so compute the result again with the default |
| Per-level parallel defaults `parallel_*_evaluation["parallel"] = False` (rc1–rc4) | the five recommended levels (`complex`, `distinction`, `partition`, `purview`, `macro_system`) now default to `True`, so setting `pyphi.config.parallel = True` enables parallelism uniformly |
| `examples.fig1a_substrate()`, `fig4_substrate()`, `fig4_system()`, and the rest of the unprefixed 2014 examples | `examples.iit3_2014_fig1a_substrate()`, `iit3_2014_fig4_substrate()`, `iit3_2014_fig4_system()`, and so on |
| `pyphi.provenance.save_json`, `save_npz` and `save_dataframe` | `pyphi.provenance.save_data`, which writes JSON unless you give `format="npz"` for arrays or `format="parquet"` for a table. `read_metadata` can still read the old files |
| `pyphi.parallel.map_reduce(..., ordered=, shortcircuit_callback=)`; `pyphi.parallel.get`, `shortcircuit`, `false` | removed. The results always have the order of the items, and the last one shows whether the computation stopped early |
| `chunksize`, the number of items that a worker gets at a time | the largest number; PyPhi usually sends fewer, so that the workers finish together |
| The option `cache_potential_purviews` | removed; a configuration file that contains it still loads |
| `System.cache_info()`; `pyphi.cache.register`, `unregister`, `ContentCache` | `pyphi.cache.info()["repertoires"]`; the others are removed. `pyphi.cache.info()` gives `hits`, `misses`, `maxsize` and `currsize` for each cache |
| `from pyphi import *` bound the internal modules `cache`, `combinatorics`, `constants`, `data_structures`, `deferred`, `log`, `node`, `protocols`, `registry`, `relabel`, `serializable` and `utils` | the star import binds the public names only; import those directly (`from pyphi import utils`) |

(files-of-release-candidates)=
## Files

PyPhi 2.0 has a new file format. It can't load files that a release candidate saved, and the
release candidates can't load its files, so compute the results again. To read an old file, for
example to compare its values with new ones, install the version that saved it in a separate
environment. Later versions of PyPhi will load the files that 2.0 saves.
