(upgrading-from-rc)=
# Upgrade from a release candidate

This page is for code and results from the release candidates of PyPhi 2.0, rc1 to rc4.
Files that they saved cannot be loaded ([Files](#files-of-release-candidates)). Some analyses
give different values now, some calls raise an error, and many names have changed without an
alias. If you used rc4, you can skip the parts about rc1 to rc3: rc4 already uses the new
behavior in those cases.

(audit-earlier-analyses)=
## Results to recompute

Recompute a result if any of the following applies to it.

### IIT 4.0

- **Units with different numbers of states.** A cut connection now counts as log₂ *k*
  bits when φ is normalized, where *k* is the number of states of the unit it comes from.
  Every connection used to count the same. The minimum partition can change, and with it
  $\varphi_s$, the distinctions, the relations, and Φ.
- **φ close to zero.** Values below about 10⁻¹³ were previously treated as 0. Now φ is 0
  only if a partition makes no difference beyond floating-point representation error for
  values such as 0.3 ({doc}`/theory/ties`). So a system with a very small $\varphi_s$ can be
  a complex, and a partition that makes no difference always wins over one with a small
  effect. The same holds if the cause or effect state of the system is almost certain, which
  limits $\varphi_s$ in the 2026 version.
- **$\varphi_s = 0$ because the specified states tie.** If the states that a system could
  specify tie and are mirror images of each other, $\varphi_s$ is the value that they have in
  common. The release candidates did not always recognize this. They missed it if the mirror
  image exchanges the states of a unit, such as OFF and ON, and could miss it if causes or
  effects of mechanisms tie as well. They gave $\varphi_s = 0$, with
  `NONUNIQUE_SYSTEM_STATE` in `sia.reasons`, so a search could miss the complex and find
  smaller ones in its place.
- **Units that are OFF although they are almost always ON.** If the probability of that is
  below about 10⁻⁴, the release candidates could miss that several partitions tie. They
  calculated P(OFF) as 1 − P(ON), and a small P(OFF) then has a relatively large rounding
  error. φ of a cause or an effect was too low, and Φ too low or too high. In random networks
  of three units with probabilities of 10⁻⁵ to 10⁻⁸, Φ was wrong in 70 of 160, by up to 46%.
  $\varphi_s$ was right in all of them.
- **Φ of a system with $\varphi_s = 0$ whose specified states tie.** The structure is now that
  of the state with the largest Φ, as it was already if $\varphi_s > 0$. The release candidates
  selected one of the states without comparing them, so Φ could be too small. It could also
  change if ON and OFF were exchanged for a unit. This affects many small networks,
  particularly deterministic ones.
- **Purviews that you chose yourself** with `purviews=`. If one of the units of a purview has
  no connection with the mechanism, `find_mice` gave φ = 0. Now such a purview has its own φ.
- **Partitions that you chose yourself**, as in `system.sia(partitions=...)`, for a network with
  `cm=`. If the system is not strongly connected, $\varphi_s$ was 0 without evaluating these
  partitions. Now they are evaluated.
- **Units in non-ascending order**, as in `system.find_mip(direction, (1, 0), (1, 2))`.
  `find_mip` and the methods for forward repertoires and forward probabilities could give a
  wrong value. `find_mice`, `distinction`, and the cause-effect structure were unaffected.
- **A mechanism that you gave twice** to `ces.fold(...)` or `ces.induce(...)`, or in actual
  causation as one of the `mechanisms=` of an account. It counted twice.
- **`external_indices=` or `background_state=` of a `System`.** They changed the effects but
  not the causes, so $\varphi_s$ and Φ mixed two backgrounds. They are an error now, except
  with `background_conditioning="CONDITION_CURRENT_STATE"`.
- **The partition scheme `"EDGE_CUT_BIDIRECTIONAL"`**, for a network without `cm=`. $\varphi_s$
  was often too high.
- **`shortcircuit_sia=False` under the 2023 version.** A system that specifies no cause or no
  effect could have $\varphi_s > 0$. Now it has $\varphi_s = 0$. `landscape_section`, `perturb`,
  and `optimize` also use this setting.
- **Structures with very many ties.** If a warning reported that PyPhi was "resolving greedily",
  Φ may be too small. `ces()` and `analyze` now find the largest Φ for many more of these
  structures, and raise an `UnresolvedCompositionError` for the others.

### IIT 3.0

- **A measure given to a call**, as in `system.find_mip(..., mechanism_measure="L1")`. It was
  ignored, and φ was computed with the configured measure.
- **`mechanism_phi_measure="PSQ2"` together with `ces_measure="EMD"`.** The distance between
  two concepts did not compare their repertoires over all units, so Φ was wrong. For the
  `basic` example, it is 10.27, where it was 12.14.
- **`ces_measure="SUM_SMALL_PHI"`, if Φ was negative or you looked for complexes.** The
  difference between the summed φ of the whole and the partitioned system had a sign. A partition
  can add φ, so Φ could be negative, and then the system could not be a complex. Now Φ is the
  smallest absolute difference (Gomez et al. 2021, Section 5.2), and such a system can now be a
  complex.
- **`pyphi.formalism.iit3.concept` while another version of IIT was selected.** The result
  mixed the two versions. This is an error now.

### Actual causation

- **Causes and effects that tie.** α was rounded before the candidates were compared, so some
  ties were missed, and the cause or effect that PyPhi reported could be too large. If two
  inputs of a noisy OR gate are ON, for example, PyPhi could report both together as the
  cause of its output, although each of them alone has the same α. Now it reports one of
  them, and `extended_purview` lists both.
- **`allow_neg=True`.** Most links with a negative α were left out. Now an account keeps them,
  and α is the smallest value over all partitions.
- **$\mathcal{A}$ for one direction**, as in `pyphi.actual.sia(transition, Direction.CAUSE)`, for a
  network with `cm=`. It was 0 whenever the units of the transition were not all connected. This
  is right only for causes and effects together. The partitions for one direction separate only
  the units whose causes or effects are sought (Albantakis et al. 2019, Eqs. A1 and A2).
  `nexus` and `causal_nexus` left out such transitions, too. Without `cm=`, they no longer
  consider units without outputs as causes, nor units without inputs as effects. In rc4, the
  causal nexus for one direction could contain such units, which have no effect.
- **Labels given to `Transition.state_probability`.** The result was the probability of another
  state.

### Searches over grains

- **Candidates with several descriptions.** A macro unit or a system now counts once, even if
  it can be described in several ways. The copies used to tie, so that none of them was a
  complex. This happened with `apportionment="ENUMERATE"`, and if both `max_depth` and
  `max_update_grain` were above 1.
- **`pyphi.macro.is_intrinsic_unit` for a unit that is made of macro units.** It did not check
  these constituent macro units. They must now satisfy the same requirements, as in a grain
  search.
- **A history of micro states that cannot occur**, given to `MacroSystem.from_micro`. PyPhi
  computed φ for it. This is an error now.

### Perception and matching

- **Structures that stimuli trigger.** If you unfolded them with `Substrate.ces` or `System`,
  PyPhi treated the sensory units like any other units outside the system: for causes, it
  inferred their previous state from the current one. Under IIT 4.0, $\varphi_s$, Φ,
  perceptual richness, D_p, and matching then depend on how the sensory units would change by
  themselves. In the paper, this is "irrelevant as these units are always clamped" (Mayner,
  Juel & Tononi 2024, S1 Text). The new method
  {meth}`~pyphi.matching.PerceptualSystem.perceptions` of `PerceptualSystem` holds them at
  the stimulus for causes, too.
- **D, D_p, and matching.** A distinction that several stimuli trigger with the same mechanism,
  purviews, states, and φ counts once. It used to count again for every stimulus that gave it
  another repertoire. In such cases, D and D_p were usually too high, and matching too low.
- **`subsequence_max=True`.** All windows of the same length have the same expected value, so
  PyPhi now averages over them before it takes the maximum. It used to take the window with
  the largest estimate, which made matching too high.
- **Inputs from units outside the sensory interface.** `PerceptualSystem` set these units to 0.
  This is an error now.
- **A stimulus with too few or too many states.** PyPhi used the response to another stimulus.
  This is an error now.

### Networks and transition probabilities

- **A pandas table given to `Substrate`.** PyPhi took its rows and columns in the order in
  which they came. pandas often sorts the states so that the last unit changes fastest, for
  example in `groupby`, and such a table became another network. Now PyPhi reads the names of
  the rows and columns ({ref}`tables-from-pandas`).
- **Several recordings given to `pyphi.estimate_substrate`.** PyPhi read a list of two
  recordings of equal length as the states before and after each transition, so the estimate
  was wrong. Now it joins their transitions ({ref}`passive-recording`).
- **Integers as names of states**, such as `state_space=((1, 0), (1, 0))`. PyPhi could take a
  state that it had returned itself for another one, and $\varphi_s$ was wrong. This is an
  error now.
- **`Substrate.inactivate`.** The inactivated unit kept its own probabilities. The causes of a
  system depend on how probable they make the current state of all units, so $\varphi_s$ of the
  other units could be wrong. Now the unit itself is fixed in its state and has no inputs. The
  state that you analyze has to contain this state.
- **`validate_connectivity=False` with a `cm` that omits connections.** PyPhi held such an
  input in its current state if it came from outside the system. Now it averages over the
  input, as {meth}`Substrate.lesion <pyphi.substrate.Substrate.lesion>` does.
- **Very small probabilities.** A state-by-state TPM lost probabilities below about 10⁻¹⁶ when
  it was converted. Units that follow a rule such as `"sigmoid"` lost them for being OFF, so
  PyPhi refused states that are possible. PyPhi accepted units that depend on each other
  within a time step by less than about 10⁻¹³. A state with a probability below about 10⁻³⁰⁸
  was called unreachable. PyPhi inferred no connection from a difference below about 10⁻¹³.
  This is still so for a state-by-state TPM, where such a difference can be a rounding error.
  Check cause repertoires of rare states, TPMs over several steps, and connections inferred
  from small differences.
- **Gates in `create_substrate`.** `"and"`, `"or"`, and `"xor"` used only the first two inputs of
  a unit, and `"copy"` and `"mismatch_corrector"` only the first. Now `"and"` and `"or"` use
  all of them, and the others raise an error if there are too many. If a unit combined several
  mechanisms, the `input_weights` of the last one applied to all of them. Units that you
  numbered from 1 instead of 0 got the wrong inputs. This is an error now.
- **Gates in `build_substrate`.** `"and"`, `"or"`, `"nand"`, `"nor"`, `"parity"`, and `"nparity"`
  now ignore weight magnitudes. With weights other than 1, they used to be other gates.
  For example, `"or"` with two weights of 0.5 was ON only if both inputs were ON. The old
  rules for `"and"` and `"or"` are called `"logical_and"` and `"logical_or"`. The rule `"sor"`
  ignored its `floor`.
- **Time scales.** `pyphi.timescale.run_cm` lost connections over many steps, for example over
  33 steps of four units that are all connected. `run_tpm` ignored a dependence between units
  within a time step if it was below about 10⁻⁸. This is an error now.
- **The example network `marshall_2023_fig1_substrate`.** It now follows the truth table in the
  paper. $\varphi_s$ is the same, but the distinctions and Φ are different.
- **A recording of one time step**, given to `pyphi.estimate_substrate`. It contains no
  transition, so the result reflected only the prior. This is an error now.
- **A state given as a dict** to `sweep` or to a simulation. PyPhi took its keys as the state.
  This is an error now.

### Settings and your own functions

- **`config.override` in several threads, or around a `yield`.** The settings applied to all
  threads, so a calculation could use those of another thread. If two blocks overlapped, the
  settings of one of them could stay active for the rest of the session.
  `analysis.sia.config` shows which settings a result was computed with.
- **The tie rule `"NONE"`**, if it was the only rule, for example in `purview_tie_resolution`.
  PyPhi took the first candidate instead of the best. The rule is gone.
- **A `mip_tie_resolution` or `sia_tie_resolution` starting with a rule other than
  `NORMALIZED_PHI`, `SIGNED_NORMALIZED_PHI`, or `PHI`.** PyPhi chose the minimum partition by
  this rule, for example the one with the largest φ for `["NEGATIVE_PHI"]`. So φ,
  $\varphi_s$, or the Φ of IIT 3.0 was usually too large. Such a setting is an error now.
- **A `precision` of your own together with a version of IIT 4.0.** `formalism=` and the presets
  `pyphi.iit4_2023` and `pyphi.iit4_2026` left your custom value unchanged. Now they set it to
  13. The precision decides which values tie, so the result can be different.
- **`mechanism_measure=` in the functions `find_mice` and `distinction` of `pyphi.formalism`.**
  It was ignored, and φ was computed with the configured measure.
- **Results given to `System.ces(sia=..., distinctions=...)`.** PyPhi compared only the units
  and the state, so it accepted results of another network or with other settings. This is an
  error now.
- **Signed values of reducible systems**, `signed_phi` and `signed_normalized_phi`, from
  `landscape_section`, `perturb`, and `optimize`. They belonged to an arbitrary partition with
  $\varphi_s \le 0$. Now they belong to the partition with the lowest normalized value, and
  `partition_margin` reports the gap between it and the second lowest, unless both are negative.
- **Custom measures, partition schemes, and tie rules.** With `disk_cache_results`, a result
  could come from an earlier version of your function. With `parallel=True`, PyPhi used its own
  function if yours had the same name. A campaign did this, too.
- **A function of your own that opens a file by a relative path**, with `parallel=True`. The
  workers stayed in the folder in which they had started. After `os.chdir`, they could read a
  file of the same name in that folder.
- **Your own partition scheme for systems.** If it can yield partitions that leave the system
  strongly connected, and did not have the attribute `may_yield_non_disconnecting_cuts`,
  $\varphi_s$ was too small.
- **Your own version of IIT.** `System.ces()` and `pyphi.analyze` computed $\varphi_s$ with
  PyPhi's own method instead of your `evaluate_system`.

### Results of rc1 to rc3

- **`subset=` or `formalism=` given to a method.** `Substrate.sia`, `complexes`,
  `maximal_complex`, `irreducible_sias`, `all_sias`, and `System.sia` ignored both. They
  analyzed the whole substrate, with the version of IIT that was configured.
- **A version of IIT set on its own, in rc3.** Writing
  `pyphi.config["formalism.iit.version"] = "IIT_4_0_2023"` changed the version recorded with
  the results, but not the measures they were computed with. This is an error now. Use
  `formalism="IIT_4_0_2023"` or the preset.
- **Complexes among your own `candidates=`, in rc3.** If you gave a system twice, for
  example as `(1, 2)` and `(2, 1)`, the two copies excluded each other, and the search could
  miss the complex. `candidates=("A", "B")` is now one candidate with two units, where rc3
  read it as two candidates.
- **Searches over grains.** They discarded systems that can be reached only through the past of
  the background. They also compared a candidate unit with units that update less frequently
  than it does (Marshall et al. 2026, Eq. 17), and candidates with $\varphi_s = 0$ took part in
  exclusion. For all these reasons, the search can find other complexes now.

Then check how certain a structure is. `ces.reading_status` is `"indeterminate"` if several
different structures have the same Φ, and the one you get is only a representative
({doc}`/howto/tie-breaking`).

## Results that look different

- **`System.distinctions()`** returns only the distinctions that are {term}`congruent` with
  the state that the system specifies, as in `ces.distinctions`. It used to return all of
  them, so their number and the sum of their $\varphi$ could be too high for the structure.
  `System.all_distinctions()` still does. If you computed relations from them with
  `pyphi.relations.relations`, there were too many of these as well.
- **`substrate.cm` and `system.cm`** contain the connections that are in the probabilities.
  Without `cm=`, every unit appeared to be connected to every other one. Two networks with the
  same probabilities are equal, whatever `cm` they were given.
- **φ and Φ under IIT 3.0** are no longer rounded to six decimal places. For the `basic`
  example, Φ is 2.3125, where it was 2.312499.
- **`normalized_phi`** is smaller by the factor log₂ *k* for units with *k* > 2 states. If all
  units have the same number of states, nothing else changes.
- **Tied partitions when φ = 0.** A result with φ = 0 lists only one minimum partition,
  because one is enough to show that φ is 0. With `shortcircuit_sia=False`, the ties used to
  include every partition that makes no difference. Ties with φ > 0 are still complete, unless
  more than 65,536 partitions tie.
- **The partition that a result shows**, if several tie for the minimum, or if φ = 0. A
  different tied partition may be reported than before, for both systems and mechanisms. For a
  system with $\varphi_s > 0$, it no longer depends on the order in which you list the units,
  unless more than 65,536 partitions tie. The same holds for `sia.runner_up` if several
  partitions tie for second place, and these can have different values of $\varphi_s$, so
  `sia.runner_up.phi` can change.
- **Reasons for φ = 0.** A mechanism that is reducible over every purview has an empty purview
  and the reason `CONNECTIVITY_REDUCIBLE` or `TPM_REDUCIBLE`. These indicate whether the
  connections or the transition probabilities rule out every purview. The reason used to be
  `NO_PURVIEWS`, or there was none, and the cause or effect had one of the purviews with φ = 0.
- **Margins of tied purviews and states.** Each of them has a `purview_margin` and is
  `effectively_tied`, where only the first one was. No state is its own `runner_up_state`.
- **`if ces:`** is true if the structure has a distinction. It used to be true if $\varphi_s > 0$.
  A cause or an effect is true if its φ is positive, where it was always true.
- **`==`** between two distinctions compares both the cause and the effect; between two
  complexes it also compares their macro units; and between two causal links it compares all
  tied purviews. Two partitions of a mechanism are equal even if their parts are in a different
  order. The structures of the same system with its units in two orders are equal after
  `ces.relabel(mapping)`. In the release candidates, they were not.
- **Causal links of a transition whose units are not all connected.** `pyphi.actual.sia` returns
  them, although $\mathcal{A}$ is 0. The account of such a result used to be empty.
- **`is_maximal`** is true for every complex that has the highest $\varphi_s$. It used to be true
  only for the first of them.
- **The labels of a system, a transition, or a result.** `unit_labels` contains only the labels of
  its own units, in the order of `unit_indices`. `node_labels` contained those of the whole
  network, so replace `system.node_labels[i]` with `system.unit_labels.index2label(i)`.
- **Labels.** Units without labels are called `u0`, `u1`, and so on, where they were `n0`, `n1`.
  If a network has a label with several letters, commas separate the labels in a set of
  units, as in `V1,MT`, where it was `V1MT`. Single letters are still joined, as in `AB`. The
  state of a unit whose label has no letters is a subscript, as in `7₀`.
- **Partitions** have the same short description everywhere, such as
  `2 parts: AB | C; cut C→AB`.
- **Tables.** Sweeps, landscapes, optimizations, and campaigns describe a system with the same
  columns, some of them new, and missing numbers are `NaN`. The table of a TPM names its
  levels by the labels of the units, and `to_xarray()` its axes, as in `A_now` and `A_next`.
- **The column `subset`** has the labels of the units in every table, as in `("A", "B")`, where
  it had their indices. So do the column `complex` of a `phi_posterior` and
  `SweepResult.skipped`. `substrate.unit_labels.coerce_to_indices(subset)` gives the indices.
- **The `binding_matrix()` of a Φ-fold** leaves out units that none of its relations contains.
  They had only zeros.
- **`a.diff(b)`** lists a relation whose φ changed as `relation_changed`, where it was listed as
  lost and as gained. It also compares the specified states. If two values are equal apart
  from rounding errors, `delta_phi` is 0, where it could be `1e-16`.
- **`explain()`** of an analysis. The finding `requirement_binding` lists all the terms that
  determine $\varphi_s$, as in `differentiation (CAUSE, EFFECT)`. It had only the first one, as in
  `differentiation`, and its direction separately.
- **`pyphi.automorphism.are_structures_isomorphic`** is `True` even if only one of two equal
  structures lists its relations (`relation_computation="CONCRETE"`), where it was `False`.
- **Random numbers.** For an array with the probability that each unit is ON,
  `dynamics.simulate` and `mean_dynamics` give another trajectory for the same seed than
  before, and `relations.sample` draws other relations. So do `phi_posterior` and
  `SubstratePosterior.sample` with networks. `optimize` can try other networks for the same
  seed if it maximizes a signed value.
- **A list of two arrays given to `estimate_substrate`** means two recordings. If the arrays
  are the states before and after each transition, give a tuple, `(current, next)`.
- **`pyphi.optimize`** maximizes $\varphi_s$ by default, and no longer the normalized $\varphi_s$.
  It continues if the state is unreachable at all points that it has tried so far, where it used
  to stop and return `NaN`.
- **`System.to_networkx()`** leaves out the connections that the partition of the system cuts.
- **The `residue` examples.** The units C, D, and E, which have no inputs, are ON with
  probability 0.5, where they kept their state. The repertoires and φ are the same, but the
  network can reach more states.

### What looked different in rc1 to rc3

- **Tables.** `to_pandas()` always gives a `DataFrame` with a plain index. For a single
  object it has one row, where it used to be a `Series`, so read a value with
  `df["phi"].iloc[0]`. The `mechanism` of a distinction and the θ of a landscape are columns
  now, and `set_index("mechanism")` restores the old form.
- **`SweepResult.df`** always starts with the columns `substrate`, `formalism`, `subset`, and
  `state`, where a sweep over several of them used to have a `MultiIndex`. `subsets=("A",
  "B")` is one subset with two units. If you give a subset or a version twice, it runs once,
  but a repeated state gives a row each time. The result of your own `compute` function is in
  the column `value`.
- **States.** A purview's label shows the state that the mechanism specifies, where it was the
  current state. Under IIT 3.0, `sia.current_state` is the state of the system, where it was
  the state of the whole substrate.
- **`sia.runner_up`** is `None` if $\varphi_s = 0$, because one partition that makes no
  difference is enough to show that. For the current version of IIT, its values are those
  before the requirement for intrinsic information. `gap` is new.
- **Labels of macro units** are the labels of their constituents, such as `AB`, instead of
  `n0` and `n1`.

## Calls that are errors now

- **An option with its former name**, as in `pyphi.config.formalism.iit.version` or
  `pyphi.config["numerics.precision"]`. Options are no longer in groups, and some have a clearer
  name. The table under [Options](#former-option-names) lists these.
- **A configuration file from a release candidate**, for the same reason. Write each option without
  its group, as in `precision: 13`. A file that `pyphi.config.to_yaml` wrote contains all options.
  Keep only those that you changed yourself. The others would replace the new defaults, and PyPhi
  would compute on one core even with `config.parallel = True`.
- **States that no state leads to.** `Substrate.complexes`, `all_sias`, `irreducible_sias`, and
  the search over grains raise a `StateUnreachableForwardsError`, where they found no
  complexes. So does `sweep` with `subsets="all"`, which left out the state.
  {doc}`/reference/errors` explains the error.
- **Structures that cannot be determined** raise an `UnresolvedCompositionError`, unless
  heuristic fallback is permitted and you set `allow_greedy_composition=True`.
- **Results of another network or with other settings.** `ces(sia=..., distinctions=...)` checks
  that what you pass was computed for the same network, units, and state with the same settings.
  For distinctions that you constructed manually or computed over chosen purviews, add
  `allow_unverified=True`.
- **An iterator, such as a generator, as a set of units or as a state.** Give a list or a
  tuple.
- **A Python `set` where the order matters**, as for `unit_labels`, `state_space`, or a state.
  Its order can differ from one run of Python to the next.
- **An array of a shape that is not one of the valid forms of a TPM**, such as (2, 4, 3). PyPhi
  read it as a TPM of three binary units because it has 24 entries.
- **A pandas table whose labels do not match**, or in which a state is missing or occurs twice.
- **Requests that would fill the memory** raise a `WorkLimitExceeded`: a sweep of more than 10
  million combinations, an estimate for more than 22 binary units, a list of more than 10
  million relations, and a search over grains with more than a million candidate systems. The
  last limit is `SearchBounds(max_systems=...)`. Φ and the number of relations do not require
  materializing the list.
- **A campaign with a measure, a partition scheme, or a tie rule that you registered.** Its tasks
  start Python anew, so they do not have your registered function.
- **φ of a macro system under IIT 3.0**, as in `macro.sia(formalism="IIT_3_0")`. PyPhi's
  macro units follow Marshall et al. (2026), who define φₛ for them under IIT 4.0. The release
  candidates gave a value. {doc}`migration-2.0` shows how to analyze the macro TPM as an ordinary
  network.
- **Partitions or states of another mechanism** in `System.find_mip` and `evaluate_partition`. The
  result could be a value that is not the φ of the mechanism that you asked for. Under IIT 3.0,
  which has no specified states, `state=` is an error there and in `cause_info`, `effect_info`,
  and `cause_effect_info`. It was ignored.
- **`pyphi.actual.sia` of a transition that is already partitioned.** $\mathcal{A}$ compares a
  transition with its partitions, and could be negative here. `transition.apply_partition(None)`
  restores the connections. `account` raises an error for a mechanism with a unit outside the
  transition, which it used to leave out.
- **`System.sia()` of a system with a partition.** The release candidates dropped the
  partition without saying so. To do the same, call `system.apply_partition(None).sia()`.
- **A mechanism or purview with a unit outside the system.** The release candidates raised a
  `KeyError` for some of these, and gave φ = 0 or a repertoire for others.
- **Integers as names of states**, such as `state_space=((1, 2), (1, 2))`. An integer in a
  state is always the position of the unit's state in its list, as in results. Names are
  strings, such as `("OFF", "ON")`.
- **A state or unit that does not exist**, such as −1, or a state given as a dict.
- **`landscape_section` at a parameter value for which the state cannot be reached.** The value
  was left out. To do the same, add `on_unreachable="skip"`.
- **Networks from rules.** `create_substrate` and `build_substrate` reject units numbered from 1,
  a pattern without one state for each input, infinite weights, and a gate with too many inputs.
- **A conversion that would change probabilities.** The functions in `pyphi.convert` reject entries
  that are not probabilities and rows that do not sum to 1. A state-by-unit TPM has only the
  probability of state 1. A conversion to it fails if a probability of state 0 is so small
  that it cannot be calculated from this one, below about 10⁻¹⁰. 0 itself is no problem.
- **Relations of all distinctions.** `pyphi.relations.relations` accepts only distinctions that are
  congruent with the state that the system specifies. `relations.sample(0)` is an error, too.
- **Two overlapping blocks of `config.override`** raise a `RuntimeError` if they end in the wrong
  order. `config.override` raises a `TypeError` as the decorator of a generator or an `async`
  function, on which it had no effect.
- **Modifying a result (such as `sia.phi = 0`), a relation, or a collection of distinctions**,
  as well as comparing systems, or results of different kinds, with `<` or `>`.
- **Two distinctions of the same mechanism** in one collection. Φ counted both.
- **An empty string as a label, and labels that differ only in their case**, such as `"a"` and
  `"A"`. PyPhi shows the state of a unit by the case of its label.
- **A preset with asterisks together with one of its options**, as in
  `config.override(**pyphi.iit4_2023, precision=6)`. Leave them out:
  `config.override(pyphi.iit4_2023, precision=6)`.
- **`mechanism_phi_measure="INTRINSIC_INFORMATION"`.** This measure is for systems.
- **`pyphi.measures.distribution.intrinsic_differentiation`** with the state of a purview. The
  state is an index into the repertoire, so it needs one entry for each unit of the network,
  with 0 for the units outside the purview.
- **A misspelled option** of `pyphi.relations.concrete_relations`, such as `max_degre=2`. It was
  previously ignored, including by `relations(..., relation_computation="CONCRETE")`.

### Calls that rc1 to rc3 accepted

- **Unknown arguments.** Methods that ignored an argument they did not recognize now raise a
  `TypeError`. This includes misspelled options of a unit function in `build_substrate`.
- **Unknown or impossible settings** raise a `ConfigurationError` when you write them, where
  rc3 raised a `KeyError` or accepted them. Examples are a wrong option name, an unregistered
  measure, and `parallel_workers = 0`.
- **Changed presets.** `pyphi.iit3`, `pyphi.iit4_2023`, and `pyphi.iit4_2026` cannot be
  modified. Copy one with `dict(pyphi.iit3)` and pass it to `config.override`. `formalism=`
  accepts only the original presets, where rc3 ignored your changes.
- **States that cannot occur.** `System.sia()` and `System.ces()` raise a
  `StateUnreachableForwardsError`, where rc3 gave Φ = 0.
- **A string as a subset.** Write `subset=("A", "B")`, because `subset="AB"` is an error.
- **IIT 3.0 quantities.** `cause_info`, `effect_info`, and `cause_effect_info` raise a
  `TypeError` outside IIT 3.0, unless you give a `repertoire_distance=`.
- **`background_conditioning="CONDITION_CURRENT_STATE"`** cannot be used in a search over
  grains, because the cause probabilities of a macro system are not defined for it. rc3 ignored
  the option there.

## Names and arguments

"(since rc4)" means that rc4 already has the new name or argument.

### Systems and substrates

| Release candidates | 2.0 |
| --- | --- |
| `System.from_substrate(substrate, state, nodes)` | `System(substrate, state, subset=nodes)` (since rc4) |
| `System(substrate, state, node_indices)`, positional or as `node_indices=`; `Substrate.sia(state, indices)` and `ces`, positional or as `indices=` | `subset=`, keyword-only (since rc4) |
| `Node`, `system.nodes`, `pyphi.node.generate_nodes`; `system.indices2nodes(indices)` | `system.units`; `system.indices2units(indices)`. Each `UnitState` has an `index`, a `label`, and a `state`. The transition probabilities of a unit are `system.cause_marginal.factor(index)` and `system.effect_marginal.factor(index)`, and its inputs are `np.flatnonzero(system.cm[:, index])`. The units of a substrate are in `substrate.units` |
| `NodeLabels`; the arguments and attributes `node_labels`, `node_indices`, `n_nodes`, `from_nodes`, `to_nodes` | `UnitLabels`; `unit_labels`, `unit_indices`, `n_units`, `from_units`, `to_units`. `unit_labels` of a system, a transition, or a result has only the labels of its own units; those of the whole network are in `system.substrate.unit_labels` |
| `labels2indices`, `label2index`, `indices2labels`, and `set_case_by_state` of the labels | `coerce_to_indices` and `coerce_to_labels`, which take indices or labels, and `label_string(units, state)` |
| `nodes=` in `pyphi.connectivity.is_strong` and `is_weak`, in `pyphi.utils.state_of` and `substate`, and in the methods of the labels; `node_subset=` in `substate` | `units=`; `subset=` |
| `candidates=` positional on `Substrate.complexes`, `maximal_complex`, `all_sias`, `irreducible_sias` | keyword-only; it also accepts subsets of units (since rc4) |
| `pyphi.substrate.complexes(substrate, state)`, and `maximal_complex`, `all_sias`, and `irreducible_sias` in the same module | the methods of the substrate, such as `substrate.complexes(state)` |
| `pyphi.substrate.reachable_systems(substrate, indices, state)` | `reachable_systems(substrate, state, subset=...)` (since rc4) |
| `pyphi.substrate.systems(substrate, state)` | `pyphi.substrate.reachable_systems(substrate, state)` |
| `System.apply_cut` and `Transition.apply_cut`, the only name rc3 had for the method | `apply_partition` (since rc4) |
| `system.distinctions(congruent=True)` | `system.distinctions()` |
| `system.distinctions()`, which returned all distinctions | `system.all_distinctions()` |
| `system.phi_max(mechanism)` | `system.distinction(mechanism).phi` |
| `system.cause_mip`, `effect_mip`, `phi_cause_mip`, `phi_effect_mip`, `phi`; `unconstrained_cause_repertoire`, `expand_cause_repertoire`, `forward_cause_repertoire`, `unconstrained_forward_cause_repertoire`, `forward_cause_probability`, and the same names with `effect` | `find_mip`, `unconstrained_repertoire`, `expand_repertoire`, `forward_repertoire`, `unconstrained_forward_repertoire`, and `forward_probability`, with a `Direction` as the first argument |
| `pyphi.formalism.find_mip(system, ...)`, and in the same way `find_mice`, `mic`, `mie`, `distinction`, `evaluate_partition`, `sia`, `phi_max`, and the others in `pyphi.formalism.queries` | the methods of the system, such as `system.find_mip(...)`. The two rows above replace those that no longer have a method. The functions ignored an option that they did not accept; the methods raise a `TypeError`. For `mechanism_measure` in `find_mice` or `distinction`, set the option `mechanism_phi_measure` instead |
| `sia_kwargs=`, `ces_kwargs=`, `distinctions_kwargs=`, `relations_kwargs=`, and `relations=` of `pyphi.formalism.iit4.ces` and `iit3.ces` | removed. Compute a step with your own options, and pass the result to `system.ces(sia=..., distinctions=...)`. For chosen relations, use `pyphi.relations.relations(ces.distinctions, "CONCRETE", max_degree=2)` |
| `mechanisms=`, `purviews=`, `cause_purviews=`, `effect_purviews=`, `directions=`, and `only_positive_phi=` in these options and in `pyphi.formalism.iit3.conceptual_info` | `scope=pyphi.CESScope(...)`, as well as in `system.ces` and `system.distinctions` |
| `pyphi.formalism.iit3.phi(system)` | `system.sia().phi` |
| `connectivity_matrix` of a substrate or a system, `system.tpm_size` | `cm`, `substrate.size` |
| `connectivity=` in `to_networkx`, `to_graphml`, `to_adjacency`, and the functions of `pyphi.graph` | removed. The graph always has the connections that are in the probabilities. `"declared"` gave the `cm` that you had passed |
| `pyphi.graph.is_dag(substrate)`, `simple_cycles`, `in_degree`, and `out_degree` | with `graph = substrate.to_networkx()`: `networkx.is_directed_acyclic_graph(graph)`, `networkx.simple_cycles(graph)`, `graph.in_degree`, and `graph.out_degree`. The nodes of `graph` are the labels of the units, not their indices |
| `system.partition_indices`, `system.partition_node_labels` | `system.unit_indices`, `system.unit_labels` |
| `causally_significant_nodes` of a substrate and in `pyphi.connectivity` | `causally_significant_units` |
| `pyphi.connectivity.block_reducible(cm, mechanism, purview)`, `block_cm(cm)`; `pyphi.substrate.irreducible_purviews(cm, direction, mechanism, purviews)` | `pyphi.connectivity.irreducibility_test(cm, direction, mechanism)`. It returns a predicate indicating whether φ can be positive for a given purview. The old functions also rejected a purview when one of its units had no connection |
| `pyphi.connectivity.get_inputs_from_cm(i, cm)`, `get_outputs_from_cm(i, cm)` | `np.flatnonzero(cm[:, i])`, `np.flatnonzero(cm[i])` |
| `pyphi.connectivity.is_full(cm, a, b)` | `block = cm[np.ix_(a, b)]`, then `block.any(axis=0).all() and block.any(axis=1).all()`, if neither `a` nor `b` is empty |
| `pyphi.condensation.iit3_exclusion_cascade(candidates)`; `gated_exclusion_cascade(pending, evaluate_batch)` with `PendingCandidate` | `exclusion_cascade(candidates)`, which follows the configured version of IIT. Every `Candidate` needs its φₛ |
| `pyphi.condensation.exclusion_records(accepted, candidates)`; `CondensationOutcome.failed_cliques` | `find_complexes(...)`, which finds the complexes and lists what each one excludes; `CondensationOutcome.ties` |

### Networks from rules

| Release candidates | 2.0 |
| --- | --- |
| `create_substrate(node_params=..., labels=...)` | `create_substrate(unit_params=..., unit_labels=...)` |
| `"and"` and `"or"` in `build_substrate`, if the weights should count | `"logical_and"` and `"logical_or"` |
| `logical_nand_function`, `logical_nor_function`, `logical_parity_function`, `logical_nparity_function` in `pyphi.substrate_generator.unit_functions` | the rules `"nand"`, `"nor"`, `"parity"`, and `"nparity"` |
| the option `selectivity` of the rule `"sor"` | leave it out; it had no effect |
| `pyphi.substrate_generator.utils.weighted_inputs(...)`; `inputs(..., ordering=, layers=)`; `total_input_weight(unit, weights)`; `inverse_sigmoid(p, sum_w, field)`; `to_topological_ordering` | `weights, states = pyphi.substrate_generator.utils.inputs(...)`, then `weights * states`; the inputs are always listed starting from the unit's own index and wrapping around from 0; `weights[:, unit].sum()`; `np.log(p / (1 - p)) / (sum_w - field)`; removed |
| `potentiate_self(W, node_indicator, amount)`, `lateral_indices_from(W)`, and `get_cross_laterals(W, node_indicator)` in `pyphi.substrate_generator.weights` | `W + amount * np.diag(unit_indicator)`; `np.nonzero(~np.eye(len(W), dtype=bool))`; `separate_weights(get_laterals(W), unit_indicator)` |
| the argument `node_indicator` of other functions there | `unit_indicator` |

### Transition probabilities, repertoires, and measures

| Release candidates | 2.0 |
| --- | --- |
| `substrate.factored_tpm`; `Substrate.from_factored(tpm)`; `tpm.to_array()` | `substrate.tpm`; `Substrate(tpm)`; `tpm.to_joint()` |
| `pyphi.JointTPM`; `TPM` in `pyphi.core.tpm` | removed. `substrate.joint_tpm()` returns a NumPy array. `condition`, `grid_section`, `to_pandas`, and `to_xarray` are methods of `substrate.tpm` |
| `pyphi.convert.state_by_node2state_by_state`, `state_by_state2state_by_node` | `state_by_unit2state_by_state`, `state_by_state2state_by_unit` |
| `pyphi.convert.sbs_to_multidimensional(tpm)`, for `n` binary units | `tpm.reshape([2] * 2 * n, order="F")` |
| `number_of_nodes=` in `pyphi.convert.le_index2state` | `n_units=` |
| `pyphi.convert.be_index2state(i, n)`, `state2be_index(state)`, for `n` binary units | `np.unravel_index(i, (2,) * n)`, `np.ravel_multi_index(state, (2,) * n)` |
| `pyphi.convert.be2le(i, n)`, `le2be(i, n)`, `reverse_bits(i, n)` | `state2le_index(np.unravel_index(i, (2,) * n))`, for each of them |
| `pyphi.convert.nodes2indices(system.nodes)`, `nodes2state(system.nodes)` | `system.unit_indices`, `system.proper_state` |
| `FactoredTPM(..., backend=...)` | Leave `backend` out. It only stored a name |
| `tpm.permute_nodes(...)`; `tpm.subtpm(fixed_nodes=...)` | `tpm.permute_units(...)`; `tpm.subtpm(fixed_units=...)` |
| `tpm.infer_edge(a, b)` | `tpm.infer_cm()[a, b]` |
| `tpm.condition_factor(i, fixed)` | `tpm.condition(fixed).factor(i)` |
| `tpm.is_deterministic()` | `np.isin(np.asarray(tpm), (0, 1)).all()` |
| `tpm.tpm_indices()` | `range(tpm.n_units)` |
| `pyphi.core.tpm.marginalization.effect_marginal(tpm, background)` | `tpm.condition(background)` |
| `node_index=` in `pyphi.distribution.marginal` and `marginal_zero`; `all_node_indices=` in `max_entropy_distribution` and `repertoire_shape` | `unit=`; `unit_indices=` |
| `pyphi.distribution.purview_size(repertoire)` | `len(pyphi.distribution.purview(repertoire))` |
| `pyphi.dynamics.number_of_units(tpm)` | `pyphi.Substrate(tpm).size` |
| `pyphi.distribution.uniform_distribution(n)` | `pyphi.distribution.max_entropy_distribution(range(n), range(n))` |
| `pyphi.distribution.unflatten(repertoire, purview, n)` | `repertoire.reshape(pyphi.distribution.repertoire_shape(range(n), purview), order="F")` |
| `with pyphi.core.repertoire_algebra.transient_repertoires():` | `with pyphi.config.override(maximum_cache_memory_percentage=0):`, which stores no more repertoires either |
| `pyphi.core.repertoire_algebra.clear_caches(system)`, `cache_info()`, and `indices2nodes(system, indices)` | `system.clear_caches()`, or `pyphi.cache.clear_all()` for all systems; `pyphi.cache.info()["repertoires"]`; `system.indices2units(indices)` |
| `expand_cause_repertoire`, `expand_effect_repertoire`, and `forward_effect_repertoire` in `pyphi.core.repertoire_algebra` | `system.expand_repertoire(direction, repertoire)`, `system.forward_repertoire(Direction.EFFECT, mechanism, purview)` |
| `pyphi.measures.distribution.intrinsic_specification` | `generalized_intrinsic_difference` in the same module, which was the same function |
| the measures `"KLM"` and `"BLD"` | `"AID"`, the same measure |
| the measures `"IIT_4.0_SMALL_PHI"`, `"IIT_4.0_SMALL_PHI_NO_ABSOLUTE_VALUE"`, and `"APMI"`, and the functions `iit_4_small_phi`, `iit_4_small_phi_no_absolute_value`, `absolute_pointwise_mutual_information`, and `approximate_specified_state` in `pyphi.measures.distribution` | removed. No version of IIT uses them |
| `pyphi.measures.distribution.pointwise_intrinsic_differentiation(p)` | `intrinsic_differentiation(p)`, which gives the value of every state if you leave out `state=` |
| the measure `"INTRINSIC_DIFFERENTIATION"`, its registry `pyphi.measures.distribution.state_aware_measures`, and `StateAwareMeasure` and `satisfies_state_aware_measure` in `pyphi.measures.protocols` | `pyphi.measures.distribution.intrinsic_differentiation(p, state)`. No version of IIT accepted it as a measure |
| `pyphi.measures.distribution.repertoire_distance(r1, r2, direction, repertoire_distance=...)` | `repertoire_distance(r1, r2, direction, measure)`. Give both the direction and the measure |
| `resolve_actual_causation_measure(name)` and `resolve_mechanism_measure(name, alphabet_sizes)` in `pyphi.measures.distribution` | `actual_causation_measures[name]`; `resolve_mechanism_measure(name)` |
| `pyphi.measures.distribution.stateful_distribution_measures`; `StatefulDistributionMeasure` and `satisfies_stateful_distribution_measure` in `pyphi.measures.protocols` | removed; no analysis can use a measure of this kind |
| the classes of the registries of measures, such as `DistributionMeasureRegistry` and `CESMeasureRegistry` | `pyphi.measures.protocols.MeasureRegistry` |
| `emd_concept_distance` and `emd_ground_distance` in `pyphi.measures.ces` | removed; `pyphi.measures.ces.emd(C1, C2, system)` compares two structures |
| a function of your own that yields partitions, with the parameter `node_labels` | `unit_labels`. Registering the function raises a `TypeError` without it |
| the argument `nodes` of `system_partitions` and similar functions in `pyphi.partition`, and of `iit3.sia_partitions` | `units` |
| `may_yield_non_disconnecting_cuts`, an attribute of a function that yields partitions of a system | not needed. Partitions that leave the system strongly connected are never considered |
| `pyphi.partition.system_partitions(..., filter_func=...)` | `filter(function, pyphi.partition.system_partitions(...))` |
| `pyphi.partition.complete_joint_partition(mechanism, purview)`, `CompleteJointPartition` | `JointPartition(Part((), purview), Part(mechanism, ()))`, with both names from `pyphi.models.partitions` |
| `pyphi.partition.atomic_joint_partition(units)`, `AtomicJointPartition` | `JointPartition(*(Part((unit,), (unit,)) for unit in units))` |
| `pyphi.partition.num_edge_cuts(n)` | `2 ** (n**2 - n)` |
| `pyphi.formalism.iit4.normalization_factor(partition)` | `partition.normalization_factor()` |
| `pyphi.partition.k_partitions(units, k)` | `[p for p in pyphi.combinatorics.set_partitions(units, max_blocks=k) if len(p) == k]`. The order differs |
| `bipartition_indices`, `directed_bipartition_indices`, `directed_tripartition_indices`, `bipartition_of_one`, and `reverse_elements` in `pyphi.partition` | removed. `bipartition`, `directed_bipartition`, and `directed_tripartition` divide the units themselves |

### Results and tables

| Release candidates | 2.0 |
| --- | --- |
| `StateSpecification.intrinsic_information`, `runner_up_intrinsic_information` | `intrinsic_specification`, `runner_up_intrinsic_specification` (since rc4) |
| `System.intrinsic_information(...)`, `pyphi.core.repertoire_algebra.intrinsic_information`, `pyphi.formalism.iit4.system_intrinsic_information` | `System.intrinsic_specification`, `repertoire_algebra.intrinsic_specification`, `iit4.system_intrinsic_specification` (since rc4) |
| `ria.purview_state`, `mice.purview_state`, and the `purview_state` column of `to_pandas()` | `current_state` (since rc4) |
| `distinction.cause.ria`, `distinction.effect.ria` | `distinction.cause`, `distinction.effect`. Each is itself a `RepertoireIrreducibilityAnalysis` |
| `MaximallyIrreducibleCause(ria)`, `MaximallyIrreducibleEffect(ria)` | `MaximallyIrreducibleCause.from_analysis(ria)`, `MaximallyIrreducibleEffect.from_analysis(ria)` |
| `cause.flip()`, `cause.parent`; `cause.damaged_by_cut(system)`; `cause.set_purview_ties(...)` | `distinction.effect`, `distinction`; `partition.splits_mechanism(...)` and `partition.cuts_connections(...)` indicate what a partition cuts; results are immutable |
| `distinction.is_congruent(system_state)`; `distinction.both_purview_unit_sets` | `system.distinctions()` or `distinctions.resolve_congruence(sia.system_state)`; `distinction.cause.purview_units`, `distinction.effect.purview_units` |
| `distinctions.purview_inclusion()`, `purview_inclusion_of_intersection()`; `mechanism_multiplicities()`, `state_multiplicities()` | `[d for d in distinctions if unit in d.purview_union]` for a unit in a given state; loop over the distinctions |
| `Distinctions(concepts=...)`, `.concepts` | `Distinctions(distinctions=...)`; the object is a sequence of distinctions, so iterate or index it (since rc4) |
| `relations.faces_by_degree` | `relation.faces` for each relation. The degree of a face is `len(face)` |
| `pyphi.relations.all_relations(distinctions, min_degree=..., max_degree=...)` | `pyphi.relations.concrete_relations(distinctions, max_degree=...)`, which returns a set. The degree of a relation is `len(relation)` |
| `relations.sum_phi_moment(k)` | `sum(number * phi**k for phi, number in relations.phi_histogram().items())` |
| `relations.apportioned_sum_phi()`, and `share_weighted_sum_phi()` of the relations of a Φ-fold | `sum(total / degree for degree, (_, total) in relations.degree_spectrum().items())`, and `fold.sum_phi_relations_contribution` |
| `relations.maximal_relations_by_distinction(distinctions)` | `[r for r in relations.maximal_relations() if distinction in r]` for a distinction |
| `analysis.ces` under IIT 3.0 was a `ResolvedDistinctions` (`len(analysis.ces)`, `analysis.ces.phis`) | always a `CauseEffectStructure`; the distinctions are `analysis.ces.distinctions` (since rc4) |
| `sia.print()` under IIT 3.0 | `print(sia)` |
| `pyphi.models.Concept`, `System.null_concept`, and the short `pyphi.convert` names (`b2l`, `sbn2sbs`, ...), which rc3 kept as aliases | removed. {doc}`migration-2.0` has the new names (since rc4) |
| `pyphi.formalism.iit4.SystemIrreducibilityAnalysis`, `NullSystemIrreducibilityAnalysis` | `pyphi.models.SystemIrreducibilityAnalysis`, `NullSystemIrreducibilityAnalysis`. The old path works too |
| `pyphi.formalism.iit4.NullCauseEffectStructure` | removed; no function returned it |
| `SystemIrreducibilityAnalysis.to_pandas()` column `system` | `subset` (since rc4) |
| `pyphi.models.pandas.record_to_series` | removed; `to_pandas()` always returns a `DataFrame` (since rc4) |
| `pyphi.relabel.relabel_mice(mice, mapping)` | `relabel_ria(mice, mapping)` |
| `pyphi.relabel.relabel_joint_partition(partition, mapping)`; `partition.relabel(node_indices)` of a `DirectedSetPartition`, with the new indices in the order of the current ones | `partition.relabel(mapping)`, with the new index of each unit by its current index. Every partition has this method |
| `AnalysisEstimate.compute == "full"` | `None`, as the `compute=` argument spells the full analysis (since rc4) |
| `AnalysisEstimate.capped` | `walk_capped`, which indicates whether the walk stopped at its limit |
| `AnalysisEstimate.distinction_units` | `distinction_seconds`. The times of the other steps are `system_partition_seconds` and `specified_state_seconds` |
| `pyphi.resolve_ties.resolve`, `states`, and `purviews` with `operation=` or `default=` | leave both out. They return a tuple of the objects with the largest value |
| the other functions of `pyphi.resolve_ties`: `partitions`, `sias`, `cascade`, `resolve_state_tie`, `resolve_complex_tie`, `resolve_iit3_complex_tie`, `resolve_ac_partition_tie`, `resolve_ac_causal_link_tie`, `resolve_ac_sia_tie`, `resolve_ac_nexus_tie`, `congruent_distinction_readings`, and the classes `CascadeLevel`, `CascadeOutcome`, `ResolutionContext`, and `NotAComplex` | removed. The searches apply the rules in the settings, such as `system_partition_tie_resolution`, themselves, and results describe their ties |

### Plots

| Release candidates | 2.0 |
| --- | --- |
| The Matplotlib plots returned a graph, a figure, axes, or a tuple | all return `(fig, ax)`; `plot_repertoires` no longer returns the repertoires and `plot_system` no longer returns a graph (since rc4) |
| `plot_system`, `plot_graph`, and `ising.plot_sigmoid` drew into the current axes | they make a new figure; give `ax=` to draw into yours |
| `plot_tpm(tpm, (5, 5))` and other options given by position | keyword-only, as in `plot_tpm(tpm, figsize=(5, 5))` |
| `fig=` in `plot_dynamics` and `plot_distribution` | removed; use `ax=` |
| `plot_distribution(..., label=, labels=)` | `unit_labels=` (the labels of the units, as a sequence) and `series_labels=` |
| `sep=` in `ising.plot_inputs`; `only_distinctions=` and `show_colorbars=` in `render_hypergraph` | removed |
| `pyphi.visualize.projection.CESProjection(nodes=..., edges=..., ...)`, constructed manually | `pyphi.visualize.project_ces(ces)` |
| `plot_ces` raised a `ValueError` for a structure without distinctions | returns a figure indicating this; `project_ces` still raises |
| `Theme(face_colorscale=...)` | removed; the bars of the spectrum view have the `accent_color` |
| `Theme(role_colors=...)` | removed; the scatter view uses `accent_color`, `warning_color`, `highlight_color`, and `neutral_color` |
| `pyphi.visualize.distribution.all_states_str(n)` | `["".join(map(str, state)) for state in pyphi.utils.all_states(n)]` |

### Workflows

| Release candidates | 2.0 |
| --- | --- |
| the module `pyphi.estimate` (`from pyphi.estimate import estimate_substrate`) | `pyphi.inference`. `pyphi.estimate_substrate`, `pyphi.phi_posterior`, and the classes keep their top-level names |
| `pyphi.analyze`, `pyphi.sweep`, and `pyphi.optimize` as modules (`from pyphi.sweep import SweepResult`) | the modules are `pyphi.analysis`, `pyphi.sweeps`, and `pyphi.optimization`; the classes are also `pyphi.Analysis`, `pyphi.SweepResult`, and `pyphi.OptimizationResult`. The functions keep their top-level names (since rc4) |
| `analyze(..., parallel_kwargs={...})`; `parallel_kwargs=` on `Substrate.complexes` and the `pyphi.macro` search functions | `parallel=True`, `False`, or `None`, and `progress=`. Finer tuning is configured via the options for each level, with `pyphi.config.override`. `bounds=` on the search functions is keyword-only (since rc4) |
| `sweep(..., seed=)` | removed, because no random numbers are drawn; record a seed with `pyphi.provenance.save_data(..., seed=)` |
| `campaign.prepare(..., directory=d)`, `campaign.prepare_ces(..., directory=d)` | `Campaign.sweep(...).write(d, backend="htcondor")`, `Campaign.ces(...).write(d, backend="htcondor")`, with `from pyphi.campaign import Campaign`. `container_image=` and `request_disk=` belong to `HTCondorBackend`, which can take the place of `"htcondor"`. `resolution_state=` takes a specified state or a mapping from states, and no longer a function or a mapping from cells. `seed=`, `ordering=`, `workloads=`, and `strict=` are gone. For only some of the mechanisms, use `scope=` |
| `campaign.status(d)`, `campaign.collect(d)`, `campaign.scope_report(d)` | methods: `Campaign.open(d).status()`, `.collect()`, `.scope_report()`. `status()` only reads the folder. Before you submit the HTCondor job file again, call `.sync()`, which lists the tasks that are left in `remaining.txt`, as `campaign.status` did |
| `units_per_job=` in `campaign.prepare` and `campaign.prepare_ces`, in work units; `pyphi.cost.units_for_runtime`, `pyphi.cost.runtime_seconds`, `pyphi.cost.SECONDS_PER_UNIT`; `total_units` of a plan or a status | `seconds_per_job=` in `Campaign.sweep` and `Campaign.ces`. All estimates are in seconds now, so nothing has to be converted; `estimated_seconds` |
| `infeasible_threshold=` in the same functions, in work units | `warn_above=`, in seconds. The default is a day |
| `pyphi.campaign.CESShardTask`, `CampaignTaskOutput`, and `CellOutput` | in `pyphi.campaign.models` |
| `AxisScope` and `CESScope` from `pyphi.campaign.scope`; `scope.select(candidates)` and `scope.order_bound()` of an `AxisScope` | `pyphi.AxisScope`, `pyphi.CESScope`; `filter(scope.admits, candidates)`; `order_bound` is removed |
| `pyphi.sweep(compute=...)` accepted `"sia"`, `"ces"`, or a callable | also `"distinctions"` and `None` (the full analysis), as in `analyze` (since rc4), and `"all_distinctions"` |
| `optimize(..., direction="minimize")`; `OptimizationResult.direction` | `goal="minimize"`; `OptimizationResult.goal` (since rc4) |
| `optimize(..., objective=)`; `OptimizationResult.objective_name` | `quantity=` (a callable is still accepted; `objective=` raises a `TypeError`); `quantity_name`. `best_objective` and the `objective` column of the trajectory keep their names (since rc4) |
| `optimize(...)` had the default `quantity="signed_normalized_phi"`, the normalized $\varphi_s$ | the default is `quantity="signed_phi"`, so the search maximizes $\varphi_s$ |
| `OptimizationResult.config_snapshot` | `OptimizationResult.config` |
| `pyphi.estimate_analysis`, `pyphi.phi_posterior` | take `formalism=`; `phi_posterior` also takes `progress=` (since rc4) |
| `phi_posterior(..., screen_margin=)`; the attributes `screen_margin`, `screened`, and `reference_margins` of its result | `find_complexes=False` leaves out the search for the maximal complex; the attributes are removed |
| `estimate_substrate(..., model="counts")`; `SubstratePosterior(alpha_on, alpha_off, ...)` | leave out `model`; `SubstratePosterior(alpha=..., ...)`, with one array for each unit. `alpha_on` and `alpha_off` can still be read |
| `pyphi.weight_axis(rules, weights, (0, 1))` | `pyphi.weight_axes(rules, weights, [(0, 1)])` |
| `pyphi.automorphism.structure_signature(ces, mapping)`, which returned a tuple | `structure_signature(ces.relabel(mapping))`, which returns a `StructureSignature` |
| `SubstratePosterior.sample(...)` with neither or both of `seed` and `rng` raised a `ValueError` | raises a `TypeError` (since rc4) |
| `dynamics.simulate(tpm, initial_state, timesteps, clamp, rng, seed)` and `dynamics.mean_dynamics(tpm, repetitions, seed)` with `seed` or `rng` positional; `rng` won when both were given | `seed=` and `rng=` are keyword-only on both, and giving both raises a `TypeError` (since rc4) |

### Macro systems

| Release candidates | 2.0 |
| --- | --- |
| `MacroSystem.from_substrate(...)`, which always raised a `TypeError` | `MacroSystem.from_micro(...)` (since rc4) |
| `MacroSystem(substrate, state, node_indices, ...)` | `MacroSystem(substrate, state, macro_units=..., ...)` with `subset=` keyword-only; `MacroSystem.from_micro` is preferred |
| `MacroSystem.from_micro(substrate, units, micro_history, node_labels=...)` | `MacroSystem.from_micro(substrate, macro_units, micro_history, unit_labels=...)` |
| `MacroSystem.units`, `Complex.units`, `ExcludedCandidate.units`; `units=` of a `pyphi.condensation.Candidate` | `macro_units` |
| `pyphi.macro.SearchBounds(max_constituents=...)` | `SearchBounds(max_micro_units=...)`, because it limits the micro units in a macro unit, whose constituents can be macro units too |
| `pyphi.macro.estimate_search(bounds, n, limit)`; `SearchBounds.estimate(substrate, limit)` | `estimate_search(substrate, *, bounds=None)`; `SearchBounds.estimate(substrate)`. There is no `limit`, because counting takes well under a second |
| `SearchEstimate.assemblies_upper_bound`; `SearchEstimate.truncated` | `distinct_systems_upper_bound`, which was the same number; `truncated` is removed, because the counts are always complete |
| `SearchEstimate.construction_keys_upper_bound` | removed; it counted tables that a search no longer computes |
| `prune=` in `complexes`, `intrinsic_units`, `valid_systems`, and the other search functions of `pyphi.macro`; `num_gated=` in `judge_candidate`; `gated` and `ii_ceiling` of an `ExcludedCandidate` or `EvaluationRecord` | removed. A search computes the φₛ of every candidate, so `candidate.phi` is always a number |
| `pyphi.macro.unit_integration(substrate, constituents, micro_history)` | `is_intrinsic_unit(substrate, unit, micro_history).phi`, for a `MacroUnit` with these constituents |
| `pyphi.macro.constituent_system(substrate, constituents, micro_history)` | `MacroSystem.from_micro(substrate, units, micro_history)`. Make units of micro units with `pyphi.macro.micro_unit(index)` |
| `MacroSystem.macro_cause_marginal`; `MacroUnit.alphabet_size` and `constituent_alphabet_sizes` | `cause_marginal`; removed, because they were always 2 |
| `DecompositionVerdict(constituents, background_apportionment, verdict)` | a required `micro_grain` field (the candidate's update grain τ) comes before `verdict`, and `intrinsic_units(...).verdicts` holds one verdict per decomposition and update grain, where rc3 held one per decomposition (since rc4) |

### Actual causation and perception

| Release candidates | 2.0 |
| --- | --- |
| `TransitionSystem.from_substrate(substrate, before_state, after_state, cause_indices, effect_indices, direction, partition)`; in rc4, `TransitionSystem(...)` | `cause_system` or `effect_system` of a `Transition(substrate, before_state, after_state, cause_indices, effect_indices, partition=...)`. Both are `System` objects |
| `pyphi.actual.events(..., nodes)`, and `indices=` on `true_events` and `extrinsic_events` | `subset=` on all three, keyword-only (since rc4) |
| `major_complex=` on `true_events` and `extrinsic_events` | `maximal_complex=` (since rc4) |
| `pyphi.actual.nice_true_ces(links)` | `for link in links: print(link)` |
| `pyphi.formalism.actual_causation.probability_distance(p, q, alpha_measure=...)` | `measure=`, which can be a name or a function |
| `Transition(..., partition, noise_background)` positional; `PerceptualSystem(substrate, system_indices, sensory_indices)`; `TriggeredTPM(array, sensory_indices, ...)`; `build_triggered_tpm(substrate, sensory_indices, ...)` | `partition=`, `noise_background=`, `system_indices=`, and `sensory_indices=` are keyword-only (since rc4) |
| `actual.directed_account(transition, direction)`; `Transition.find_mice` | `actual.account(transition, direction)`; `Transition.find_causal_link` |
| `allow_neg` positional on `Transition.find_causal_link` and `find_mip`; `mechanisms`, `purviews`, and `allow_neg` positional on `actual.directed_account` | keyword-only, on `actual.account` in place of `directed_account` |
| `actual.sia(..., **kwargs)` and the `System` mechanism queries (`find_mip`, `find_mice`, ...) with `reduce_func`, `shortcircuit_func`, `map_func`, or other parallel-map options | `actual.sia` takes `parallel=` and `progress=`; the `System` queries take `parallel`, `progress`, `chunksize`, and `sequential_threshold`. Anything else raises a `TypeError` (since rc4) |
| `MatchingResult.world_differentiation`, `noise_differentiation`, with a value for each trial | `world_by_trial`, `noise_by_trial`. The old names now give the means |
| `MatchingResult.subsequence`, the window `(a, b)` with the largest estimate | `window_length`. All windows of one length have the same expected value, so PyPhi averages over them |
| `PerceptualSystem.triggered_state(stimulus, tau=..., tau_clamp=...)` | `PerceptualSystem.triggered_states(tau=..., tau_clamp=...)[stimulus]` |
| `pyphi.matching.sample(distribution, size, seed=...)` | removed. `MatchingAnalysis.matching` draws the sequences of stimuli itself |
| `Differentiation.analytical_differentiation` | `Differentiation.differentiation`, which is just as fast. It gives the same value unless you left out relations, for example with `max_degree`: the old property counted those, too |

(former-option-names)=
### Options

| Release candidates | 2.0 |
| --- | --- |
| `pyphi.config.numerics.precision`, `pyphi.config["numerics.precision"]` | `pyphi.config.precision`, and in the same way for every option. Those in the next rows also have a new name |
| `formalism.iit.version` | `iit_version` |
| `formalism.iit.mip_tie_resolution` | `mechanism_partition_tie_resolution` |
| `formalism.iit.sia_tie_resolution` | `system_partition_tie_resolution` |
| `formalism.iit.state_tie_resolution` | `purview_state_tie_resolution` |
| `formalism.iit.shortcircuit_sia` | `shortcircuit_partitions` |
| `formalism.actual_causation.alpha_measure` | `actual_causation_measure` |
| `formalism.actual_causation.mechanism_partition_scheme` | `actual_causation_partition_scheme` |
| `formalism.actual_causation.partitioned_repertoire_scheme` | `actual_causation_partitioned_repertoire_scheme` |
| `infrastructure.parallel_partition_evaluation` | `parallel_system_partition_evaluation` |
| The level `"partitions"`, as in `pyphi.analyze(..., parallel=["partitions"])` | `"system_partitions"` |
| `infrastructure.memory_ceiling_percentage`, `infrastructure.memory_ceiling_bytes` | `maximum_cache_memory_percentage`, `maximum_cache_memory_bytes` |
| Names of options in upper case, as in `pyphi.config.PRECISION`, which gave a warning | lower case, as in `pyphi.config.precision` |
| The options `cache_potential_purviews`, `actual_causation.version`, `background_scheme`, and `alpha_aggregation` | removed, because they had no use |
| `parallel_backend = "process"` | `"local"`, which did the same |
| The options `cache_repertoires` and `cache_macro_construction` | removed. With `maximum_cache_memory_percentage=0`, PyPhi keeps no intermediate results in memory |
| The option `clear_system_caches_after_computing_sia` | removed. Call `system.clear_caches()` if you keep many systems |
| The option `parallel_relation_evaluation`; `parallel=`, `progress=`, `chunksize=`, and `sequential_threshold=` of `pyphi.relations.concrete_relations` | removed, because it took longer to list relations in parallel |
| The option `single_micro_nodes_with_selfloops_have_phi` | `single_micro_units_with_selfloops_have_phi` |
| `label_separator = ""`, the default | the default is `None`: commas separate the labels only if one of them is longer than a letter |
| Per-level parallel defaults `parallel_*_evaluation["parallel"] = False` (rc1–rc4) | the five recommended levels (`complexes`, `distinctions`, `system_partitions`, `purviews`, and `macro_systems`) now default to `True`, so setting `pyphi.config.parallel = True` enables parallelism uniformly |
| The tie rule `"NONE"`, for example in `purview_tie_resolution` | removed, because it compared nothing. Leave it out of a list of rules |
| `pyphi.config.override(**pyphi.iit3)` | `pyphi.config.override(pyphi.iit3)`. The asterisks still work, but not together with another value for an option of the preset |
| `for name, value in pyphi.iit3.items(): setattr(pyphi.config, name, value)`; `pyphi.config.install_snapshot(snapshot)` | `pyphi.config.update(pyphi.iit3)`; `pyphi.config.update(snapshot)` |
| `pyphi.iit3["iit"].ces_measure` | `pyphi.iit3["ces_measure"]` |
| `pyphi.config.items()`, `dict(pyphi.config)` | `pyphi.config.snapshot().as_dict()` |
| `ConfigSnapshot`, `FormalismConfig`, `IITConfig`, `ActualCausationConfig`, `InfrastructureConfig`, and `NumericsConfig` in `pyphi.conf` | `pyphi.conf.Settings`, which has all options as attributes. This is the class of `pyphi.config.snapshot()` and of `config` of a result |
| `snapshot.as_kwargs()`, `snapshot.as_overrides()` | pass `config.override(snapshot)` directly, or use `snapshot.as_dict()` |

### Examples and imports

| Release candidates | 2.0 |
| --- | --- |
| `pyphi.ConfigurationError`, `pyphi.conf.UnregisteredValueError`, `pyphi.formalism.MeasureNotCompatibleError` | the same names in `pyphi.exceptions`, which has all of PyPhi's exceptions |
| `pyphi.PYPHI_USER_CONFIG_PATH` | `pyphi.conf.PYPHI_USER_CONFIG_PATH` |
| `pyphi.check_config_constraints`; `register_constraint` and `ConfigConstraint` in `pyphi.conf.constraints`; the functions `check_..._compatible` in `pyphi.formalism.base` | removed. PyPhi checks the settings when they change |
| `evaluate_mechanism` of a version of IIT of your own; `has_state_pins`, `uses_system_phi_measure`, `exact`, `partition_scheme` | `evaluate_mechanism_partition`, which computes φ for one partition; the attributes are not needed |
| `compatible_measures` of a version of IIT of your own | also `compatible_mechanism_measures` and `compatible_system_measures`, which specify which measures apply to mechanisms and which apply to systems |
| `ExactFormalism`, `ApproximateFormalism`, and `ErrorInfo` in `pyphi.formalism` | removed. No version of IIT used them |
| `AC2019Formalism`, `ActualCausationFormalism`, and `ACTUAL_CAUSATION_FORMALISM_REGISTRY` in `pyphi.formalism` | the functions of `pyphi.actual` and the methods of a `Transition`. PyPhi has one version of actual causation. Register a measure of your own in `pyphi.measures.distribution.actual_causation_measures` |
| `examples.fig1a_substrate()`, `fig4_substrate()`, `fig4_system()`, and the rest of the unprefixed 2014 examples | `examples.iit3_2014_fig1a_substrate()`, `iit3_2014_fig4_substrate()`, `iit3_2014_fig4_system()`, and so on (since rc4) |
| `examples.pqr_substrate()`, `pqr_system()` | `examples.basic_substrate()`, `basic_system()`. This network had two names |
| `cm=` in `examples.basic_substrate` | removed; the connections follow from the probabilities |
| `pyphi.provenance.save_json`, `save_npz`, and `save_dataframe` | `pyphi.provenance.save_data`, which writes JSON unless you give `format="npz"` for arrays or `format="parquet"` for a table. `read_metadata` can still read the old files |
| `pyphi.parallel.map_reduce(..., ordered=, shortcircuit_callback=)`; `pyphi.parallel.get`, `shortcircuit`, and `false` | removed. The results always have the order of the items, and the last one shows whether the computation stopped early |
| `chunksize`, the number of items that a worker gets at a time | the largest number; PyPhi usually sends fewer, so that the workers finish together |
| `System.cache_info()`; `pyphi.cache.register`, `unregister`, `ContentCache` | `pyphi.cache.info()["repertoires"]`; the others are removed. `pyphi.cache.info()` gives `hits`, `misses`, `maxsize`, and `currsize` for each cache |
| `from pyphi import *` bound internal modules, such as `cache`, `combinatorics`, `constants`, `data_structures`, `log`, `registry`, `relabel`, `serializable`, and `utils` | the star import binds the public names only; import those directly (`from pyphi import utils`) (since rc4) |
| the extra `caching`, for `pip install` | leave it out; it installed a package that PyPhi does not use |

### AI assistants

The server for AI assistants was removed: the module `pyphi.mcp`, the command `pyphi-mcp`,
and the extra `mcp`. PyPhi's skill shows an assistant how to do the same with Python
({doc}`/howto/ai-assistants`).

If you ran `pyphi-mcp install`, run `pyphi-mcp uninstall` in the same project before you upgrade.
It removes the server from the assistant's settings, and the earlier version of the skill.

### Other functions and classes that were removed

These were unused by analyses or replaced by redesigned internals.

| Module | Removed |
| --- | --- |
| `pyphi.combinatorics` | `combinations_with_nonempty_intersection`, `exact_intersection_counts`, `intersection_closure`, `only_nonsubsets`, `pair_indices`, `pairs`, `saturating_pow2`, `sum_of_minimum_among_subsets`, `sum_of_minimum_of_size_among_subsets`, `sum_of_minimum_over_size_among_subsets`, `sum_of_ratio_of_minima_among_subsets` |
| `pyphi.connectivity` | `apply_boundary_conditions_to_cm`, `relevant_connections` |
| `pyphi.constants` | `ON` and `OFF`, which were `(1,)` and `(0,)`; `MIGRATION_GUIDE_URL`, `PICKLE_PROTOCOL`, `TPM_WARNING_THRESHOLD` |
| `pyphi.examples` | `LABELS` |
| `pyphi.protocols` | the whole module. Use `pyphi.System` in type annotations, and the classes in `pyphi.measures.protocols` for measures. {doc}`/howto/extend` specifies what custom partitions must provide |
| `pyphi.types` | `NodeIndex` and `NodeIndices` are `UnitIndex` and `UnitIndices`; `TPMArray`, `StateArray`, `Phi`, `SmallPhi`, `BigPhi`, `Distance`, `Precision` |
| `pyphi.utils` | `iter_with_default`, `load_data`, `np_hashable`, `state_of_system_nodes` |
| `pyphi.validate` | `directions`, `node_states`, `relata`, `substrate`, `system`; `node_labels` is `unit_labels` |
| `pyphi.warnings` | `MissingOptionalDependenciesWarning`, which was never given |
| `pyphi.cost`, `pyphi.campaign` | `shard_cache_budget_bytes`; `CampaignTask`, `SIAShardTask`, `CellOutput.aux`, and the helpers in `merge`, `runner`, and `shards` |
| `pyphi.display` | `Nested`, `Inline.html`, `Row.extra`, `card_label_width`, `description.Component`, `render.render`; `capped_table` and `tone_of` are in `pyphi.display` itself |
| `pyphi.formalism` | `mechanism_state_pins`, `merge_pair_minima`, and `sia_stride_search` in `iit4`; `AlphaAggregationRegistry` and `BackgroundStrategyRegistry` in `actual_causation.compute`; `ActualCausationFormalismRegistry` in `base` |
| `pyphi.measures` | `distribution.DistanceResult.values_array` |
| `pyphi.models` | `SIAInterface`, `CauseEffectStructureInterface`, and `AcSIAInterface` (use the classes of the results in type annotations), `cmp.numpy_aware_eq`, `distinctions.defaultdict_set`, `distinctions.distinction_table_row`, `explanation.runner_up_from_candidates`, `explanation.sia_runner_up_key`, `pandas.ToDictFromExplicitAttrsMixin`, `fmt.labels`, `fmt.state`, and the functions `fmt.fmt_...` for nodes, mechanisms, parts, partitions, purviews, and transitions |
| `pyphi.cache` | `joblib_memory`; `clear`, `info`, and `size` of a `DiskCache` in `pyphi.cache.disk`, which `cache_clear()` and `cache_info()` replace |
| `pyphi.relations` | `relations_table` |
| `pyphi.serialize` | the modules `arrays`, `frames`, and `schema`; `encode_document`, `decode_document`, `to_schema`, `from_schema`, `dataframe_to_schema`, `schema_to_dataframe`. `pyphi.save`, `load`, `serialize.dumps`, and `serialize.loads` remain |
| `pyphi.parallel` | the modules `backends`, `sampling`, and `scheduler`, and `even_partition` and `iter_chunks` in `chunking` |
| Whole modules | `pyphi.compositional_state`, `pyphi.deferred`, `pyphi.node`, `pyphi.cache.cache_utils`, `pyphi.cache.content`, `pyphi.cache.policy`, `pyphi.cache.registry`, `pyphi.core.tpm.base`, `pyphi.core.tpm.joint`, `pyphi.data_structures.array_like`, `pyphi.data_structures.deepchainmap`, `pyphi.display.provenance`, `pyphi.display.tables`, `pyphi.display.tones` |

(files-of-release-candidates)=
## Files

PyPhi 2.0 has a new file format. It cannot load files that a release candidate saved, and
the release candidates cannot load its files, so recompute the results. To read an old file,
for example to compare its values with new ones, install the version that saved it in a
separate environment. Later versions of PyPhi will load the files that 2.0 saves.

A campaign cannot be continued with another version either. Finish it with the release
candidate that prepared it.
