# Interpreting an IIT result

How to read an analysis result and explain it in plain language.

## What `analyze` gives back

Check `summary.formalism` first. In IIT 3.0, `summary.system_phi` is Φ and
there is no `summary.big_phi`. The following fields describe an IIT 4.0
analysis. Which fields are present depends on `compute`.

- `summary.system_phi` — **φₛ**, system integrated information. Positive means
  the system is irreducible. For zero, inspect `null_reason` and
  `requirement_binding` before interpreting the partition. For a fixed
  specified state under IIT 4.0 (2026), φₛ is the minimum of
  `summary.cause_phi`, `summary.effect_phi` and ii(s). A tie between
  different system states can still nullify a positive minimum.
- `summary.mip` — the minimum partition, the system's weakest link.
- `summary.null_reason` — present when φₛ is 0 for a structural reason (most
  often "not strongly connected", which every feed-forward system is) or when
  tied specified states yield non-isomorphic Φ-structures.
- `summary.pre_specificity_phi` — the positive φₛ that tied specified
  states share before specificity sets `system_phi` to zero. In this case
  `null_reason` says “its tied specified states give different Φ-structures”.
  The corresponding Python reason is `NONUNIQUE_SYSTEM_STATE`.
- `summary.big_phi` — **Φ**, the total structure integrated information (the sum
  over distinctions and relations). It is a different quantity
  from `system_phi`. Label the two separately even if their numerical values
  happen to coincide.
- `summary.num_distinctions` / `summary.num_relations` and their φ sums —
  the size and weight of the Φ-structure.
- `summary.intrinsic_information` — **ii(s)**, the third term of φₛ.
  `summary.requirement_binding` gives the term and direction when ii(s) is
  what set φₛ (both φ_c and φ_e positive with φₛ = 0 is the usual sign), and
  is `None` when integration set it. Both keys are absent for a result whose
  formalism does not use ii(s) in φₛ (IIT 4.0 as published in 2023, IIT
  3.0).
- Purview and mechanism labels are written in the specified *state*:
  uppercase is ON, lowercase is OFF, and a subscript gives the state of a
  unit with more than two states (`A₂`).
- Under the default analytical backend, relation counts and Σφ_r are
  closed-form; individual relations are not enumerated, so `inspect` cannot
  list them. Say so rather than inventing them.
- `summary.log2_sum_phi_relations` appears only when Σφ_r is too large for a
  float. `sum_phi_relations` and `big_phi` then read `"inf"`, and this key is
  log₂ Σφ_r (in Python: `ces.relations.log2_sum_phi()`). Report the logarithm;
  Φ is not infinite.
- **Scoped and upper-bound runs**: When `scope` is passed, `summary.scope`
  describes the evaluated slice. For scoped structures,
  `summary.certified_lower_bound` and the label `Φ (scoped LB)` identify
  a lower bound on full Φ at the same specified state. It requires exact
  mechanism MIPs, unrestricted purviews and readings whose contributions
  stay fixed when mechanisms are added. `Φ (scoped)` reports the measured
  result without a bound. For large families of tied readings,
  `summary.reading_selection` records `"exact"` for a certified joint
  choice or `"greedy"` for an approximation. `composition_search_nodes`
  and `composition_search_work` count branches and charged work in the
  bounded solver. When present, `composition_gap_upper_bound` limits the
  possible gain in the greedy relation sum over the same eligible readings.
  A zero gap alone cannot certify a choice among tied maxima.
  Under `mip_search="UPPER_BOUND"`,
  `summary.partition_score` bounds the minimum normalized partition score
  before the intrinsic-information cap for the reported state. The cap can
  reverse the order of the normalized values, and `system_phi` can also be
  smaller than the exact result. `specified_state_certified` concerns the
  factored state search alone. A null value means no certificate was recorded.
- `card` — a ready-made human-readable summary.

## What `compute="distinctions"` gives back

`analyze(..., compute="distinctions")` returns the distinctions on their own,
skipping the system-partition search that a cause-effect structure runs
before it unfolds anything. Over a sparse substrate that search is most of
the running time, so this is the cheap way to see which mechanisms specify what
when you do not need φₛ, Φ, or the relations.

Read `summary.congruence` first:

- `"resolved"` — the system's specified state was untied, so these are exactly
  the distinctions the Φ-structure has. `num_distinctions` and
  `sum_phi_distinctions` mean what they usually mean.
- `"unresolved"` — the specified state ties, and the tie is broken by the φₛ
  cascade over the tied cause/effect pairs, which needs the search that was
  skipped. The counts come back as `num_distinctions_upper_bound` and
  `sum_phi_distinctions_upper_bound`, because a Φ-structure keeps only the
  distinctions congruent with the system's specified state and that filter can
  remove any number of them, including all. Report these as upper bounds, or
  rerun with `compute="ces"` for the actual set.

## How to narrate it

1. **Under IIT 4.0, give both values when available.** For
   units A and B of the `marshall_2023_fig3` example with every unit off:
   "This system has φₛ ≈ 0.064, so it is irreducible: it exists as one
   integrated whole. Its cause–effect structure has structure integrated
   information Φ ≈ 0.43." The system is a complex, and its cause–effect structure a
   Φ-structure, only if recursive exclusion accepts it: accept the candidate
   system with the highest φₛ, exclude every candidate that overlaps it, and
   repeat on the rest. A complex can therefore overlap a candidate with higher
   φₛ, if another complex excluded that candidate first. `analyze` does not
   run this competition; in Python, `substrate.complexes(state)` does. Do not call Φ "the phi value" without saying which one.
2. **Say what the weakest link is.** The minimum partition is where
   the system is closest to falling apart into independent parts. Name it.
3. **Describe the structure concretely.** Use `inspect(result_ref, "ces.distinctions[0]")`
   to read a distinction: which mechanism, which cause and effect purviews,
   which states, what φ_d. In Python, a cause–effect structure also looks a
   distinction up by its mechanism: `ces["A", "B"]` is the distinction of
   mechanism AB, and a mechanism that specifies no distinction raises
   `KeyError`. Relations bind distinctions that specify the same units in the
   same state.
4. **Name the caveats.** If the substrate is small and deterministic, mention
   that ties may make the structure non-unique (see gotchas). If the result
   was computed under an earlier version of IIT, say so.

## Drilling in with `explain` and `diff_results`

- **`explain(result_ref, path?)`** calls `.explain()` on a stored result (or a
  sub-path like `"sia"` or `"ces.distinctions[0]"`) and returns typed findings:
  the winning partition, runner-up and selection gap, binding direction
  (`CAUSE`, `EFFECT`, or `TIED`), intrinsic-information requirement binding,
  ties, and null-result reasons. Prefer it over inferring those facts from raw
  fields.
- **`diff_results(ref_a, ref_b, path?)`** calls `a.diff(b)` between two stored
  results to report Δφₛ, ΔΦ, whether the MIP genuinely changed (ignoring
  co-optimal tie reshuffles), gained/lost/changed distinctions and relations,
  and `config_diff`. Pass its returned `result_ref` to `plot(ref, kind="diff")`
  for a diverging bar chart of element-level changes.

## Common misreadings to avoid

- Reporting Φ when asked about φₛ, or vice versa.
- Reading φₛ = 0 as "nothing interesting" rather than "does not exist as one
  whole" (reducible, or ii(s) = 0).
- Treating a small-network result as canonical when a symmetric TPM may have
  produced a tie.
- Comparing φ values computed under different versions of IIT as if they were
  the same quantity. They are defined differently.
- Quoting a `_upper_bound` count from `compute="distinctions"` as the number of
  distinctions the Φ-structure has. Congruence filtering has not run yet.
