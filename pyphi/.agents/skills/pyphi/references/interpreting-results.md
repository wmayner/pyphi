# Interpreting an IIT result

How to read the output of `pyphi.analyze` and explain it clearly.

## Key attributes of a result

`print(analysis)` summarizes the primary quantities, and `print(analysis.explain())` reports what
determines φₛ. Check `analysis.formalism` first. The table below applies to IIT 4.0; under
IIT 3.0, `analysis.phi` is Φ, `analysis.big_phi` raises an error, and distinctions are called
concepts.

| Attribute | Meaning |
| --- | --- |
| `analysis.phi` | φₛ: the extent to which these units exist as one whole |
| `analysis.sia.cause.phi`, `analysis.sia.effect.phi` | φ_c and φ_e: the reduction in specified cause and effect information under the minimum partition |
| `analysis.sia.intrinsic_information` | ii(s): the intrinsic-information bound on φₛ in IIT 4.0 (2026) |
| `analysis.sia.partition` | The minimum partition (MIP), where the system is most reducible |
| `analysis.sia.reasons` | Why φₛ is 0 when no partitions needed comparison or when a tie could not be resolved; `cause`, `effect`, and `intrinsic_information` may be `None` in this case |
| `analysis.sia.pre_specificity_phi` | The positive φₛ shared by tied states when φₛ was set to 0 because their structures are non-isomorphic |
| `analysis.big_phi` | Φ: the total integrated information of the structure specified by the units |
| `len(analysis.distinctions)`, `analysis.relations.num_relations()` | The number of distinctions and relations in the structure |
| `analysis.ces.sum_phi_distinctions`, `analysis.ces.sum_phi_relations` | The distinction and relation components of Φ. If the relation sum overflows floating-point precision, both it and Φ become `inf`; report `analysis.relations.log2_sum_phi()` instead, as Φ is not infinite |
| `analysis.ces.reading_status` | `unique`, or `tied`/`indeterminate` when at least one mechanism has multiple tied causes or effects |

In state labels, uppercase denotes an ON unit and lowercase denotes an OFF unit. Multi-state units
carry their state as a subscript (such as `A₂`), as do units whose labels contain no letters (such
as `7₀`). The states shown in a purview are those *specified* by the mechanism, which may differ
from the current states.

By default, PyPhi computes the relation count and the sum of relation φ analytically without
enumerating individual relations. Use `list(analysis.relations.strongest(k=10))` to retrieve the
ten strongest relations. Do not describe individual relations without inspecting them.

## Reporting a result

As an example, units A and B of `iit4_2023_fig1a` in state `(0, 1, 1)` have φₛ = 0.0405,
φ_c = 0.245, φ_e = 0.172, and Φ = 1.563 ibits, with 3 distinctions and 7 relations.

1. **Report both values by name.** "A and B have a system integrated information (φₛ) of 0.04
   ibits, making them a candidate for existing as one whole. They specify a cause-effect structure
   with a structure integrated information (Φ) of 1.56 ibits."
2. **Identify what limits φₛ.** φₛ is the minimum of three terms. Here, `analysis.explain()`
   reports that the intrinsic-information requirement binds via `differentiation (EFFECT)`: the
   next state is nearly deterministic, leaving the system few alternatives. When ii(s) is not the
   limiting term, the minimum partition is; in that case, identify the connections it severs.
3. **Describe the structure.** `print(analysis.distinctions[0])` displays a distinction: its
   mechanism, cause, effect, and φ values. `ces["A", "B"]` retrieves the distinction for mechanism
   AB (or raises `KeyError` if none exists). Relations bind distinctions that specify overlapping
   units in the same state.
4. **State complex status explicitly.** `pyphi.analyze` does not test exclusion, so state whether
   the system is a complex or that exclusion has not been checked. `substrate.complexes(state)`
   performs the check and confirms that A and B form a complex; only then should the structure be
   called a Φ-structure.
5. **Specify the context.** Report the system state, and note the IIT version if it is not the
   current default. If `explain()` reports a tie or a narrow margin, note that a small
   perturbation to the network could change the result.

There is no universal threshold above which φₛ or Φ is considered large. Their upper bounds depend
on system size: with four binary units, for example, φₛ cannot exceed 1.21.

## Partial or approximate analyses

- **`compute="distinctions"`** omits φₛ, Φ, and relations. A `ResolvedDistinctions` result
  contains the true distinctions of the cause-effect structure. An `UnresolvedDistinctions` result
  may include distinctions that do not belong to the structure because the system's specified
  state is tied; the same applies to `compute="all_distinctions"`. Report the distinction count
  and sum of φ as upper bounds, or run with `compute="ces"`.
- **`scope`** restricts the evaluated mechanisms or purviews, so Φ covers only a subset of the
  structure. `analysis.ces.big_phi_is_lower_bound` indicates whether this value is guaranteed not
  to exceed the complete Φ; when `False`, report it strictly as the Φ of the scoped subset. φₛ is
  unaffected.
- **`mip_search="UPPER_BOUND"`** searches for the minimum partition heuristically without proving
  optimality. Across roughly 1,500 random 8- to 16-unit systems with φₛ > 0, it missed the true
  minimum in fewer than 1% of cases; miss rates may be higher in larger systems, and the search
  does not indicate when a miss occurs. Report the resulting φₛ as an approximation, not a bound:
  only `analysis.sia.partition_score` is an upper bound on the minimum normalized φ across
  partitions. Systems of up to 12 units are always searched exactly, in which case
  `analysis.sia.mip_search` is `"EXACT"`.

## Inspecting and comparing results

- **`analysis.explain()`** reports the minimum partition, the runner-up partition, the margin
  between them, the binding term for φₛ, and any ties. Prefer it over deriving these manually from
  raw attributes. `analysis.sia` and individual distinctions also provide `explain()`.
- **`analysis.diff(other)`** compares two results: changes in φₛ and Φ, whether the minimum
  partition changed, which distinctions and relations were gained, lost, or modified, and which
  settings differ. Calling `plot()` on the diff visualizes the comparison.

## Mistakes to avoid

- Reporting Φ when asked for φₛ, or vice versa, or referring to either simply as "phi".
- Describing every system with φₛ = 0 as reducible. It does not exist as one whole, but
  reducibility is only one possible reason (`references/gotchas.md`).
- Calling a system a complex solely because φₛ > 0.
- Comparing values computed under different versions of IIT.
- Drawing conclusions about consciousness directly from a mathematical model.
