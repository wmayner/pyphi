# Interpreting an IIT result

How to read what `pyphi.analyze` returns, and how to explain it in plain words.

## The values in a result

`print(analysis)` shows the main ones, and `print(analysis.explain())` what determines φₛ. Look at
`analysis.formalism` first. The table is for IIT 4.0. Under IIT 3.0, `analysis.phi` is Φ,
`analysis.big_phi` raises an error, and distinctions are called concepts.

| Attribute | Meaning |
| --- | --- |
| `analysis.phi` | φₛ: how much these units exist as one whole |
| `analysis.sia.cause.phi`, `analysis.sia.effect.phi` | φ_c and φ_e: how much the minimum partition takes away from the specified cause and from the specified effect |
| `analysis.sia.intrinsic_information` | ii(s), the third term of φₛ in the current version of IIT |
| `analysis.sia.partition` | The minimum partition: where the system is easiest to divide |
| `analysis.sia.reasons` | Why φₛ is 0, if no partition had to be compared or if a tie couldn't be resolved. `cause`, `effect` and `intrinsic_information` can be `None` then |
| `analysis.sia.pre_specificity_phi` | The positive φₛ that two tied states have, if φₛ was set to 0 because their structures differ |
| `analysis.big_phi` | Φ: how much structure the units specify |
| `len(analysis.distinctions)`, `analysis.relations.num_relations()` | The size of the structure |
| `analysis.ces.sum_phi_distinctions`, `analysis.ces.sum_phi_relations` | The two parts of Φ. If the sum over relations is too large for a floating-point number, it and Φ are `inf`. Report `analysis.relations.log2_sum_phi()` then, because Φ isn't infinite |
| `analysis.ces.reading_status` | `unique`, or else some mechanism has several equally good causes or effects |

In labels, uppercase is a unit that is ON and lowercase one that is OFF. A unit with more
than two states has its state as a subscript, as in `A₂`, and so does one whose label has no
letters, as in `7₀`. The states in a purview are the ones that the mechanism *specifies*. The
current states can be different.

By default, PyPhi calculates the number of relations and the sum of their φ without listing
them. `list(analysis.relations.strongest(k=10))` gives the ten strongest ones. Don't describe
single relations that you haven't looked up.

## How to explain it

Units A and B of `iit4_2023_fig1a` in the state `(0, 1, 1)` are an example. They have
φₛ = 0.0405, φ_c = 0.245, φ_e = 0.172 and Φ = 1.563 ibits, with 3 distinctions and 7
relations.

1. **Give both values, by name.** "A and B have a system integrated information (φₛ) of 0.04
   ibits, so they are a candidate for existing as one whole. They specify a cause-effect
   structure with a structure integrated information (Φ) of 1.56 ibits."
2. **Say what limits φₛ.** It is the smallest of three terms. Here `analysis.explain()` says that
   the intrinsic-information requirement binds, with `differentiation (EFFECT)`: the next state is
   almost certain, so the system has little in the way of alternatives. If ii(s) isn't the limit,
   the minimum partition is. Then say which connections it cuts.
3. **Describe the structure.** `print(analysis.distinctions[0])` shows one distinction: the
   mechanism, its cause and effect, and their φ. `ces["A", "B"]` is the distinction of the mechanism
   AB, or a `KeyError` if it has none. Relations bind distinctions that specify the same units in
   the same state.
4. **Say whether it is a complex, or that you don't know.** `pyphi.analyze` doesn't check it.
   `substrate.complexes(state)` does, and finds that A and B are one. Only then call the
   structure a Φ-structure.
5. **Say what the result depends on.** Give the state, and the version of IIT if it isn't the
   current one. If `explain` reports a tie or a small margin, a slightly different network
   could give a different answer.

There is no threshold above which φₛ or Φ counts as large. How large they can be depends on the
number of units: with four binary units, for example, φₛ can't exceed 1.21.

## If only a part was computed

- **`compute="distinctions"`** leaves out φₛ, Φ and the relations. If the result is a
  `ResolvedDistinctions`, these are the distinctions of the cause-effect structure. If it is an
  `UnresolvedDistinctions`, some may not belong to it, because the state that the system specifies
  is tied. This is also the case with `compute="all_distinctions"`. Report their number and the sum
  of their φ as upper bounds, or use `compute="ces"`.
- **`scope`** limits the mechanisms or purviews, so Φ covers only a part of the structure.
  `analysis.ces.big_phi_is_lower_bound` says whether it is certain not to exceed the Φ of the
  complete structure. If it is false, say only that it is the Φ of that part. φₛ isn't
  affected.
- **The setting `mip_search="UPPER_BOUND"`** looks for the minimum partition without proving that
  it found it. In a test on about 1,500 random systems of 8 to 16 units with φₛ > 0, it missed it
  in fewer than 1 of 100. In larger systems that may happen more often, and it doesn't say when.
  Report φₛ as an approximation. It isn't a bound: only `analysis.sia.partition_score` is an upper
  bound, on the smallest normalized φ of any partition. Systems of up to 12 units are searched
  exactly in any case; `analysis.sia.mip_search` is then `"EXACT"`.

## More about a result

- **`analysis.explain()`** gives the minimum partition, the next best one, how close they are, what
  limits φₛ, and which choices were tied. Use it instead of working these out from the attributes.
  `analysis.sia` and each distinction have it too.
- **`analysis.diff(other)`** compares two results: the change in φₛ and Φ, whether the minimum
  partition changed, which distinctions and relations were gained, lost or changed, and which
  settings differ. Its `plot()` draws the comparison.

## Mistakes to avoid

- Giving Φ when asked about φₛ, or the reverse, or calling either one "phi".
- Calling every system with φₛ = 0 reducible. It doesn't exist as one whole, but there are
  several possible reasons (`references/gotchas.md`).
- Calling a system a complex because φₛ > 0.
- Comparing values from different versions of IIT.
- Drawing conclusions about consciousness from a model.
