# Interpreting an IIT result

How to read what `analyze` returns, and how to explain it in plain words.

## The summary

Look at `summary.formalism` first. The table is for IIT 4.0. Under IIT 3.0,
`summary.system_phi` is Φ, there is no `summary.big_phi`, and distinctions are called
concepts. Which fields are present depends on what was computed.

| Field | Meaning |
| --- | --- |
| `summary.system_phi` | φₛ: how much these units exist as one whole |
| `summary.cause_phi`, `summary.effect_phi` | φ_c and φ_e: how much the minimum partition takes away from the specified cause and from the specified effect |
| `summary.intrinsic_information` | ii(s), the third term of φₛ. Not in the version of 2023 |
| `summary.requirement_binding` | Which term of ii(s) limits φₛ, and in which direction, as in `differentiation (EFFECT)`. Null if ii(s) isn't the limit |
| `summary.mip` | The minimum partition: where the system is easiest to divide |
| `summary.null_reason` | Why φₛ is 0, if no partition had to be compared or if a tie couldn't be resolved |
| `summary.pre_specificity_phi` | The positive φₛ that two tied states have, if φₛ was set to 0 because their structures differ |
| `summary.big_phi` | Φ: how much structure the units specify |
| `summary.num_distinctions`, `summary.num_relations` | The size of the structure |
| `summary.sum_phi_distinctions`, `summary.sum_phi_relations` | The two parts of Φ |
| `summary.log2_sum_phi_relations` | Only if the sum over relations is too large for a floating-point number. `sum_phi_relations` and `big_phi` are then `"inf"`. Report the logarithm, because Φ isn't infinite |
| `summary.reading_status` | `unique`, or else some mechanism has several equally good causes or effects |

In labels, uppercase is a unit that is ON and lowercase one that is OFF. A unit with more
than two states has its state as a subscript, as in `A₂`, and so does one whose label has no
letters, as in `7₀`. The states in a purview are the ones that the mechanism *specifies*. The
current states can be different.

By default, PyPhi calculates the number of relations and the sum of their φ without listing
them. `inspect` can't show single relations then. Say so instead of inventing them.
In Python, `list(analysis.relations.strongest(k=10))` gives the ten strongest ones.

## How to explain it

Units A and B of `iit4_2023_fig1a` in the state `(0, 1, 1)` are an example. They have
φₛ = 0.0405, φ_c = 0.245, φ_e = 0.172 and Φ = 1.563 ibits, with 3 distinctions and 7
relations.

1. **Give both values, by name.** "A and B have a system integrated information (φₛ) of 0.04
   ibits, so they are a candidate for existing as one whole. They specify a cause-effect
   structure with a structure integrated information (Φ) of 1.56 ibits."
2. **Say what limits φₛ.** It is the smallest of three terms. Here `requirement_binding` is
   `differentiation (EFFECT)`: the next state is almost certain, so the system has little
   in the way of alternatives. If ii(s) isn't the limit, the minimum partition
   is. Then say which connections it cuts.
3. **Describe the structure.** `inspect(result_ref, "ces.distinctions[0]")` shows one
   distinction: the mechanism, its cause and effect, and their φ. In Python,
   `ces["A", "B"]` is the distinction of the mechanism AB, or a `KeyError` if it has none.
   Relations bind distinctions that specify the same units in the same state.
4. **Say whether it is a complex, or that you don't know.** `analyze` doesn't check it.
   `substrate.complexes(state)` does, and finds that A and B are one. Only then call the
   structure a Φ-structure.
5. **Say what the result depends on.** Give the state, and the version of IIT if it isn't the
   current one. If `explain` reports a tie or a small margin, a slightly different network
   could give a different answer.

There is no threshold above which φₛ or Φ counts as large. How large they can be depends on the
number of units: with four binary units, for example, φₛ can't exceed 1.21.

## If only a part was computed

- **`compute="distinctions"`** leaves out φₛ, Φ and the relations. If `summary.congruence` is
  `"resolved"`, these are the distinctions of the cause-effect structure. If it is
  `"unresolved"`, some may not belong to it, because the state that the system specifies is
  tied. This is also the case with `compute="all_distinctions"`. The fields are then called
  `num_distinctions_upper_bound` and `sum_phi_distinctions_upper_bound`. Report them as upper
  bounds, or use `compute="ces"`.
- **`scope`** limits the mechanisms or purviews, so Φ covers only a part of the structure.
  `summary.certified_lower_bound` says whether it is certain not to exceed the Φ of the
  complete structure. If it is false, say only that it is the Φ of that part. φₛ isn't
  affected.
- **`mip_search="UPPER_BOUND"`** looks for the minimum partition without proving that it found
  it. In a test on about 1,500 random systems of 8 to 16 units with φₛ > 0, it missed it in fewer
  than 1 of 100. In larger systems that may happen more often, and it doesn't say when. Report
  `system_phi` as an approximation. It isn't a bound: only `summary.partition_score` is an upper
  bound, on the smallest normalized φ of any partition. Systems of up to 12 units are searched
  exactly in any case; `summary.mip_search` is then `"EXACT"`.

## More about a result

- **`explain`** gives the minimum partition, the next best one, how close they are, what
  limits φₛ, and which choices were tied. Use it instead of working these out from the
  fields. It works for the whole result and for parts such as `"sia"` and
  `"ces.distinctions[0]"`.
- **`diff_results`** compares two results: the change in φₛ and Φ, whether the minimum partition
  changed, which distinctions and relations were gained, lost or changed, and which settings
  differ. `plot(ref, kind="diff")` draws it.

## Mistakes to avoid

- Giving Φ when asked about φₛ, or the reverse, or calling either one "phi".
- Calling every system with φₛ = 0 reducible. It doesn't exist as one whole, but there are
  several possible reasons (see the gotchas).
- Calling a system a complex because φₛ > 0.
- Comparing values from different versions of IIT.
- Drawing conclusions about consciousness from a model.
