---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Add your own measure, partitions, or tie rule

If you work on the theory itself, you may want to know what would change if $\varphi$ were
measured differently, or if fewer partitions were considered. You can replace these components
without modifying PyPhi. Write a function, register it under a name, and select it in the
configuration.

| To replace | Register it with | Select it with |
| --- | --- | --- |
| The measure of $\varphi$ | {data}`~pyphi.measures.distribution.composite_measures` | `mechanism_phi_measure`, `system_phi_measure` |
| The partitions of a system | {data}`~pyphi.partition.system_partition_types` | `system_partition_scheme` |
| The partitions of a mechanism | {data}`~pyphi.partition.partition_types` | `mechanism_partition_scheme` |
| The rule for ties | {data}`~pyphi.resolve_ties.phi_object_tie_resolution_strategies` | `purview_tie_resolution` and others |

To define a new kind of *unit*, you do not need any of this. Pass your function directly to
{func}`~pyphi.substrate_generator.build_substrate` ({doc}`build-substrate`).

The examples use this system:

```{code-cell} python
import numpy as np
import pandas as pd
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
system = pyphi.System(substrate, (0, 1, 1), subset=("A", "B"))
```

## A different measure of φ

$\varphi$ is the logarithm of how many times more probable a state is in the intact system,
multiplied by the probability of the state (the *selectivity*). What if we leave out the
second factor?

```{code-cell} python
from pyphi.measures.distribution import composite_measures


@composite_measures.register("LOG_RATIO")
def log_ratio(
    forward_repertoire,
    partitioned_forward_repertoire,
    selectivity_repertoire,
    state=None,
):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(forward_repertoire / partitioned_forward_repertoire)
```

PyPhi calls the function with these parameter names, so keep them unchanged.

Each version of IIT accepts only its compatible measures, so that a different quantity is not
mistaken for $\varphi$. Define a version that accepts yours:

```{code-cell} python
from pyphi.formalism import IIT4_2026Formalism
from pyphi.formalism.base import FORMALISM_REGISTRY


class WithoutSelectivity(IIT4_2026Formalism):
    name = "IIT_4_0_LOG_RATIO"
    compatible_measures = IIT4_2026Formalism.compatible_measures | {"LOG_RATIO"}
    compatible_mechanism_measures = frozenset({"LOG_RATIO"})


FORMALISM_REGISTRY.register("IIT_4_0_LOG_RATIO", WithoutSelectivity());
```

Then select both:

```{code-cell} python
standard = system.distinctions().to_pandas()

changed = {
    "iit_version": "IIT_4_0_LOG_RATIO",
    "mechanism_phi_measure": "LOG_RATIO",
}
with pyphi.config.override(changed):
    without_selectivity = system.distinctions().to_pandas()

pd.DataFrame(
    {
        "standard": standard.set_index("mechanism").phi,
        "without selectivity": without_selectivity.set_index("mechanism").phi,
    }
).round(3)
```

So far, only mechanism $\varphi$ uses the custom measure. To use it for $\varphi_s$ as well:

- Register it with
  `@composite_measures.register("LOG_RATIO", applies_intrinsic_information_requirement=True)`.
  $\varphi_s$ then still cannot exceed ii(s), as required by the current version.
- Add `compatible_system_measures = frozenset({"LOG_RATIO"})` to the class.
- Also select it as `system_phi_measure`.

To start from IIT 4.0 (2023), derive your class from
{class}`~pyphi.formalism.iit4.formalism.IIT4_2023Formalism` and omit the first step. Combine
it with the other settings of that version:
`{**pyphi.iit4_2023, "iit_version": "…"}`. The `formalism=` argument accepts only PyPhi's
built-in versions.

{class}`~pyphi.formalism.iit4.formalism.IIT4_2026Formalism` has other methods that you can
override in the same way. See {mod}`pyphi.formalism.base`.

## A different set of partitions

A function for the partitions of a system takes the units and yields partitions. This one
considers only those that cut all outputs of a single unit:

```{code-cell} python
from pyphi import Direction
from pyphi.models.partitions import DirectedBipartition
from pyphi.partition import system_partition_types


@system_partition_types.register("OUTPUTS_OF_ONE")
def outputs_of_one(units, unit_labels=None):
    for unit in units:
        others = tuple(other for other in units if other != unit)
        yield DirectedBipartition(
            Direction.EFFECT, (unit,), others, unit_labels=unit_labels
        )


whole = pyphi.System(substrate, (1, 1, 0))
standard = whole.sia()
with pyphi.config.override(system_partition_scheme="OUTPUTS_OF_ONE"):
    restricted = whole.sia()

pd.concat(
    {"standard": standard.to_pandas(), "restricted": restricted.to_pandas()}
)[["phi", "partition"]].droplevel(1)
```

The restricted set does not contain the partition that separates C from its inputs, so a
reducible system appears to be integrated.

Under IIT 4.0, a partition must leave some part of the system without outputs to the
rest; any other partition yielded by your function is ignored.

## A different rule for ties

A tie rule takes a candidate and returns the value to compare. This one prefers purviews
that include unit A. It is used only for purviews that are tied by $\varphi$:

```{code-cell} python
from pyphi.resolve_ties import phi_object_tie_resolution_strategies

system = pyphi.examples.basic_system()
A = 0


@phi_object_tie_resolution_strategies.register("INCLUDES_A")
def includes_a(candidate):
    return A in candidate.purview


print("standard: ", system.mie(("C",)).purview)
with pyphi.config.override(purview_tie_resolution=["PHI", "INCLUDES_A"]):
    print("preferred:", system.mie(("C",)).purview)
```

## Before you rely on it

- **Test it on a system that you can calculate by hand.** PyPhi cannot know whether your
  function does what you intend.
- **Expect it to be slower.** The {doc}`fast methods <../theory/algorithms>` apply only to the
  standard measures and partitions. Custom extensions evaluate all partitions sequentially.
- **A {doc}`campaign <campaigns>` cannot use custom extensions directly** and raises an error,
  because its jobs start fresh Python processes. Instead, write a module that registers your
  function and pass {meth}`Campaign.map <pyphi.campaign.Campaign.map>` a function from that
  module that sets the option and runs the analysis. Multicore execution on a single machine
  works as usual, because PyPhi sends your function to its worker processes.
- **Keep the code with your results.** A saved result records only the registered name, not
  the function itself.

## Where to go next

- {doc}`tie-breaking` for the built-in tie rules.
- {doc}`configure` for how options are set.
- {doc}`../contributing` if your extension would be useful to others.
