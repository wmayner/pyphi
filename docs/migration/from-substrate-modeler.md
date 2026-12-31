# Port code from `substrate_modeler`

Bjørn Juel's [`substrate_modeler`](https://github.com/bjorneju/substrate_modeler) builds
networks from units that each have their own update rule. PyPhi now includes its rules, so
you no longer need the package. The networks that PyPhi builds have the same transition
probabilities as `dynamic_tpm`, up to rounding errors and except for three rules
({ref}`below <substrate-modeler-rules>`).

There are two differences in how you write the code:

- **Units.** In `substrate_modeler`, a `Unit` is an object with a rule, inputs, and a state.
  In PyPhi, you describe each unit with a dictionary, and
  {func}`~pyphi.substrate_generator.create_substrate` builds the network. PyPhi also has a
  class called `Unit`, but it holds only a unit's index, label, and number of states.
  Unit indices must be contiguous integers starting from 0 (0, 1, 2, and so on).
- **States.** A PyPhi substrate has no current state. You pass the state to the analysis.

## An example

This is the network called `basic` in PyPhi, written for `substrate_modeler` and PyPhi 1.x:

```python
from units import Unit, Substrate
import pyphi

a = Unit(index=0, inputs=(1, 2), mechanism="or", label="A")
b = Unit(index=1, inputs=(2,), mechanism="copy", label="B")
c = Unit(index=2, inputs=(0, 1), mechanism="xor", label="C")

network = Substrate([a, b, c], state=(1, 0, 0))
subsystem = network.get_subsystem(state=(1, 0, 0))
phi = pyphi.compute.big_phi(subsystem)
```

And this is the same network and analysis in PyPhi 2.0:

```python
import pyphi
from pyphi.substrate_generator import create_substrate

substrate = create_substrate(
    {
        0: {"mechanism": "or", "inputs": (1, 2)},
        1: {"mechanism": "copy", "inputs": (2,)},
        2: {"mechanism": "xor", "inputs": (0, 1)},
    },
    unit_labels=("A", "B", "C"),
)

analysis = pyphi.analyze(substrate, (1, 0, 0), formalism="IIT_3_0")
analysis.phi                        # 2.3125
len(analysis.ces.distinctions)      # 4
```

`formalism="IIT_3_0"` computes the version of IIT that `substrate_modeler` was written for.
It requires the `emd` extra ({ref}`installation <install-pyphi>`). Without it, PyPhi computes
IIT 4.0, and the values have a different meaning ({doc}`/howto/earlier-versions`).

## Replacements

| `substrate_modeler` | PyPhi 2.0 |
| --- | --- |
| `Unit(index=j, inputs=I, mechanism=M, params=P)` | `j: {"mechanism": M, "inputs": I, "params": P}` |
| a unit's `label` | `unit_labels=` of `create_substrate` |
| a unit's `state` and `input_state` | not needed |
| `CompositeUnit` | `j: {"composite": [...], "mechanism_combination": ...}`, see below |
| `Substrate([u0, u1, ...], state=...)` | `create_substrate({0: ..., 1: ...})` |
| `substrate.dynamic_tpm` | `pyphi.convert.to_multidimensional(np.asarray(substrate.tpm))` |
| `substrate.get_network(state)` | `substrate` itself |
| `substrate.get_subsystem(state, nodes)` | `pyphi.System(substrate, state, subset=nodes)` |

For the analysis itself, {doc}`migration-2.0` lists the replacements for `pyphi.compute` and
the other names from PyPhi 1.x.

(substrate-modeler-rules)=
## Rules

The names of the rules and of their parameters are the same, and
{doc}`/reference/mechanisms` describes them all. These are the exceptions:

- `"resonnator"` is spelled `"resonator"`.
- `"weighted_mean"` takes its weights as `input_weights`, like the other rules, instead of
  `weights`.
- `"sor"` is ON with probability `floor` if the inputs match no pattern. In `dynamic_tpm`,
  that probability is always 0. PyPhi does not accept `selectivity` for this rule, because it
  has no effect on `dynamic_tpm`.
- `"mismatch_pattern_detector"` stops with an error in `substrate_modeler` because of a
  misspelled name in its code. PyPhi computes what its documentation describes.
- `"stabilized_sigmoid"` exchanges the inputs and the modulating inputs in
  `substrate_modeler`. PyPhi uses them as documented, so the values differ.

Some rules depend on the unit's own state, such as `"resonator"`. In PyPhi, that state is an
input like any other, as it was in `dynamic_tpm`. PyPhi adds the connection from the unit to
itself, so you list only the other inputs. `get_subsystem(state)` worked differently: it held
each unit's own state at `state` for all possible past states. For networks with such rules,
expect results that differ from those of `get_subsystem`.

### Composite units

Specify the component rules as a list under `"composite"`, and the combination rule as
`"mechanism_combination"`:

```python
unit = {
    "composite": [
        {
            "mechanism": "resonator",
            "inputs": (0, 1, 2),
            "params": {
                "input_weights": (0.5, 0.8, 0.3),
                "determinism": 4.0,
                "threshold": 0.0,
            },
        },
        {
            "mechanism": "mismatch_corrector",
            "inputs": (0,),
            "params": {"bias": 0.5},
        },
    ],
    "mechanism_combination": "selective",
}
```

The combinations also keep their names: `selective` (the default), `average`, `maximal`,
`first_necessary`, `integrator`, and `serial`. `selective` uses the part whose probability is
farthest from ½. If two are equally far, it uses the first in the list.

## Check the result

Compare the new transition probabilities with the old ones before you continue:

```python
import numpy as np

tpm = pyphi.convert.to_multidimensional(np.asarray(substrate.tpm))
np.allclose(tpm, old_substrate.dynamic_tpm)
```

Both arrays then have one dimension for each unit, indexed by its state, and a final
dimension indexing the unit whose probability of being ON is given
({ref}`multidimensional-state-by-unit-form`).

## Where to go next

- {doc}`/howto/build-substrate` shows other ways to describe a network, including custom
  rules.
- {doc}`/howto/matching` covers perception, triggered states, and matching.
