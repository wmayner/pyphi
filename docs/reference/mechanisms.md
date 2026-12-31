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

# Built-in unit rules

{mod}`pyphi.substrate_generator` constructs networks from an update rule for each unit:
the probability that the unit is ON at the next step, given the current states of its
inputs. This page lists the built-in rules included with PyPhi. In the code they are
called *mechanisms* (distinct from the IIT meaning of a mechanism as a set of units in
their current state).

There are two ways to use them:

- {func}`~pyphi.substrate_generator.build_substrate` takes the name of a rule and a matrix of
  weights. Use it when all units follow the same rule, or a few different ones.
- {func}`~pyphi.substrate_generator.create_substrate` takes a description of each unit: its
  rule, its inputs, and its parameters. Use it for logic gates and for units with
  heterogeneous rules or parameters.

```{code-cell} python
import numpy as np
from pyphi.substrate_generator import build_substrate, create_substrate

weights = np.array([[0.2, 0.8], [0.8, 0.2]])
sigmoids = build_substrate("sigmoid", weights, determinism=3.0)

gates = create_substrate(
    [
        {"mechanism": "or", "inputs": (1, 2)},
        {"mechanism": "and", "inputs": (0, 2)},
        {
            "mechanism": "sigmoid",
            "inputs": (0, 1),
            "params": {"determinism": 2.0},
        },
    ]
)
```

{doc}`../howto/build-substrate` explains both functions, as well as how to define a custom
rule.

## Symbols

$s_i$
: The state of input $i$, 0 or 1. The same state written as −1 or +1 is
  $x_i = 2 s_i - 1$.

$w_i$
: The weight of input $i$. With `build_substrate`, the inputs of a unit are the units with
  a nonzero weight to it, unless you specify others with `inputs`. With `create_substrate`,
  every input has weight 1 unless `input_weights` is provided in the unit's `params`, with
  one weight per input: `"params": {"input_weights": (0.2, 0.8)}`.

$n$
: The number of inputs.

$z$
: The unit's own current state, as −1 or +1.

$\sigma$
: The logistic function, $\sigma(y) = 1 / (1 + e^{-y})$.

$f$ and $c$
: The parameters `floor` and `ceiling`, the lowest and highest probability. They are 0 and
  1 by default. A `floor` above 0 or a `ceiling` below 1 adds noise to a rule.

## Weighted sums

| Name | Probability of being ON | Parameters and defaults |
| --- | --- | --- |
| `"sigmoid"` | $f + (c - f)\,\sigma\big(k\,(\sum_i w_i x_i - \theta)\big)$ | $k$: `determinism` (5). $\theta$: `threshold` (0). `ising` (`True`; `False` uses $s_i$ in place of $x_i$). `floor`, `ceiling`. |
| `"ising"` | $\sigma\big((\sum_i w_i x_i - h) / T\big)$ | $T$: `temperature` (1). $h$: `field` (0). `constant_log_odds` (`False`; `True` multiplies $T$ by $\sum_i w_i$). |
| `"weighted_mean"` | $f + (c - f)\big(\tfrac12 + \sum_i w_i x_i / (2 n \sum_i w_i)\big)$ | `floor`, `ceiling` |
| `"gaussian"` | $\exp\big(-\tfrac12 (\sum_i w_i x_i - \mu)^2 / s^2\big)$ | $\mu$: `mu` (0). $s$: `sigma` (0.5). |
| `"naka_rushton"` | $y^e / (y^e + \theta)$, where $y = \sum_i w_i s_i$ | $e$: `exponent` (2). $\theta$: `threshold` (1). |
| `"logical_or"` | 1 if $\sum_i w_i s_i \ge 1$, otherwise 0 | |
| `"logical_and"` | 1 if $\sum_i w_i s_i \ge$ the number of positive weights, otherwise 0 | |

`"sigmoid"` with `determinism` $= 1/T$ and `threshold` $= h$ is the same as `"ising"`. The
larger `determinism` is, the closer the unit is to a deterministic threshold. Both states
remain possible unless one has a probability below approximately 10⁻³⁰⁸, which underflows
to 0. If all weights are 1, `"logical_or"` and `"logical_and"` are equivalent to the
`"or"` and `"and"` gates below. Only `"sigmoid"` and `"weighted_mean"` are available in
`create_substrate`.

## Logic gates

A gate depends only on which of its inputs are ON; the magnitudes of the weights have no
effect. The probability of being ON is $c$ if the condition holds, and $f$ if it does not.

| Name | Inputs | Condition |
| --- | --- | --- |
| `"copy"` | 1 | the input is ON |
| `"and"` | any number | all are ON |
| `"nand"` | any number | at least one is OFF |
| `"or"` | any number | at least one is ON |
| `"nor"` | any number | none is ON |
| `"xor"` | 2 | exactly one is ON |
| `"parity"` | any number | an odd number of them are ON |
| `"nparity"` | any number | an even number of them are ON |
| `"majority"` | any number | more than half are ON |

`"democracy"` is a graded version of `"majority"`: the probability is
$f + (c - f) \sum_i s_i / n$.

## Patterns

A pattern is a tuple with the state of each input, 0 or 1, in the order of the inputs.

| Name | Probability of being ON | Parameters |
| --- | --- | --- |
| `"sor"` | $c$ if the inputs match a pattern in `pattern_selection`, otherwise $f$ | `pattern_selection`, `floor`, `ceiling` |
| `"gabor"` | $c$ if the inputs match a pattern in `preferred_states`, $f$ if they match the opposite of one, otherwise ½ | `preferred_states`, `floor`, `ceiling` |
| `"boolean"` | 1 if the inputs match a pattern in `on_inputs`, otherwise 0. Only for `build_substrate`, with weights of 0 or 1 | `on_inputs` |

For `"boolean"`, the input order starts at the unit itself, continues through the
remaining units, and wraps around from unit 0.

## Rules that depend on the unit's own state

These rules read the unit's own current state in addition to its inputs.
`create_substrate` adds the self-connection automatically; with `build_substrate`, assign
the unit a nonzero self-weight.

`"resonator"`
: Each input pushes the unit toward the state that it is already in. The probability is
  $f + (c - f)\,\sigma\big(k\,(z \sum_i g_i w_i - \theta)\big)$. The factor $g_i$ depends on
  the states of the unit and the input: 1.5 if both are ON, 1 if both are OFF, 0.75 if only
  the input is ON, and 0.5 if only the unit is ON. $k$ (`determinism`) and $\theta$
  (`threshold`) are required. `weight_scale_mapping` changes $g_i$.

`"mismatch_corrector"`
: For one input. If the unit and its input are in different states, the unit copies the
  input: $c$ if the input is ON, $f$ if it is OFF. If they are in the same state, the
  probability is $\tfrac12 - z\,b/2$, where $b$ is `bias` (0).

`"mismatch_pattern_detector"`
: Responds strongly when the inputs disagree with the unit's state. If the inputs match a
  pattern in `pattern_selection`, the probability is $c$ when the unit is OFF and
  $\tfrac12 + (c - \tfrac12)/\kappa$ when it is ON. If they do not, it is $f$ when the unit
  is ON and $\tfrac12 - (\tfrac12 - f)/\kappa$ when it is OFF. $\kappa$ is `selectivity`
  (1), or its reciprocal if that is larger.

`"modulated_sigmoid"`, `"stabilized_sigmoid"`
: Some inputs, the *modulators*, change the threshold and slope of a sigmoid instead of
  adding to its sum. See {func}`~pyphi.substrate_generator.mechanisms.modulated_sigmoid`
  and {func}`~pyphi.substrate_generator.mechanisms.stabilized_sigmoid`.

`"biased_sigmoid"` does not read its own state, but works in a similar way: the unit is
pulled toward the state of its last input. See
{func}`~pyphi.substrate_generator.mechanisms.biased_sigmoid`.

## Several rules in one unit

In `create_substrate`, a unit can have several rules, each with its own inputs. List them
under `"composite"`, and specify how to combine their probabilities $p_1, p_2, \ldots$
with `"mechanism_combination"`:

```{code-cell} python
composite = create_substrate(
    [
        {
            "composite": [
                {"mechanism": "and", "inputs": (0, 1)},
                {
                    "mechanism": "copy",
                    "inputs": (2,),
                    "params": {"ceiling": 0.8},
                },
            ],
            "mechanism_combination": "maximal",
        },
        {"mechanism": "copy", "inputs": (0,)},
        {"mechanism": "copy", "inputs": (1,)},
    ]
)
```

| Name | Combined probability |
| --- | --- |
| `"selective"` (default) | The $p_i$ farthest from ½, or the first such value in case of a tie. |
| `"average"` | The mean of the $p_i$ |
| `"maximal"` | The largest $p_i$ |
| `"integrator"` | The sum of the $p_i$, capped at 1 |
| `"serial"` | $1 - \prod_i (1 - p_i)$ |
| `"first_necessary"` | $p_1$ if it is at most ½. Otherwise, the other rules add to it: $p_1 + (1 - p_1)\,\sigma\big(5\,(a - \tfrac12)\big)$, with $a = 1 - \prod_{i>1} (1 - p_i)$. |
