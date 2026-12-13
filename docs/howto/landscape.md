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

# Explore substrate parameter landscapes

Every quantity PyPhi computes is a function of the substrate's parameters:
change a connection weight and $\varphi_s$ changes with it. `pyphi.landscape`
makes that function inspectable along one parameter axis —
`landscape_section` evaluates the system irreducibility analysis over a grid
of parameter values, and `perturb` estimates local derivatives at a single
point. Both track not just $\varphi_s$ but the identity of every discrete
selection behind it, because the landscape's most important features are the
places where a selection *switches*.

```{code-cell} python
import numpy as np

import pyphi

pyphi.config.progress_bars = False
```

## A parameter axis

A parameter axis is any callable mapping a float to a `Substrate`. For
substrates built from a weight matrix, `weight_axis` varies a single
connection. Here we use the three-unit substrate of Figure 1A of the IIT 4.0
paper — the same network as {func}`pyphi.examples.iit4_2023_fig1a_substrate`
— taking its A→B coupling (published value 0.7) as the axis:

```{code-cell} python
from pyphi.substrate_generator import ising

weights = np.array(
    [
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ]
)
axis = pyphi.weight_axis([ising.probability] * 3, weights, (0, 1), temperature=0.25)
```

## A section through the landscape

`landscape_section` analyzes the substrate at every grid point and returns a
tidy table (pass `parallel=True` to evaluate grid points across CPU cores, and
`on_unreachable="skip"` if some parameter values make the state unreachable):

```{code-cell} python
section = pyphi.landscape_section(axis, (1, 0, 0), np.linspace(0.40, 0.75, 15))
section.df[
    ["theta", "phi", "signed_phi", "normalized_phi", "partition_margin", "binding", "regime"]
].round(4)
```

The `regime` column groups grid points by their **selection regime**: a
stretch of the axis on which the minimum partition, the specified cause and
effect states, and the term that sets $\varphi_s$ all stay the same. The last
of these is the `binding` column. $\varphi_s$ is the smallest of the cause
integration, the effect integration and, under the default formalism, the
intrinsic information $\mathit{ii}(s)$; `binding` names which one it is
(`cause`, `effect` or `intrinsic_information`).

Within a regime the values vary smoothly with the parameter, with one
exception: $\mathit{ii}(s)$ is itself a minimum, so while it binds, a corner
can remain inside a regime. What happens at a regime boundary depends on which
selection switches there:

- **The binding term alone.** The values are continuous and their slope
  changes, because $\varphi_s$ is a minimum over the terms. Here the binding
  term passes from the effect integration to the cause integration between
  $\theta = 0.473$ and $0.474$.
- **The minimum partition.** While the cause or effect integration binds, the
  *normalized* values are continuous, since they are a minimum over
  partitions, and $\varphi_s$ itself jumps when the two partitions sever
  different numbers of connections. Here the MIP switches near
  $\theta \approx 0.453$: $\varphi_s$ drops from 0.68 to 0.27 while
  `normalized_phi` continues smoothly. While $\mathit{ii}(s)$ binds it is the
  reverse: $\varphi_s = \mathit{ii}(s)$ does not depend on the partition, and
  the normalized values jump.
- **A specified state.** Every value can jump, normalized or not. Here the
  specified cause state switches near $\theta \approx 0.70$ and $\varphi_s$
  falls to zero.

`boundaries` brackets every switch at the grid's resolution. A bracket can
hold more than one switch: the first one here holds both the MIP switch and
the change of binding term, and the last holds a switch of the partition, of
the specified effect state and of the binding term together. A finer grid
over a bracket separates them.

```{code-cell} python
section.boundaries
```

The raw analysis objects are kept alongside the table (`section.sias`), so
any point can be inspected in full detail.

## Local derivatives and distance to a switch

`perturb` evaluates three analyses (at $\theta - h$, $\theta$, $\theta + h$)
and reports finite-difference derivatives. The default quantity is
`signed_phi`, the value *before* the positive-part clamp. The clamped `phi`
is exactly flat wherever the integration is negative, so its derivative says
nothing there; the signed value still varies with the parameter.

The signed values are well defined at a reducible point only when every
system partition is evaluated. By default an analysis stops at the first
partition it finds with non-positive integration
(`shortcircuit_sia=True`), and the signed values it reports are that
partition's: they change with the order in which the units are listed.
`landscape_section` and `perturb` therefore evaluate every point with
`shortcircuit_sia=False`, whatever the active configuration says. The
`SIGNED_NORMALIZED_PHI` step of the default `sia_tie_resolution` then selects,
among the partitions that tie at zero, the one whose normalized integration
before the clamp is most negative, so the result does not depend on the order
of the units. The price is that a point with $\varphi_s = 0$ costs a full
partition sweep, the same as a point with $\varphi_s > 0$.

```{code-cell} python
result = pyphi.perturb(axis, (1, 0, 0), 0.7)
{
    "value": round(result.value, 6),
    "derivative": round(result.derivative, 4),
    "same_regime": result.same_regime,
}
```

`same_regime` says whether all three evaluation points share one selection
regime: the same minimum partition, the same specified states and the same
binding term. When it is `False`, the estimate straddles a switch: trust only
the one-sided `left_derivative` and `right_derivative`, each on its own side.
When it is `True`, also compare the two one-sided values. A large disagreement
between them marks a corner inside the regime, which can happen while
$\mathit{ii}(s)$ binds.

Under IIT 3.0 the check is weaker. Φ depends on the purviews of each concept,
which are further discrete selections, and an analysis computed for a section
or a perturbation does not record them. A regime is then identified by the
system partition alone, so `same_regime=True` does not exclude a jump of Φ
between the three points. The one-sided derivatives are the only sign of one.
IIT 3.0 also rounds Φ to six decimal places, so use a step near `h=1e-3`
there; `perturb` warns when the step is too small to resolve the derivative.

The margins reported by the analysis (see
{doc}`Control tie-breaking <tie-breaking>`) are in the selections' own value
units. `perturb` converts them into *parameter* units: `switch_distances`
divides each margin by the rate at which it is shrinking, giving a
first-order estimate of how far the parameter can move before that selection
switches.

```{code-cell} python
{name: round(d, 5) for name, d in result.switch_distances.items()}
```

This substrate — the published Figure 1A system, at its published weights —
is about `0.0017` away, in the A→B weight, from a switch in the specified
cause state. Crossing it sends $\varphi_s$ to zero: the published weights lie close to
a boundary where the substrate specifies a different past state. That
distance is invisible in $\varphi_s$ itself and in its derivative; it is
what the margins and `switch_distances` are for. The estimate is
first-order, so check a candidate switch by evaluating on both sides.

```{code-cell} python
before = pyphi.analyze(axis(0.700), (1, 0, 0), compute="sia")
after = pyphi.analyze(axis(0.704), (1, 0, 0), compute="sia")
(float(before.phi), tuple(before.system_state.cause.state)), (
    float(after.phi),
    tuple(after.system_state.cause.state),
)
```

## Optimizing over weights

`landscape_section` shows $\varphi_s$ *along* an axis; `pyphi.optimize`
*searches* over one. Give it a builder mapping a parameter vector to a
substrate — `weight_axes` builds one, the vector analogue of `weight_axis` —
a box of bounds, and a seed. The optimizer is population-based and
gradient-free, so it does not need the objective to be continuous. It does
need the objective to carry information over the whole box, which the clamped
$\varphi_s$, flat at zero over every reducible candidate, does not. The
default objective is therefore signed normalized $\varphi_s$. It is
continuous where the minimum partition switches while the cause or effect
integration binds; it can still jump where a specified state switches, and at
a partition switch while $\mathit{ii}(s)$ binds. For a signed quantity or a
callable objective, `optimize` evaluates every candidate with
`shortcircuit_sia=False`, for the reason given above. Pass
`goal="minimize"` to search for a minimum instead. Before the search starts,
`optimize` builds the substrate at the midpoint of the bounds and the
candidate system on it, so a wrong number of bounds, a state of the wrong
length or an out-of-range `subset` raises its own error immediately.

```{code-cell} python
box_axis = pyphi.weight_axes(
    [ising.probability] * 3, weights, [(0, 1), (1, 0)], temperature=0.25
)
result = pyphi.optimize(
    box_axis, (1, 0, 0), [(0.1, 1.3), (0.1, 1.3)], seed=20260711, popsize=6, maxiter=8
)
float(result.best_objective), result.best_params
```

Every evaluation is logged to `result.to_pandas()`, and
`result.save("run_seed20260711.json")` persists the complete result — the
winning substrate and its analysis, the trajectory, and the run metadata —
which `pyphi.OptimizationResult.load` reads back.

```{code-cell} python
result.to_pandas().head()
```

## Notes

- Setting a weight to exactly 0 removes the connection from the derived
  connectivity matrix — a discrete topology change. A section whose grid
  crosses 0 will show it as its own (typically reducible) regime.
- Each grid point is one full SIA, so section cost scales linearly with the
  grid and exponentially with the number of units; `perturb` costs exactly
  three analyses.
- For sweeping the discrete axes of a *fixed* substrate — states and
  candidate subsystems — see
  {doc}`Sweep states and subsystems <sweep>`.
