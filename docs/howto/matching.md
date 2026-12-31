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

# Study perception and matching

A cause-effect structure belongs to the system alone. It is the same whether the system
reached its state because of something in the outside world or by chance. Mayner, Juel &
Tononi (2024) add the connection to the world with two questions:

- **Perception**: how much of the structure did a stimulus trigger?
- **Matching**: do the stimuli of the system's own environment trigger more, and more
  varied, structure than random stimuli would?

This guide answers both for a small network with {mod}`pyphi.matching`.

## Describe the system and its senses

X and Y are the *sensory interface*. X excites A, Y excites B, and A and B excite each
other. A and B are the system:

```{code-cell} python
import numpy as np
import pandas as pd
import pyphi
from pyphi.matching import PerceptualSystem
from pyphi.substrate_generator import build_substrate

pyphi.config.progress_bars = False

labels = ["X", "Y", "A", "B"]
# Row: from, column: to
weights = pd.DataFrame(0.0, index=labels, columns=labels)
weights.loc["X", "A"] = weights.loc["Y", "B"] = 1
weights.loc["A", "B"] = weights.loc["B", "A"] = 1

substrate = build_substrate(
    "sigmoid", weights.to_numpy(), determinism=1, unit_labels=labels
)
system = PerceptualSystem(
    substrate, system_indices=["A", "B"], sensory_indices=["X", "Y"]
)
```

## Measure what each stimulus triggers

A stimulus is a state of X and Y. PyPhi holds them in that state for `tau_clamp` steps,
and takes the most probable state of A and B after `tau` steps as the response. In the
paper, the stimulus is held the whole time, so the two numbers are the same. The structure
of A and B is then unfolded in this response, with X and Y still held at the stimulus. So it
doesn't matter how X and Y would change by themselves.

```{code-cell} python
perceptions = system.perceptions(tau=2, tau_clamp=2)

pd.DataFrame(
    {
        "stimulus": stimulus,
        "response": perception.ces.sia.current_state,
        "Φ": perception.ces.big_phi,
        "richness": perception.richness,
    }
    for stimulus, perception in perceptions.items()
).round(2)
```

The *perceptual richness* is the part of Φ that the stimulus triggered. Here the
structures are equally large for all four stimuli. But if X and Y agree, the stimulus
triggers about twice as much of the structure, because each of A and B is then pushed the
same way by its own input and by the other unit.

To see where the number comes from, look at one perception:

```{code-cell} python
perceptions[1, 1].to_pandas()[
    ["mechanism", "phi", "p", "q", "triggering", "distinction_perception"]
].round(2)
```

There is one row for each distinction. `p` is the probability of the mechanism's state
given the stimulus, and `q` is its average over all stimuli. The *triggering coefficient*
compares the two on a scale from 0 to 1. It is 1 if the stimulus alone was enough to
bring about the state, and 0 if it didn't make the state more probable. The richness is the sum
of $\varphi$ over the distinctions and relations, each multiplied by its coefficient.

## Measure how well the system matches a world

A *world* gives the probability of each stimulus. In the first one below, X and Y always
agree. In the second, they always differ:

```{code-cell} python
from pyphi.matching import MatchingAnalysis

worlds = {
    "X and Y agree": {(0, 0): 0.5, (1, 1): 0.5},
    "X and Y differ": {(1, 0): 0.5, (0, 1): 0.5},
}

results = {
    name: MatchingAnalysis(perceptions, world).exact_matching(k=4)
    for name, world in worlds.items()
}
pd.DataFrame(
    {
        name: {
            "this world": result.world_differentiation,
            "random stimuli": result.noise_differentiation,
            "matching": result.value,
        }
        for name, result in results.items()
    }
).T.round(2)
```

The first two columns are the *perceptual differentiation* of a sequence of `k` stimuli:
how much structure the whole sequence triggers, if a distinction or relation that occurs
several times is counted only once. A sequence has a high value if its stimuli trigger
structures that are both rich and different from each other. *Matching* is the difference
between the world and random stimuli.

This system matches the world in which X and Y agree. That is what its connections are
suited to, since A and B excite each other. In the other world it does worse than with
random stimuli, and the value is negative. If A and B inhibited each other instead, it
would be the other way round.

### Exact values and samples

{meth}`~pyphi.matching.MatchingAnalysis.exact_matching` computes the expected value over all
sequences. {meth}`~pyphi.matching.MatchingAnalysis.matching` draws random sequences instead,
as the simulations in the paper do. Use it to see how much the result varies between
sequences:

```{code-cell} python
analysis = MatchingAnalysis(perceptions, worlds["X and Y agree"])
analysis.matching(k=4, n_trials=32, seed=0)
```

Eq. 21 in the paper takes the largest value over all contiguous parts of the sequence.
PyPhi uses the whole sequence unless you pass `subsequence_max=True`. The two are equal for
`k=2`, and move apart as the sequence gets long compared with the number of different
stimuli.

## Check that the system is a complex

According to IIT, only the structure of a complex is an experience. PyPhi doesn't check
that your system is one, so do this for every response:

```{code-cell} python
for stimulus, perception in perceptions.items():
    state = stimulus + perception.ces.sia.current_state
    print(state, substrate.maximal_complex(state).unit_indices)
```

In all four states, the complex with the highest $\varphi_s$ consists of units 2 and 3, which
are A and B. The search doesn't hold X and Y at a stimulus. It treats them like any other
units outside the system, so its $\varphi_s$ differs from that of the perceptions.

## Before you interpret a result

- **Is `tau` long enough?** The paper chooses it so that the stimulus has the largest effect.
  In this network, X reaches B only through A, in two steps. With `tau=1`, all stimuli
  trigger the same amount, and matching is zero in both worlds.
- **Which version of IIT?** The paper uses the 2023 definition of $\varphi_s$. Here it makes no
  difference, but it can. Pass `formalism="IIT_4_0_2023"` to `perceptions` to use it.

## Where to go next

- {mod}`pyphi.matching` for more kinds of worlds, such as {func}`~pyphi.matching.segment` for
  bars and {func}`~pyphi.matching.superpose` to combine them.
- {doc}`visualize` for `plot_perception` and `plot_matching`.
- Mayner WGP, Juel BE, Tononi G (2024). Intrinsic meaning, perception, and matching.
  [arXiv:2412.21111](https://arxiv.org/abs/2412.21111).
