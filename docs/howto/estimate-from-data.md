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

# Estimate a substrate from data

When you have recordings instead of a known transition matrix, PyPhi can
estimate the matrix and quantify the uncertainty in $\varphi_s$ given that data.
This page demonstrates both on a network with known ground truth, showing where
estimation succeeds and where it fails.

## Data requirements

IIT is defined in terms of how a system responds when *placed* into each of its
states. How your data was collected therefore determines what inferences it can
support, and PyPhi requires you to specify the regime:

`regime="perturbational"`
: You set the state of the units on every trial and recorded the next state. If
  every state was tested, the transition matrix is identified and estimation
  reduces to counting.

`regime="observational"`
: You recorded the network running autonomously. The estimate then depends on
  the assumption that no unrecorded external factors drive the units. States
  that never occurred are not merely uncertain: the data provides no information
  about them.

The estimate also assumes that you have chosen the appropriate units and time
step. {doc}`grain-search` addresses that choice.

## Estimate the transition probabilities

Here the "experiment" places the example network into each of its eight states
100 times and records the resulting next state:

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False

truth = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)

def run_trials(per_state, seed):
    rng = np.random.default_rng(seed)
    states = pyphi.utils.all_states((2, 2, 2))
    current = [s for s in states for _ in range(per_state)]
    following = [truth.simulate(s, timesteps=2, rng=rng)[1] for s in current]
    return np.array(current), np.array(following)

posterior = pyphi.estimate_substrate(
    run_trials(per_state=100, seed=0),
    regime="perturbational",
    unit_labels=("A", "B", "C"),
)
posterior
```

The data is a tuple of two arrays, the states before and after, with one row per
trial and one column per unit. {ref}`Recordings <passive-recording>` are passed
in a different format.

The result is a *distribution* over transition matrices. Each probability has a
Beta posterior, starting from a weak (Jeffreys) prior. `posterior.sample(seed=0)`
draws one possible network from it, and "Coverage" reports how many of the states
were observed at all.

## Propagate uncertainty to φₛ

{func}`pyphi.phi_posterior` draws many networks from the posterior and computes
$\varphi_s$ for each. Here we evaluate it for units A and B, whose true value is
0.0405:

```{code-cell} python
phi = pyphi.phi_posterior(
    posterior, state, subset=("A", "B"), n_samples=200, seed=1
)
phi
```

```{code-cell} python
phi.quantiles([0.05, 0.5, 0.95]).round(3)
```

We simulated this experiment 100 times, with 100 draws each. The interval from the 5% to the
95% quantile contained the true value 92 times. Two factors can make an interval misleading:

- **Few trials.** The prior pulls every probability toward 1/2, which can bias $\varphi_s$
  downward or upward. With 20 trials per state, the median for unit C was typically about 0.14,
  compared with a true value of 0.21.
- **An unstable result.** More data does not always help, as
  {ref}`shown below <posterior-stability>`.

To report whether the system is integrated, choose the smallest value of practical
interest and compute how often it is exceeded:

```{code-cell} python
phi.p_above(0.01)
```

The threshold is up to you, because data cannot show that $\varphi_s$ is *exactly* zero.
If a connection is missing, for example, the estimate still contains a weak one, and
$\varphi_s$ is slightly above zero in many of the draws regardless of sample size.

```{warning}
Do not analyze `posterior.mean_substrate()` and report its $\varphi_s$. Averaging
treats estimation uncertainty about the network as intrinsic noise *in* the network,
and noise alters $\varphi_s$.
```

The draws also show which units form the complex with the highest $\varphi_s$, and how often:

```{code-cell} python
phi.complex_identity
```

(posterior-stability)=
## Check whether φₛ is stable

More data narrows the interval, but only if small errors in the matrix produce
small changes in $\varphi_s$. That is not always the case. Consider all three
units with ten times as many trials:

```{code-cell} python
large = pyphi.estimate_substrate(
    run_trials(per_state=1000, seed=0), regime="perturbational"
)
whole = pyphi.phi_posterior(large, state, n_samples=200, seed=1)

print("true φ_s:", round(pyphi.analyze(truth, state, compute="sia").phi, 3))
print("draws with φ_s = 0:", np.mean(whole.samples == 0))
```

The true value is 0.134, and yet most of the draws are exactly zero. The reason
appears in the row "Smallest margin at mean" on the summary card, or in detail:

```{code-cell} python
whole.mean_margins
```

A system specifies the cause state and the effect state that score highest. In
this network, the top two states score nearly identically, so errors of a few thousandths in
the probabilities often switch which state is selected, causing $\varphi_s$ to drop to zero.
In simulated experiments with 100,000 trials per state, the median draw was within 5% of the
true value in 15 of 20 cases. With one million trials, it was within 5% in all 20.

An exact tie in the true network is worse, because no amount of data resolves it. If two
connections are equally strong, for example, two partitions can tie, and $\varphi_s$ can
differ at the tie from its values just off the tie; an empirical estimate is never exactly on
the tie.

The margins indicate when you are in one of these regimes. When a margin is small compared
with the spread of the draws, report the full distribution and the margin rather than a single
point estimate. {doc}`tie-breaking` covers margins in more detail.

## Identify real connections

An estimated matrix is never exactly zero anywhere, so every unit appears to
depend on every other. {meth}`~pyphi.inference.SubstratePosterior.edge_probability`
gives the fraction of draws in which one unit changes another's probability of
being ON by more than a threshold you choose:

```{code-cell} python
import pandas as pd

edges = large.edge_probability(n_samples=500, seed=2, threshold=0.1)
pd.DataFrame(edges, index=truth.unit_labels, columns=truth.unit_labels).round(2)
```

Rows are inputs and columns are outputs. The two connections the network does
not have, B to C and C to A, have probabilities near zero.

(passive-recording)=
## Use a passive recording

Pass the recording as a single array of consecutive states:

```{code-cell} python
recording = truth.simulate(state, timesteps=200, seed=3)
observed = pyphi.estimate_substrate(recording, regime="observational")
observed.coverage.to_pandas()
```

If there are several recordings, or one with gaps, pass a list containing one array per
uninterrupted segment, such as `pyphi.estimate_substrate([first, second], ...)`. The segments
can have different lengths.

`observed.coverage.uncovered_states` lists the states that never occurred. Their
transition probabilities come entirely from the prior, and $\varphi_s$ depends on
them. In a network that visits only a few of its states, that part of the answer
reflects only the prior, regardless of how long the recording is.

## Before you rely on it

- **Cost.** The time is that of one analysis multiplied by `n_samples`. Each draw
  is also searched for the complex with the highest $\varphi_s$, which takes most of the time
  in larger networks. `find_complexes=False` skips this search. `parallel=True` distributes
  the draws across multiple cores.
- **Data.** You need enough trials for every *state*, and the number of states
  doubles with each unit.
- **More than two states per unit.** Specify the number of states with `alphabet=`.
- **Reproducibility.** The seed is required and is saved with the result.
  `phi.to_pandas()` returns one row per draw. `phi.plot()` shows the distribution of
  $\varphi_s$ values and how often each set of units forms the complex.

## Where to go next

- {doc}`dynamics` simulates networks and analyzes recorded trajectories.
- {doc}`landscape` measures how sensitive $\varphi_s$ is to a known network's
  parameters.
- {doc}`save-load` stores a posterior or its draws.
