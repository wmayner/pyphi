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
estimate the matrix and tell you how certain $\varphi_s$ is, given that data. This
page does both for a network whose true values are known, so that you can see
how well it works and where it fails.

## What the data has to be

IIT is defined on what a system does when it is *put* into each of its states.
How your data was produced therefore decides what it can support, and PyPhi asks
you to say which case you are in:

`regime="perturbational"`
: You set the state of the units on every trial and recorded the next state. If
  every state was tried, the matrix is identified, and estimating it is a matter
  of counting.

`regime="observational"`
: You recorded the network running by itself. The estimate is then only as good
  as the assumption that nothing outside the recording drives the units. States
  that never occurred are not merely uncertain: the data says nothing about them.

The estimate also takes for granted that you have the right units and the right
time step. {doc}`grain-search` is about that choice.

## Estimate the transition probabilities

Here the "experiment" puts the example network into each of its eight states
100 times and records what it does next:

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
trial and one column per unit. {ref}`Recordings <passive-recording>` are given in
another form.

The result is a *distribution* over transition matrices. Each probability has a
Beta posterior, starting from a weak (Jeffreys) prior. `posterior.sample(seed=0)`
draws one possible network from it, and "Coverage" says how many of the states
were observed at all.

## Carry the uncertainty through to φₛ

{func}`pyphi.phi_posterior` draws many networks from the posterior and computes
$\varphi_s$ for each. Here it is for the units A and B, whose true value is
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
95% quantile contained the true value 92 times. Two things can make an interval misleading:

- **Few trials.** The prior pulls every probability towards 1/2, which can make $\varphi_s$ too
  low or too high. With 20 trials per state, the median for unit C was usually about 0.14,
  and the true value is 0.21.
- **A result that isn't stable.** More data doesn't always help, as
  {ref}`shown below <posterior-stability>`.

To report whether the system is integrated, choose the smallest value you would
care about and ask how often it is exceeded:

```{code-cell} python
phi.p_above(0.01)
```

The threshold is up to you, because data cannot show that $\varphi_s$ is *exactly* zero.
If a connection is missing, for example, the estimate still contains a weak one, and
$\varphi_s$ is slightly above zero in many of the draws however much data there is.

```{warning}
Don't analyze `posterior.mean_substrate()` and report that $\varphi_s$. Averaging
treats your uncertainty about the network as if it were noise *in* the network,
and noise changes $\varphi_s$.
```

The draws also show which units form the complex with the highest $\varphi_s$, and how often:

```{code-cell} python
phi.complex_identity
```

(posterior-stability)=
## Check whether φₛ is stable

More data narrows the interval, but only if a small error in the matrix makes a
small difference to $\varphi_s$. That is not always so. Take all three units, with
ten times as many trials:

```{code-cell} python
large = pyphi.estimate_substrate(
    run_trials(per_state=1000, seed=0), regime="perturbational"
)
whole = pyphi.phi_posterior(large, state, n_samples=200, seed=1)

print("true φ_s:", round(pyphi.analyze(truth, state, compute="sia").phi, 3))
print("draws with φ_s = 0:", np.mean(whole.samples == 0))
```

The true value is 0.134, and yet most of the draws are exactly zero. The reason
is in the row "Smallest margin at mean" on the card, or in detail:

```{code-cell} python
whole.mean_margins
```

A system specifies the cause state and the effect state that score highest. In
this network the best two score almost the same, so errors of a few thousandths in the
probabilities are often enough to change which one is selected, and then $\varphi_s$ is
zero. In simulated experiments with 100,000 trials per state, the median draw was within 5%
of the true value in 15 of 20 cases. With a million trials, it was in all 20.

An exact tie in the real network is worse, because then no amount of data helps. If two
connections are equally strong, for example, two partitions can tie, and $\varphi_s$ can
have a different value at the tie than right next to it. An estimate is always next to it.

The margins tell you when you are in one of these situations. When one is small compared
with the spread of the draws, report the whole distribution and the margin rather
than a single value. {doc}`tie-breaking` has more on margins.

## Ask which connections are real

An estimated matrix is never exactly zero anywhere, so every unit appears to
depend on every other. {meth}`~pyphi.inference.SubstratePosterior.edge_probability`
gives the fraction of draws in which one unit changes another's probability of
being ON by more than a threshold you choose:

```{code-cell} python
import pandas as pd

edges = large.edge_probability(n_samples=500, seed=2, threshold=0.1)
pd.DataFrame(edges, index=truth.unit_labels, columns=truth.unit_labels).round(2)
```

Rows are inputs and columns are outputs. The two connections that the network
doesn't have, B to C and C to A, come out near zero.

(passive-recording)=
## Use a passive recording

Give the recording as one array of consecutive states:

```{code-cell} python
recording = truth.simulate(state, timesteps=200, seed=3)
observed = pyphi.estimate_substrate(recording, regime="observational")
observed.coverage.to_pandas()
```

If there are several recordings, or one with gaps, give a list with an array for each
uninterrupted part, such as `pyphi.estimate_substrate([first, second], ...)`. The parts
can have different lengths.

`observed.coverage.uncovered_states` lists the states that never occurred. Their
transition probabilities come entirely from the prior, and $\varphi_s$ depends on
them. In a network that visits only a few of its states, that part of the answer
is a guess, however long the recording is.

## Before you rely on it

- **Cost.** The time is that of one analysis multiplied by `n_samples`. Each draw
  also searches for the complex with the highest $\varphi_s$, which takes most of the time in
  larger networks. `screen_margin=` can skip that search when the answer is not
  in doubt. `parallel=True` spreads the draws over several cores.
- **Data.** You need enough trials for every *state*, and the number of states
  doubles with each unit.
- **More than two states per unit.** Give their number with `alphabet=`.
- **Reproducibility.** The seed is required, and saved with the result.
  `phi.to_pandas()` has one row per draw. `phi.plot()` shows how their values are
  distributed, and how often each set of units is the complex.

## Where to go next

- {doc}`dynamics` simulates networks and analyzes recorded trajectories.
- {doc}`landscape` measures how sensitive $\varphi_s$ is to a known network's
  parameters.
- {doc}`save-load` stores a posterior or its draws.
