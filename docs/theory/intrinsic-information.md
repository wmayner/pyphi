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

# Intrinsic information

Take a single unit that always copies its own state. From outside, you can set it to
each of its states and see that it copies them, so it has cause-effect power for *you*.
But for the unit itself, in its current state, there is only one possible next state.
Nothing is selected, because there are no alternatives.

To have cause-effect power *intrinsically*, a system must do two things: provide
itself with alternatives, and specify one of them. Its **intrinsic information**,
$\mathit{ii}(s)$, measures whether it does both. The equation numbers on this page are
those of [Mayner, Marshall & Tononi (2026)](https://doi.org/10.3390/e28040410).

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
sia = pyphi.analyze(substrate, (0, 1, 1), subset=("A", "B")).sia
```

`sia` stands for *system irreducibility analysis*. It holds the results discussed on this
page and the {doc}`next <system-integration>`.

## Specification: the state that the system picks out

The current state $s$ of a system makes some of its own past and next states more likely
than they would be by chance. How strongly it picks out one of them, $\bar{s}$, is its
**intrinsic specification**. For a next state, it is (Eq. 7)

$$
i^{\,e}_{\mathrm{spec}}(s, \bar{s}) =
\underbrace{p(\bar{s} \mid s)}_{\text{selectivity}} \;
\underbrace{\log_2 \frac{p(\bar{s} \mid s)}{p(\bar{s})}}_{\text{informativeness}} .
$$

The probability *by chance*, $p(\bar{s})$, is the average of $p(\bar{s} \mid s)$ over all
states $s$ that the system could be in, each counted equally (Eq. 8). The specification is
large when the current state makes $\bar{s}$ both likely and much more likely than that.

For a past state, it is (Eqs. 9–11)

$$
i^{\,c}_{\mathrm{spec}}(s, \bar{s}) =
p(\bar{s} \mid s) \; \log_2 \frac{p(s \mid \bar{s})}{p(s)} .
$$

The logarithm compares how likely the *current* state is after $\bar{s}$ with its average
over all past states. $p(\bar{s} \mid s)$ is the probability that $\bar{s}$ came before the
current state. It follows from Bayes' rule, with all past states equally likely
beforehand.

The information postulate requires cause-effect power to be *specific*. So in each
direction, the system specifies one state: the one with the largest intrinsic
specification (Eq. 12).

```{code-cell} python
sia.system_state
```

In both directions, the pair specifies the state where A is ON and B is OFF.

## Differentiation: the alternatives

A system has alternatives if the state $s'$ that it specifies is not the only possible one.
Its **intrinsic differentiation** measures how far the state is from being certain (Eqs. 4
and 6):

$$ i_{\mathrm{diff}}(s) = -\log_2 p(s' \mid s) . $$

There is one value for the cause and one for the effect. Each is zero when the state is
certain, and grows as other states become more likely.

## Intrinsic information

The two work against each other. A deterministic system specifies its next state
completely but has no alternatives. A random system has every alternative but
specifies none. A system needs both, in both directions, so its intrinsic information is
the smallest of the four values (Eq. 13):

$$
\mathit{ii}(s) = \min\left\{
i^{\,c}_{\mathrm{diff}}(s),\; i^{\,c}_{\mathrm{spec}}(s),\;
i^{\,e}_{\mathrm{diff}}(s),\; i^{\,e}_{\mathrm{spec}}(s)
\right\}.
$$

```{code-cell} python
for direction, specification in sia.intrinsic_specification.items():
    differentiation = sia.intrinsic_differentiation[direction]
    print(
        direction,
        "specification", round(float(specification), 2),
        "differentiation", round(float(differentiation), 2),
    )
print("ii(s) =", round(float(sia.intrinsic_information), 2))
```

The effect differentiation is the smallest. Given their current state, A and B will almost
certainly be in the specified state next, so they have hardly any alternative to it.

These values are in *ibits*, like every $\varphi$ in IIT 4.0. An ibit is a bit weighted by
a probability.

:::{note}
In the 2023 paper, "intrinsic information" refers to what is now called intrinsic
specification. The 2026 paper renamed it when it added differentiation.
:::

(deterministic-systems)=
## Deterministic networks

In a deterministic network, the current state leaves only one possible next state. The
effect differentiation is zero, and therefore so is $\mathit{ii}(s)$, for every state and
every set of units. System integrated information cannot be higher than $\mathit{ii}(s)$
({doc}`system-integration`), so it is zero as well. Three XOR gates show it:

```{code-cell} python
xor = pyphi.analyze(pyphi.examples.xor_substrate(), (0, 0, 0))
{
    "φ_c": float(xor.sia.cause.phi),
    "φ_e": float(xor.sia.effect.phi),
    "ii(s)": float(xor.sia.intrinsic_information),
    "φₛ": float(xor.phi),
}
```

The network cannot be cut without a loss, because $\varphi_c$ and $\varphi_e$ are positive.
But it has no alternatives. Many classic examples in the literature are deterministic, and
their published $\varphi_s$ is positive only because it was computed before this
requirement was added.

**You can still study the structure of such a network.** The requirement applies only to
$\varphi_s$. Distinctions, relations, and $\Phi$ are computed in the same way as for any
other system, and can be compared between networks:

```{code-cell} python
print(len(xor.distinctions), "distinctions")
print(xor.relations.num_relations(), "relations")
print("Φ =", float(xor.big_phi))
```

A system with $\varphi_s = 0$ is not a complex, however. In IIT's terms, this structure
does not belong to anything that exists as a whole.

**To obtain a positive $\varphi_s$**, the unit transitions must be indeterministic. If those
of the real system are, incorporate this into the model. IIT regards such indeterminism as a
property of the system itself, rather than something added to it. {doc}`../howto/build-substrate`
shows units with a parameter for it, and {doc}`../howto/landscape` shows how $\varphi_s$
changes with the parameter.

A network that is *nearly* deterministic can also have more alternatives at a
{doc}`coarser grain <macro-units>`, where several states of small units count as one
state of a larger unit. This does not help if the network is strictly deterministic: a
group counts as a unit only if its own $\varphi_s$ is positive.

To compute $\varphi_s$ without the requirement, as published in 2023, use
`formalism="IIT_4_0_2023"`. See {doc}`../howto/earlier-versions`.
