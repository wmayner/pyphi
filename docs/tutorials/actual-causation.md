---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Actual causation: what caused what

{download}`Download this page as a Jupyter notebook <actual-causation.ipynb>`
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/tutorials/actual-causation.ipynb)

A network was in one state, and a moment later in the next. Which part of the first state
caused which part of the second? The two states alone cannot determine this, because the same
transition can have different causes in different networks.

*Actual causation* answers the question from the network's transition probabilities, and
measures how strong each cause and each effect was. The method was developed by Albantakis
et al. (2019) from the principles of IIT, but you don't need the rest of the theory, or the
other tutorials, to use it. It works for any network whose transition probabilities you know.
For example, it can identify which units of a simulated agent caused its last movement. This
page applies it to the paper's four logic gates, and then to a network with feedback.

```{code-cell} python
:tags: [remove-cell, skip-execution]

import sys
from importlib.util import find_spec

if sys.version_info < (3, 13):
    raise RuntimeError("Select a Python 3.13 or newer kernel before running this notebook.")

if find_spec("pyphi") is None:
    %pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@main"

import pyphi

if not hasattr(pyphi, "Unit"):
    raise RuntimeError("This notebook needs the PyPhi 2.0 preview. Use a fresh kernel with the installation above.")
```

## The same states, different causes

Two inputs, A and B, are ON. A moment later, a gate that reads both of them turns ON. What
caused it to be ON? Here are four gates to compare:

```{code-cell} python
import numpy as np
import pyphi
from pyphi import actual

pyphi.config.progress_bars = False


def probability_on(state):
    a, b, *_ = state
    return [
        0.5,  # A has no inputs
        0.5,  # B has no inputs
        a or b,  # OR
        a and b,  # AND
        a == b,  # XNOR
        b or not a,  # IMPLY
    ]


gates = ("OR", "AND", "XNOR", "IMPLY")
p_on = np.array([probability_on(state) for state in pyphi.utils.all_states(6)])
substrate = pyphi.Substrate(p_on, unit_labels=("A", "B", *gates))
```

A {class}`~pyphi.actual.Transition` specifies what happened and which units to analyze.
It takes the state of the network before and after, the units to consider as causes, and
the units to consider as effects. {func}`~pyphi.actual.account` then finds the causes and
the effects:

```{code-cell} python
before = (1, 1, 0, 0, 0, 0)  # A and B are ON, and the gates are still OFF
after = (1, 1, 1, 1, 1, 1)  # now the gates are ON too
inputs = ("A", "B")

transitions = {
    gate: actual.Transition(substrate, before, after, inputs, (gate,))
    for gate in gates
}
accounts = {gate: actual.account(transitions[gate]) for gate in gates}
```

```{code-cell} python
---
mystnb:
  image:
    alt: 'Four gates that read A and B, with the cause of each gate being ON. OR:
      A or B, 0.415 bits. AND: A and B together, 2 bits. XNOR: A and B together, 1
      bit. IMPLY: B, 0.415 bits.'
tags: [remove-input]
---
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

GREY, CAUSE = "#80858c", "#D55C00"
place = {"A": (-0.62, 0.7), "B": (0.62, 0.7)}

fig, axes = plt.subplots(1, 4, figsize=(7.5, 2.5))
for ax, gate in zip(axes, gates):
    link = accounts[gate][pyphi.Direction.CAUSE, gate]
    candidates = ["".join("AB"[i] for i in units) for units in link.extended_purview]
    pair = candidates == ["AB"]
    for unit, (x, y) in place.items():
        is_cause = any(unit in candidate for candidate in candidates)
        color = CAUSE if is_cause else GREY
        ax.plot(x, y, "o", ms=23, color=color)
        ax.text(x, y - 0.01, unit, color="white", ha="center", va="center_baseline")
        if pair:
            continue
        ax.add_patch(FancyArrowPatch(
            (x, y), (0, -0.7), shrinkA=14, shrinkB=15, mutation_scale=12, color=color,
            arrowstyle="-|>" if is_cause else "-", lw=2 if is_cause else 0.8,
            linestyle=(0, (3, 1.5)) if len(candidates) > 1 else "-",
        ))
    if pair:
        ax.add_patch(FancyBboxPatch(
            (-0.8, 0.52), 1.6, 0.36, boxstyle="round,pad=0.2", fill=False, color=CAUSE, lw=2
        ))
        ax.add_patch(FancyArrowPatch(
            (0, 0.32), (0, -0.7), shrinkA=1, shrinkB=12, mutation_scale=12, color=CAUSE,
            arrowstyle="-|>", lw=2,
        ))
    ax.text(0, -0.7, gate, color="white", ha="center", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=GREY, edgecolor="none"))
    ax.text(0, -1.3, " or ".join(" and ".join(units) for units in candidates),
            color=CAUSE, ha="center", va="center", weight="bold", fontsize=10)
    ax.text(0, -1.62, f"{link.alpha:.3g} bits".replace("1 bits", "1 bit"), color=GREY,
            ha="center", va="center", fontsize=9)
    ax.set(xlim=(-1.15, 1.15), ylim=(-1.8, 1.15), aspect="equal")
    ax.axis("off")
fig.tight_layout(w_pad=0.5)
plt.show()
```

The cause of each gate being ON is shown in orange, above its strength. ({ref}`A later section
<strength-of-a-link>` explains where the numbers come from.)

- **OR:** either input would have been enough, so the cause is A *or* B. Which of the two it
  was is undetermined, because nothing in the network favors one of them.
- **AND** needs both inputs. Its cause is the pair.
- **XNOR** is ON when its inputs agree. Knowing one input reveals nothing about whether they
  agree, so again only the pair is a cause.
- **IMPLY** is OFF only if A is ON and B is OFF. Here B is the cause. That A was ON made it
  *less* likely that the gate would be ON, and only what makes a state more likely counts as
  its cause. The paper retells a well-known story about this
  case: A is an assassin who poisons the king's tea, B is a bodyguard who adds an antidote,
  and the gate is the king's survival.

## Read an account

An account has all the causes and effects that were found. This is the account of the AND
gate:

```{code-cell} python
accounts["AND"]
```

Each row is a **causal link** between two sets of units in the states they were observed in:

- A `CAUSE` row looks back in time. The mechanism is what happened, and the purview is what
  caused it. The AND gate was ON because A and B were both ON.
- An `EFFECT` row looks forward. The mechanism is what happened first, and the purview is its
  effect. A, B, and the pair each had an effect on the gate.
- α is the strength of the link, in bits. Σα, above the table, is the sum over all links.

The two directions do not mirror each other. A had an effect on the gate, but it is not the
gate's cause. The reason is that whatever happened has at most one cause, the candidate with
the highest α, and at most one effect, chosen in the same way. For the gate, the pair is a
stronger candidate than A. If a set of units is only as strong as a smaller set inside it,
the smaller one counts. That is why the cause of the OR gate is not the pair.

An account is a sequence of links. You can also look up one link by its direction and its
mechanism:

```{code-cell} python
link = accounts["OR"][pyphi.Direction.CAUSE, "OR"]
link
```

`link.alpha` is the strength. If several candidates tie, `link.extended_purview` lists all of
them. `link.purview` holds only the first, which does not make it more of a cause than the
others. `to_pandas()` turns an account into a table.

(strength-of-a-link)=
## Where the numbers come from

The strength of a link compares probabilities. Take the effect of A on the AND gate. If
nothing is known about the inputs, the gate turns ON with probability 1/4. If A is known to
be ON, it turns ON with probability 1/2:

```{code-cell} python
transition = transitions["AND"]
EFFECT = pyphi.Direction.EFFECT

print(transition.unconstrained_probability(EFFECT, ("AND",)))
print(transition.probability(EFFECT, ("A",), ("AND",)))
```

That is twice as likely, or log₂ 2 = 1 bit. A and B together raise the probability from 1/4
to 1, which is log₂ 4 = 2 bits:

```{code-cell} python
print(transition.effect_ratio(("A",), ("AND",)))
print(transition.effect_ratio(("A", "B"), ("AND",)))
```

The logarithm of such a ratio is called the *pointwise mutual information*. In PyPhi's settings,
this measure is `PMI`, and it is the default.

The account gives this pair only 1 bit, because a set of units counts only for what it adds
to its parts. PyPhi divides the pair in every possible way and keeps the division that loses
the least, the **minimum information partition**. Here it disconnects one of the inputs from
the gate. The other still makes the gate as likely as 1/2, so the loss is log₂(1 ÷ 1/2) = 1
bit. This loss is α:

```{code-cell} python
transition.find_mip(EFFECT, ("A", "B"), ("AND",))
```

`A/AND × B/∅ × ∅/∅` is the division: A stays connected to AND, and B is connected to nothing
(∅). The last part is empty.

Causes are measured in the same way, backward in time. Given that the AND gate is ON, both
inputs were ON with probability 1, and without knowing about the gate the probability is
1/4. That makes 2 bits, and all of them count. Only the gate is divided, not the inputs, because
the question is what the *gate* specifies about its past, and a single unit can only be cut off
completely.

For the other gates, count the input states that turn them ON:

- **XNOR:** two of the four do, and in one of these two both inputs are ON. So if the gate is ON,
  both were ON with probability 1/2 instead of 1/4, which makes 1 bit.
- **OR:** three of the four do, and A is ON in two of these three. So if the gate is ON, A was ON
  with probability 2/3 instead of 1/2, which makes log₂(2/3 ÷ 1/2) = 0.415 bits. The same is true
  of B, and of B in the IMPLY gate.

"Nothing is known" means that every state of the inputs is equally likely. The probabilities
describe what would happen if you set the inputs yourself, not how often they are ON in
practice. The values of 0.5 for A and B in the network above therefore have no effect here.

If you know IIT's φ, don't confuse it with α. Both measure what is lost by a division, but φ
is also weighted by a probability, so its unit is the *ibit* and not the bit. And $\varphi_s$
requires that a system have alternatives, which makes it {ref}`zero <no-noise>` in any network
without noise. α has no such requirement, so these four gates can have causes even though
nothing about them is random.

## A network with feedback

The paper's main example has only two units, an OR gate and an AND gate. Each of them reads
both gates, so it also reads itself. OR is ON and AND is OFF, and the network stays in that
state. Both units can be causes and effects:

```{code-cell} python
substrate = pyphi.examples.actual_causation_substrate()
units = ("OR", "AND")
state = (1, 0)

transition = actual.Transition(substrate, state, state, units, units)
account = actual.account(transition)
account
```

These are the five links of the paper's Figure 6. The state of each gate caused its own next
state, with 0.415 bits. The third cause belongs to the *pair* of gates. It arises because
the two gates together constrain the previous state more strongly than they do separately:

- If OR is ON, it was ON before with probability 2/3. If AND is OFF, it was OFF before with
  probability 2/3. Separately, they give the observed state a probability of 4/9.
- If OR is ON *and* AND is OFF, then exactly one of the gates was ON before. Two states fit,
  so the observed one has a probability of 1/2.

The pair's own contribution is log₂(1/2 ÷ 4/9) = 0.17 bits. In the forward direction the pair
adds nothing. OR stays ON because it was ON, and AND stays OFF because it was OFF, so each
gate's effect can be explained without the other.

## Is it one transition or several?

Could you describe what happened as two separate transitions, one for each gate? The *system
irreducibility analysis*, {func}`~pyphi.actual.sia`, answers this. It divides the network in
every possible way, and adds up what is left of the links. The smallest loss of the total
strength Σα is the **irreducibility** of the transition, $\mathcal{A}$. In the code, it is called
`alpha` too:

```{code-cell} python
round(actual.sia(transition).alpha, 3)
```

So it is one transition. The division that loses the least cuts the connections between the two
gates, and it still loses 0.17 bits, the pair's cause. If $\mathcal{A}$ were 0, nothing would be
lost by the separate descriptions. Among the four gates from above, there is a case in which it
*is* 0:

```{code-cell} python
{gate: round(actual.sia(transitions[gate]).alpha, 3) for gate in gates}
```

IMPLY was ON because of B alone. A was not its cause and had no effect on it, so A can be left
out of the description. In the other three, both inputs matter.

## Which units belong together?

In a larger network, you may not know which units to look at together.
{func}`~pyphi.actual.nexus` computes $\mathcal{A}$ for every choice of causes and effects. It
returns those for which $\mathcal{A}$ is nonzero, highest first:

```{code-cell} python
labels = substrate.unit_labels
for candidate in actual.nexus(substrate, state, state):
    causes = labels.coerce_to_labels(candidate.cause_indices)
    effects = labels.coerce_to_labels(candidate.effect_indices)
    print(causes, "→", effects, round(candidate.alpha, 3))
```

Each gate on its own has an $\mathcal{A}$ of 2 bits, 1 for its cause and 1 for its effect. That is
more than the two have together. It is also more than the 0.415 bits that each gate's own state
had in the account above, because this is a different question. A unit that is not among the
causes is held fixed in its observed state. With AND held OFF, the OR gate simply copies its own
state. In the account of both gates, AND could also have been ON, so OR's own state constrains
the transition less.

Neither answer is wrong. For what happened in the whole network, report the account of both gates.
For one gate, given what the other one did, report its own. Always report which units you
included, because the strengths depend on this choice.

The transition with the highest $\mathcal{A}$ is called the *causal nexus*. Here two of them tie.
{func}`~pyphi.actual.causal_nexus` returns one, and lists both in `nexus_ties`.

## Analyze a transition of your own

- Give the state of the **whole network** at both times, even if you ask about only a few
  units.
- Choose the causes with care, because the choice can change the strength of every link. For a
  unit among the causes, α takes into account that it could have been in another state. A unit
  that you leave out is held in the state that it was in. So include every unit whose
  alternatives matter, and leave out only what your question takes for granted, such as an
  input that stayed ON during the whole experiment.
- The transition must be possible. If the network cannot transition from the first state to
  the second, creating the transition raises {class}`~pyphi.exceptions.TransitionUnreachableError`.
- The time grows quickly with the number of causes and effects. If all units are both, an
  account takes about half a minute for five units and a quarter of an hour for six (see
  {doc}`../theory/computational-complexity`). To shorten it, specify which links you need:

```{code-cell} python
actual.account(transition, mechanisms=[("OR", "AND")])
```

`mechanisms` specifies which units' causes and effects to compute, and `purviews` restricts
which candidate causes and effects to consider. Both take a list, in which a label stands for
one unit and a tuple for a set of units.

## Next steps

- {doc}`causal-reductionism` examines whether the causes of single neurons tell the whole
  story in the brain of a simulated frog.
- {doc}`../howto/build-substrate` describes how to turn your own model into a substrate.
- {mod}`pyphi.examples` has two more networks from the paper: a disjunction of conjunctions
  (`disjunction_conjunction_substrate`) and an election with three candidates
  (`ac_2019_three_candidate_election_substrate`).
- {mod}`pyphi.actual` documents all the functions.

## Reference

Albantakis L, Marshall W, Hoel E, Tononi G (2019). What caused what? A quantitative account
of actual causation using dynamical causal networks. *Entropy*, 21 (5), 459.
<https://doi.org/10.3390/e21050459>. The four gates are in Figure 7, and the network with
feedback is in Figures 1, 5, 6, and A1.
