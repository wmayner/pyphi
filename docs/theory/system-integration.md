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

# System integrated information

Given a substrate and a candidate system, IIT asks whether that system exists as
*one* thing — irreducibly, from its own intrinsic perspective — and how much.
The answer is the **system integrated information** $\varphi_s$. This page covers
the three postulates that produce it: *information*, *integration*, and
*exclusion*.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(substrate, (0, 1, 1), subset=(0, 1))
```

## Information: the maximal cause–effect state

By the **information** postulate, a system must be *specific*: in its current
state it selects a particular cause–effect state — the past it constrains and the
future it points to. Among the candidates, IIT selects the one with maximal
**intrinsic specification** $i_{\mathrm{spec}}$ (Mayner, Marshall & Tononi,
2026, Eq. 12). Intrinsic specification is the product of two competing
quantities (Eqs. 7 and 9): *informativeness*, how much the state deviates from
chance, and *selectivity*, how concentrated that cause–effect power is on a
specific state. The state it selects is what the system's cause–effect power is
*about*.

## Integration: irreducibility over the minimum partition

By the **integration** postulate, having cause–effect power and selecting a state
is not enough: the system must specify its cause–effect state *irreducibly*,
as one set of units rather than as independent parts. Irreducibility is tested by
**partitioning** the system and measuring how much the partition reduces the
system's cause–effect power over its specified state. The reduction is evaluated over the partition that makes
the *least* difference — the **minimum partition** (MIP) — so that the
result reflects the system's weakest link (Albantakis et al., 2023).

Integrated information is computed separately on the cause side and the effect
side, $\varphi_c$ and $\varphi_e$, and a system is only as integrated as its
weaker direction. A system must also provide itself with alternatives and
specify one of them. Its *intrinsic information* $\mathit{ii}(s)$ measures
both: in each direction it is the smaller of the intrinsic differentiation and
the intrinsic specification, and $\mathit{ii}(s)$ is the smaller of the two
directions (Mayner, Marshall & Tononi, 2026, Eq. 13). The system integrated
information is the smallest of the three terms (Eq. 23):

$$ \varphi_s = \min(\varphi_c, \varphi_e, \mathit{ii}(s)). $$

```{code-cell} python
(analysis.sia.cause.phi, analysis.sia.effect.phi, analysis.phi)
```

For the worked example, $\varphi_c \approx 0.245$ and $\varphi_e \approx
0.172$ reproduce the paper's Fig 1D split ($\varphi_c = 0.24$, $\varphi_e =
0.17$). The intrinsic information is smaller than both, so
$\varphi_s \approx 0.04$, the value printed above. The partition
responsible — the MIP — is stored on the analysis:

```{code-cell} python
analysis.sia.partition
```

`analysis.phi` is $\varphi_s$; `analysis.sia` is the full **system irreducibility
analysis** that produced it, including the MIP, the cause and effect sides, and
`analysis.sia.normalized_phi`, which is $\varphi_s$ divided by the
{ref}`capacity of the winning cut <partition-capacity>`. Candidate systems
are compared on $\varphi_s$ itself.

The intrinsic-information requirement — a system must both furnish itself
alternatives and specify one state — and its consequences (deterministic
systems have $\varphi_s = 0$) have {doc}`their own page <intrinsic-information>`.

## Selection margins

The definitions above make two kinds of discrete choice. The specified
cause and effect states are chosen by *maximizing* intrinsic specification
over candidate states — the principle of maximal existence (Mayner, Marshall
& Tononi, 2026, Eq. 12). The MIP minimizes the integration lost relative to the
capacity of the cut.

(partition-capacity)=
### How the cut is normalized

For a partition $\theta$, sum over the possible directed connections it
severs, including connections absent from the substrate. A source unit
$i$ with $k_i$ possible states contributes $\log_2 k_i$ bits per link.

$$
K(\theta) = \sum_{i \to j\,\text{cut by } \theta} \log_2 k_i.
$$

For each nonempty cut, divide the smaller of the two integration losses
by this capacity. The MIP minimizes the resulting score.

$$
\text{score}(\theta) =
\frac{\min(\varphi_c(\theta), \varphi_e(\theta))}{K(\theta)}.
$$

With binary units, $K$ is just the number of cut links. The same weighting
applies to mechanism partitions. Count the earlier unit on each link,
which belongs to the mechanism for an effect and to the purview for a cause.

For example, let A retain one of three states and let B turn on exactly
when A was in state 0. Cutting A → B removes $\log_2 3$ bits of effect
information in this state. The normalized value is 1.

```{code-cell} python
import numpy as np

a = np.zeros((3, 2, 3))
b = np.zeros((3, 2, 2))
for i, j in np.ndindex(3, 2):
    a[i, j, i] = 1.0
    b[i, j, int(i == 0)] = 1.0

sub = pyphi.Substrate(marginals=[a, b])
mixed = pyphi.System(sub, (0, 1))
mip = mixed.find_mip(
    pyphi.Direction.EFFECT, (0,), (1,)
)
assert np.isclose(mip.phi, np.log2(3))
assert np.isclose(mip.normalized_phi, 1)
float(mip.phi), float(mip.normalized_phi)
```

The intrinsic-information requirement applies **after** the system partition
is selected (Mayner, Marshall & Tononi, 2026, Eq. 21[^eq21] and Eqs. 22–23).
At the winning partition, PyPhi reports the unnormalized
$\varphi_s = \min(\varphi_c, \varphi_e, \mathit{ii}(s))$.
Its normalized value can therefore be smaller than the selection score.

### Reading a margin

Each such choice has a **margin**: the gap between the winner and the best
competitor, in the units of the comparison. PyPhi reports these on the
analysis — `partition_margin` (in normalized $\varphi$), the per-direction
specified-state margins (in intrinsic specification), and {attr}`~pyphi.formalism.iit4.SystemIrreducibilityAnalysis.tied_selections`
listing any selection whose margin is within the configured numerical
precision of zero.

```{code-cell} python
(
    float(analysis.sia.partition_margin),
    {str(d): float(m) for d, m in analysis.sia.state_margins.items()},
    analysis.sia.tied_selections,
)
```

Margins are the theory's own form of sensitivity analysis. Because the
selections implement the principles of maximal and minimal existence, a
substrate near a selection boundary is near a point where *what exists* —
which state it specifies, which partition is minimal — changes discretely,
even though the substrate's own parameters vary continuously. A small
margin means the substrate is close to such a boundary, which no derivative
of $\varphi_s$ reveals. A margin within the configured precision can
flag sensitivity even when an exact search distinguishes the cuts. See {doc}`Control tie-breaking </howto/tie-breaking>` for reading and
acting on margins, and
{doc}`Explore substrate parameter landscapes </howto/landscape>` for
converting them into distances in parameter space.

## Exclusion: the complex

Many overlapping subsets of a substrate may each have positive $\varphi_s$. The
**exclusion** postulate requires a *definite* subject: exactly one set of units
counts. IIT resolves this recursively (Albantakis et al., 2023; Marshall et al.,
2023). Accept the candidate with the highest $\varphi_s$ as a **complex**, exclude
every candidate that overlaps it, and repeat on the candidates that remain.
A candidate that an accepted complex has excluded takes no further part: it
cannot exclude anything else, so a complex can overlap a candidate with higher
$\varphi_s$ when that candidate was excluded by another complex.
{meth}`~pyphi.substrate.Substrate.complexes` runs this competition over the
whole substrate:

```{code-cell} python
for complex_ in substrate.complexes((0, 1, 1)):
    print(complex_.unit_indices, round(float(complex_.phi), 4))
```

Two non-overlapping complexes remain: the single unit $\{C\}$ and the pair
$\{A, B\}$ — the complex featured in the paper. With a complex fixed, the final
postulate — *composition* — unfolds its internal structure: the
[distinctions and relations](distinctions-and-relations.md) it specifies.

[^eq21]: The published article (*Entropy* 28(4): 410; PMC13114617) prints
    Eq. 21 with $\operatorname{argmax}$. This is a typographical error. The
    sentence that introduces the equation defines the minimum partition as the
    one that *minimizes* the normalized integrated information, following the
    principle of minimal existence, so the operator should read
    $\operatorname{argmin}$. PyPhi takes the minimum.
