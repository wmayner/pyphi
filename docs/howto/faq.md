# Questions and answers

{doc}`/reference/errors` explains the error messages.

## About the results

(faq-my-network)=
### What can PyPhi tell me about my network?

Which of its units form one whole in a given state, and what each unit and each group within
that whole specifies about its past and next state. You can't read this from the connections
or from the activity:

- The three units in {doc}`../getting-started/index` are connected in a loop, but in the
  state analyzed there, they form two wholes rather than one.
- In {doc}`../tutorials/network-architectures`, six units form one whole. When one of their
  connections is strengthened far enough, they divide into two.
- Two networks can behave identically, yet only one of them forms a whole. Marshall et al.
  (2017) compared two models of the proteins that control cell division in yeast, which
  follow the same sequence of states. In the full model, eight of the nine proteins formed
  one whole in all of the states that were analyzed. In a model with only the connections
  required for that sequence, they never did. (The study used IIT 3.0. By the current
  definition, $\varphi_s$ is zero in both, because the models have no {ref}`noise <faq-noise>`.)

PyPhi doesn't determine what a network computes or how well. It can find all wholes only in a
small network of up to about twelve units. In a larger one, you can
{ref}`analyze a small part <faq-part>`.

### How do φₛ and Φ differ from transfer entropy or functional connectivity?

Those measures describe recorded activity: how much the past of one unit helps predict what
another does next, or how closely two signals covary, on average over the recording. IIT
addresses a different question, in three respects:

- **What the units can do, not what they did.** PyPhi starts from how the network responds to
  every state it can be placed in, whether or not that state ever occurs.
- **One state, not an average.** The result applies to the current state of the network.
- **Sets of units, not pairs.** $\varphi_s$ compares what a set of units specifies as a whole
  with what its parts specify when partitioned.

(faq-conscious)=
### Does a high φₛ or Φ mean that my network is conscious?

No. A network in PyPhi is a mathematical model. In IIT, only something physical can be
conscious, and the analysis applies to it only if the model describes how its physical units
causally affect one another, at the right grain. This also applies to simulations: a computer
that simulates a network has the causal structure of a computer, not that of the network
(Findlay et al. 2025).

Small models are useful for something else. They show what the theory implies about causal
structure and why (Albantakis 2025): for example, which kinds of connections unite many units
into one whole.

### How well established is IIT?

It is one of several scientific theories of consciousness, and researchers disagree about it. A
large experiment compared its predictions about the brain with those of another theory. The
results agreed with some predictions of each and challenged central claims of both (Cogitate
Consortium et al. 2025).

PyPhi doesn't test the theory. It computes what follows from its definitions for a given model,
and you can use it for that whether or not you accept them. The definition of $\varphi_s$ that
it uses is from 2026, by three of the authors of IIT 4.0 and PyPhi
([Mayner, Marshall & Tononi](https://doi.org/10.3390/e28040410)).

### What is the difference between φₛ and Φ?

$\varphi_s$, `analysis.phi`, measures how strong a candidate a set of units is for existing as
one whole. It is above zero only if the units specify more together than their parts do,
however you divide them, and if their state leaves them alternatives. Φ, `analysis.big_phi`,
is the size of the structure within the set: single units and groups of units have causes and
effects of their own, which overlap, and Φ sums the integrated information of them all.
{doc}`../getting-started/index` works out both for an example.

A set of units can have a high Φ and $\varphi_s = 0$. It then has extensive structure, but it
is not one whole.

When an article states that IIT measures consciousness with a number called Φ, it means the
second: the Φ of a complex corresponds to the quantity of its experience. IIT 3.0 had no
$\varphi_s$ and used Φ itself to determine which units form a complex.

### Why is φₛ zero?

`analysis.sia.explain()` reports the reason. Often some part of the system does not affect the
rest, or the system is deterministic and has only a single possible future. Under the current
version of IIT, both yield zero. {ref}`zero-system-phi` lists all the reasons.

### Can I compare φₛ or Φ between networks?

Yes, provided the version of IIT and the settings are the same, including between networks of
different sizes. In that case, however, part of the difference may come from the size. To
isolate the effect of the connections, keep the number of units the same.

No value of $\varphi_s$ or Φ is inherently high on its own. For $\varphi_s$, you can compare
your value with the maximum possible value for that number of units: 0.75 for two units and
1.21 for four ({ref}`upper-bounds`). For Φ, the only known upper bound is far above the values
that networks reach.

### Can a single unit be a complex?

Yes. It cannot be divided, so by definition it is one whole, and its $\varphi_s$ equals its
intrinsic information ([Mayner, Marshall & Tononi, 2026](https://doi.org/10.3390/e28040410),
Eq. 14). It requires a self-connection, because otherwise its state specifies nothing about its
own past or future. IIT calls such a unit a *monad* and ascribes to a physical one the simplest
possible experience ([IIT wiki](https://www.iit.wiki/glossary)).

If a single unit has the highest $\varphi_s$ in your network, no larger set that contains it is
a whole in this state. {doc}`../tutorials/network-architectures` shows how the connections
determine which units form one.

### Which version of IIT should I use?

For new work, use the current version, which is PyPhi's default: IIT 4.0 as updated in 2026.
State in your report which version you used. To compare your values with those of a paper, use
the version of the paper ({doc}`earlier-versions`). The 2023 and 2026 versions differ only in
how $\varphi_s$ is defined. The definitions of distinctions, relations, and Φ are the same.

### Why don't my numbers match a paper, or PyPhi 1.x?

The paper probably used an earlier version of IIT. The definition of $\varphi_s$ changed in
2026, and many papers use the one from 2023, for which you need
`formalism="IIT_4_0_2023"`. For PyPhi 1.x and papers on IIT 3.0, use
`formalism="IIT_3_0"`. {doc}`/reference/papers` compares PyPhi with published values.

If the version is right, check the state and the order of the rows in your matrix
({ref}`little-endian-convention`). {doc}`earlier-versions` lists what else can differ.

### What does "effectively tied" mean?

Two candidates tied up to rounding error: two partitions, states, or purviews, or two
overlapping systems. This is common in small, symmetric networks, and IIT specifies rules for
it ({doc}`../theory/ties`). φ is still well defined, but the partition, state, or purview that
PyPhi reports may be one of several tied candidates. {doc}`tie-breaking` shows how to check
whether a tie affects your result.

### Why did the same call give different results?

A setting was different. A `pyphi_config.yml` in the folder where you started Python changes
the defaults, and `pyphi.config` keeps what you set earlier in the session. Compare the
settings of the two results with `result.config.diff(other.config)`
({doc}`configure`).

## About the model

### What do ON, OFF, and one step mean for real neurons?

You decide, because they are part of your model. A neuron could be ON if it fires at least
once within 10 milliseconds, for example, and each step could then last 10 milliseconds. The
transition probabilities must correspond to such a step. If you have a simulation, initialize
it in each state, run it for one step many times, and count how often each unit is ON
({doc}`estimate-from-data`).

Three things are easy to overlook:

- A step has to be short enough that no unit influences another within it
  ({doc}`../theory/conditional-independence`).
- A neuron also has other variables, such as membrane voltage, that being ON or OFF does not
  fix. The probabilities depend on the values these variables take when a step begins, so state
  how you chose them.
- A unit has a self-connection if its next state depends on its own current state, for any
  reason. For a neuron, a refractory period is sufficient.

The results hold for this description only. With longer steps, or with groups of neurons as
units, $\varphi_s$ can be very different. According to IIT, a system exists at the *grain* (the
size of its units and the length of its steps) at which its $\varphi_s$ is highest
({doc}`../theory/macro-units`). {doc}`grain-search` compares grains for a small network.

(faq-part)=
### Can I analyze a part of a larger network?

Yes, with `subset=`. The cost depends on the number of units in the set that you analyze, and
the network around it can have a hundred if each has few inputs ({doc}`large-systems`). The
other units are then {term}`background units`, which influence the set from outside.

The result indicates how strong a candidate this set of units is and what structure it has.
It does not determine whether the set is a complex. For that, you would have to compare it with
every overlapping set, and a large network has too many.

### Which state should I analyze?

The one that the system is in. $\varphi_s$ and Φ belong to a system in a state, and a
different state gives different values. IIT 4.0 does not average over states. If your network
passes through many states, analyze each of them ({doc}`dynamics`), or every possible one
({doc}`sweep`), and report the distribution of values.

(faq-noise)=
### Can I add noise to a deterministic network?

Yes, but the noise is then part of the network that you measure. Under the current version
of IIT, $\varphi_s$ is zero without noise ({ref}`why <no-noise>`), and it does not vary
monotonically with the amount of noise. For the two units in {doc}`../getting-started/index`,
it is 0.03 with 1% noise, 0.30 with 10%, and zero with 50%. Choose the noise level to reflect
how reliable your units are, report how much you used, and vary it to check whether your
conclusions (such as which units form a complex) depend on it ({doc}`landscape`).

A model without any noise is often a simplification anyway, and IIT itself holds that the
smallest physical units cannot be fully deterministic
([S1 Text](https://doi.org/10.1371/journal.pcbi.1011465.s001) of the 2023 paper). Its measure
of $\varphi_s$ has taken this into account since 2026.

### Can I analyze an artificial neural network?

You can describe its units and weights as a network and compute $\varphi_s$ and Φ. The
result is about that abstract structure. According to IIT, this implies nothing about whether
the computer running the network is conscious, because the units exist only in software. Size
is the other limit: PyPhi can analyze systems of a few units exactly, not thousands
({doc}`large-systems`).

### Can I compute φ from brain recordings?

Not directly. PyPhi needs to know how each unit responds to every state of its inputs,
and recordings contain only what happened to occur. You can estimate a model of a few units
from them, with its uncertainty ({doc}`estimate-from-data`). It is a model of those few
signals, not of the brain.

The perturbational complexity index is a measure for the brain that was inspired by
IIT (Casali et al. 2013). It is not φ, and PyPhi does not compute it.

## About running PyPhi

### How large can my system be?

About 18 units for $\varphi_s$ and about 8 for the complete structure, to finish within a few
minutes on a single core. Finding all complexes is practical for networks of up to about 12
units. {doc}`estimate-cost` shows how to check before you start, and {doc}`large-systems`
covers options for larger networks.

### My analysis has been running for hours. What now?

Stop it, and estimate the cost with `pyphi.estimate_analysis`. PyPhi can't resume an
interrupted analysis. Then compute less (for example, only $\varphi_s$; {doc}`estimate-cost`),
use several cores ({doc}`parallel`), or run on a cluster ({doc}`campaigns`). For a long series
of analyses, turn on the disk cache, which keeps the finished results ({doc}`cache`).

### Can PyPhi use a GPU?

No. It runs on CPU cores.

### Do I need to know the theory?

You need its main ideas to interpret a result. {doc}`/getting-started/index` explains
them as they come up, {doc}`/theory/overview` summarizes them on one page, and the
[IIT wiki](https://www.iit.wiki) explains the theory in full. You can also ask questions in the
[discussions](https://github.com/wmayner/pyphi/discussions/categories/q-a) on GitHub.

## References

Albantakis, L. (2025). On the utility of toy models for theories of consciousness.
[arXiv:2508.00190](https://arxiv.org/abs/2508.00190)

Casali, A. G., et al. (2013). A theoretically based index of consciousness independent of
sensory processing and behavior. *Science Translational Medicine*, 5(198), 198ra105.
[doi:10.1126/scitranslmed.3006294](https://doi.org/10.1126/scitranslmed.3006294)

Cogitate Consortium, et al. (2025). Adversarial testing of global neuronal workspace and
integrated information theories of consciousness. *Nature*, 642, 133–142.
[doi:10.1038/s41586-025-08888-1](https://doi.org/10.1038/s41586-025-08888-1)

Findlay, G., et al. (2025). Dissociating artificial intelligence from artificial
consciousness. [arXiv:2412.04571](https://arxiv.org/abs/2412.04571)

Marshall, W., Kim, H., Walker, S. I., Tononi, G., & Albantakis, L. (2017). How causal analysis
can reveal autonomy in models of biological systems. *Philosophical Transactions of the Royal
Society A*, 375(2109), 20160358.
[doi:10.1098/rsta.2016.0358](https://doi.org/10.1098/rsta.2016.0358)
