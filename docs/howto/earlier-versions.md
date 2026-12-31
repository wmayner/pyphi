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

# Reproduce results from earlier versions of IIT

Many published values were computed with IIT 3.0 (2014), or with IIT 4.0 as it was first
published (2023). PyPhi can compute both, although it uses the current version, from 2026,
unless you choose another. {doc}`/reference/papers` lists the papers cited here and says which
version their values need.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
```

## Choose a version

Give the version to {func}`pyphi.analyze`. IIT 3.0 needs the `emd` extra
({doc}`/getting-started/index`).

```{code-cell} python
substrate = pyphi.examples.xor_substrate()
state = (0, 0, 0)

for version in ("IIT_3_0", "IIT_4_0_2023", "IIT_4_0_2026"):
    analysis = pyphi.analyze(substrate, state, formalism=version)
    print(version, round(analysis.phi, 4))
```

For several calculations, use a preset, which contains all the settings of a version. It also
applies to functions and methods that have no `formalism=`, such as `system.distinction`,
`system.cause_repertoire` and `system.find_mip`. Use it for `analysis.system`, too: a system
doesn't remember the version of the analysis that it comes from.

```{code-cell} python
with pyphi.config.override(**pyphi.iit3):
    complexes = substrate.complexes(state)
```

To use one version for a whole script, apply its preset at the start:

```python
for name, value in pyphi.iit3.items():
    setattr(pyphi.config, name, value)
```

An analysis records its version in `analysis.formalism`. For a complex, it is in
`complexes[0].sia.config.formalism.iit.version`.

:::{dropdown} Use one version for a whole project
Put these lines in a file called `pyphi_config.yml`, in the folder where you start Python:

```yaml
formalism:
  iit:
    version: IIT_4_0_2023
    system_phi_measure: GENERALIZED_INTRINSIC_DIFFERENCE
```

IIT 3.0 has many more settings of its own. Copy them from
[`pyphi_config_3.0.yml`](https://github.com/wmayner/pyphi/blob/main/pyphi_config_3.0.yml).
:::

## What the versions compute

| | IIT 3.0 | IIT 4.0 (2023) | IIT 4.0 (2026) |
| --- | --- | --- | --- |
| Preset | `pyphi.iit3` | `pyphi.iit4_2023` | `pyphi.iit4_2026` |
| `analysis.phi` | Φ: how much the minimum partition changes the set of concepts | $\varphi_s$: the smaller of $\varphi_c$ and $\varphi_e$ | $\varphi_s$: the smallest of $\varphi_c$, $\varphi_e$ and ii(s) |
| `analysis.big_phi` | Not defined | Φ: the sum of φ over distinctions and relations | As in 2023 |
| Measure | Earth mover's distance | Intrinsic difference | Intrinsic difference |
| Relations | None | Yes | Yes |

A value of φₛ or Φ can be compared only with values from the same version.

### From IIT 4.0 (2023) to the current version

Only the definition of $\varphi_s$ changed. A system must now also have intrinsic information,
$\mathit{ii}(s)$, so $\varphi_s$ is never larger than it was in 2023 (Mayner et al. 2026):

$$
\varphi_s = \min(\varphi_c, \varphi_e, \mathit{ii}(s)).
$$

The largest change is in deterministic systems, such as the XOR network above. Their
$\mathit{ii}(s)$ is 0, and therefore $\varphi_s$ is 0 too. Other systems can also have less
intrinsic information than integration. An example is the system of A and B in Figure 1 of
the 2023 paper:

```{code-cell} python
fig1 = pyphi.examples.iit4_2023_fig1a_substrate()

for version in ("IIT_4_0_2023", "IIT_4_0_2026"):
    analysis = pyphi.analyze(
        fig1, (0, 1, 1), subset=("A", "B"), formalism=version
    )
    print(version, round(analysis.phi, 3), round(analysis.big_phi, 3))
```

Φ is the same in both versions, unless several specified states of the system are tied.
PyPhi then takes the state with the largest $\varphi_s$, which can be a different one in each
version, and the distinctions must agree with it.

One word has changed its meaning. What the 2023 paper calls *intrinsic information* is
*intrinsic specification* in PyPhi, and in the 2026 paper. {doc}`/theory/intrinsic-information`
explains the two.

### From IIT 3.0 to IIT 4.0

- **Φ is a different quantity.** In IIT 3.0, Φ says how irreducible the system is, which
  is what $\varphi_s$ says in IIT 4.0. PyPhi therefore gives it as `analysis.phi`.
- **Distinctions were called concepts.** You find them in `analysis.distinctions`. They don't
  have to agree with a cause and an effect state that the system specifies.
- **Units outside the system** keep their current state, also when PyPhi computes causes. This
  is the convention of PyPhi 1.x. Oizumi et al. (2014) used their actual past state, so
  their values can differ if a system is only a part of its network.

## Compare two versions on one system

{func}`pyphi.sweep` makes a table with one row for each version:

```{code-cell} python
result = pyphi.sweep(
    fig1,
    states=[(0, 1, 1)],
    subsets=[("A", "B"), ("A", "B", "C")],
    formalisms=["IIT_4_0_2023", "IIT_4_0_2026"],
)
result.df[["subset", "formalism", "phi"]].round(4)
```

The distinctions don't depend on the definition of $\varphi_s$, and they take most of the time.
To compare the structures of a larger system, compute them once and use them for both:

```{code-cell} python
system = pyphi.System(fig1, (0, 1, 1), subset=("A", "B"))
distinctions = system.distinctions(formalism="IIT_4_0_2023")

for version in ("IIT_4_0_2023", "IIT_4_0_2026"):
    structure = system.ces(formalism=version, distinctions=distinctions)
    print(version, round(structure.sia.phi, 3), round(structure.big_phi, 3))
```

## If a value doesn't match

Check these in order:

1. **The version.** Papers from before 2026 generally use the definition of $\varphi_s$ from
   2023, or IIT 3.0.
2. **The state and the matrix.** In PyPhi the first unit changes fastest from row to row
   ({ref}`little-endian-convention`).
3. **The system.** The value may belong to a complex, and not to the whole network.
4. **Units outside the system.** Marshall et al. (2023) treat them differently
   ({doc}`/reference/papers`).
5. **Ties.** For four structures in the 2023 paper, PyPhi chooses other tied states or
   purviews than the authors did ({ref}`published-values`). In IIT 3.0, Φ can depend on the
   order of the units. If purviews of the same size tie for the cause or effect of a mechanism,
   PyPhi takes the first one in this order, and Φ depends on the purviews of the concepts.
   `distinction.cause.purview_ties` lists the purviews that tie.

Compare numbers with `pyphi.numerics.eq(a, b)`, which allows for rounding errors. The values of
PyPhi 1.x for IIT 3.0 agree to about five decimal places, unless
{ref}`purviews tie <changed-without-error>`. Φ can then differ by several percent.

## Run the older software

A script for PyPhi 1.x doesn't run in PyPhi 2.0. {doc}`/migration/migration-2.0` shows how to
convert it. The old versions are still available, with their documentation:
[PyPhi 1.2.0](https://pyphi.readthedocs.io/en/1.2.0/) and
[PyPhi 0.8.1](https://wmayner.github.io/pyphi/0.8.1/).
