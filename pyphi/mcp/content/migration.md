# Code for an earlier version of PyPhi

PyPhi 2.0 has new names for most of its functions and objects, and the old ones are gone. Old code
stops with an error until it is changed. The error usually gives the new name. This page is about
what the errors don't say.

All changes, with tables of the old and new names, are on two pages of the documentation:

- For code written for PyPhi 1.x or for the development branch of IIT 4.0:
  https://pyphi.readthedocs.io/en/latest/_sources/migration/migration-2.0.md.txt
- For code written for a release candidate of 2.0:
  https://pyphi.readthedocs.io/en/latest/_sources/migration/from-release-candidates.md.txt.
  Read this page before you port such code. Some calls give other results without an error.

## Port an analysis

In PyPhi 1.x:

```python
import pyphi

network = pyphi.Network(tpm, cm)
subsystem = pyphi.Subsystem(network, state, nodes)
phi = pyphi.compute.phi(subsystem)
ces = pyphi.compute.ces(subsystem)
```

The same analysis in 2.0:

```python
import pyphi

substrate = pyphi.Substrate(tpm, cm=cm)
analysis = pyphi.analyze(substrate, state, subset=nodes, formalism="IIT_3_0")

phi = analysis.phi                  # IIT 3.0 Φ for the selected units
concepts = analysis.ces.distinctions
```

Keep both `subset=` and `formalism=`. Without `subset`, PyPhi analyzes the whole network. Without
`formalism`, it computes IIT 4.0, and `analysis.phi` is then φₛ, a different quantity from the Φ of
IIT 3.0. IIT 3.0 needs the `emd` extra.

A *network* is now a *substrate*, a *subsystem* a *system*, a *node* a *unit*, a *cut* a
*partition*, and a *concept* a *distinction*. If a name is imported from a module, as in
`from pyphi.convert import b2l`, the error doesn't give the new one. `pyphi.convert.b2l` does.

## What changes without an error

- **The version of IIT.** PyPhi 1.x computed IIT 3.0. PyPhi 2.0 computes IIT 4.0 unless you ask for
  `formalism="IIT_3_0"`. Networks without noise, such as most of the classic examples, then have
  φₛ = 0 (`get_iit_reference("gotchas")`).
- **Most methods of a system have no `formalism=`.** `system.find_mip`, `system.distinction` and
  others follow the settings, and compute IIT 4.0 even if every call of `analyze` asks for IIT 3.0.
  If a script uses such methods, choose the version at its start:

  ```python
  for name, value in pyphi.iit3.items():
      setattr(pyphi.config, name, value)
  ```

- **`CauseEffectStructure` is a different object.** In 1.x it was the list of concepts, which is now
  `pyphi.models.Distinctions`. The new `pyphi.models.CauseEffectStructure` also has the relations
  and the analysis of the system. It was called `PhiStructure` on the development branch.
- **`complexes` gives a different set.** `pyphi.compute.complexes` returned every irreducible
  subsystem, including overlapping ones. This is now `substrate.irreducible_sias(state)`.
  `substrate.complexes(state)` returns only those that don't overlap, as `condensed` did.
- **Values of φ aren't rounded any more.** `==` compares them exactly, so two values can differ by a
  rounding error. Use `pyphi.numerics.eq(a, b)`. Values of IIT 3.0 from 1.x and 2.0 agree to about
  10⁻⁵, so allow for this when you compare a result with an old one.
- **Φ can differ under IIT 3.0 if purviews tie.** Both versions choose the largest of the purviews
  with the same φ. But the earth mover's distance of 1.x had small errors, so it missed many ties.
  If a concept has a larger purview in 2.0, this is the reason.
- **Actual causation gives other results.** 1.x also tried partitions that leave an occurrence whole
  and only cut off a part of its purview. 2.0 excludes them, as Albantakis et al. (2019) do, so α is
  often higher. If a purview has the same α as a part of it, 2.0 reports the part.
- **The measures `"PSQ2"` and `"MP2Q"` give values 1.44 times as large,** because their logarithm
  now has base 2.
- **Matrices in big-endian order.** The functions of 1.x that converted a state-by-state matrix
  changed only the order of its rows, and gave the matrix of another network. 2.0 also changes the
  columns. Compute results again that depend on such a conversion.
- **Macro systems.** PyPhi 1.x partitioned the micro units, even those within one macro unit.
  `pyphi.macro` partitions the macro units, and computes their φ only under IIT 4.0. So results of
  1.x can't be reproduced. Compute them again.
- **Three example networks have changed:** `iit3_2014_fig5b_substrate()`, which was `fig5b()`,
  `propagation_delay_substrate()` and `residue_substrate()`. Results for them can differ.

Results that 1.x or a release candidate saved can't be loaded. Compute them again.

When you have ported some code, tell the user which of its results can change, and why.
