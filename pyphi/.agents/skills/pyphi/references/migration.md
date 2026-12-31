# Porting code from earlier versions of PyPhi

PyPhi 2.0 renames most public functions and classes without retaining aliases. Legacy code raises
errors until updated, and those errors do not state the replacement names. This page covers the
most common replacements and behavioral changes that occur silently.

Complete migration tables appear in two documentation pages:

- Code written for PyPhi 1.x or the IIT 4.0 development branch:
  https://pyphi.readthedocs.io/en/latest/_sources/migration/migration-2.0.md.txt
- Code written for a 2.0 release candidate:
  https://pyphi.readthedocs.io/en/latest/_sources/migration/from-release-candidates.md.txt.
  Read this page before porting release-candidate code, as some calls silently return different
  results.

## Porting an analysis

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

Retain both `subset=` and `formalism=`. Without `subset`, PyPhi analyzes the entire network;
without `formalism`, it computes IIT 4.0, where `analysis.phi` is φₛ rather than IIT 3.0 Φ.
IIT 3.0 requires the `emd` extra.

A *network* is now a *substrate*, a *subsystem* a *system*, a *node* a *unit*, a *cut* a
*partition*, and a *concept* a *distinction*.

## Silent behavioral changes

- **Default IIT formalism.** PyPhi 1.x computed IIT 3.0; PyPhi 2.0 defaults to IIT 4.0 unless
  `formalism="IIT_3_0"` is specified. Deterministic networks (such as most classic examples)
  consequently have φₛ = 0 (`references/gotchas.md`).
- **Most system methods have no `formalism=` argument.** `system.find_mip`, `system.distinction`,
  and similar methods follow global settings and compute IIT 4.0 even when every `analyze` call
  specifies IIT 3.0. If a script calls these methods, configure the version at startup:

  ```python
  pyphi.config.update(pyphi.iit3)
  ```

- **`CauseEffectStructure` is a different class.** In 1.x it represented the list of concepts, now
  `pyphi.models.Distinctions`. The new `pyphi.models.CauseEffectStructure` also holds relations
  and the system irreducibility analysis (previously called `PhiStructure` on the development
  branch).
- **`complexes` returns a different set.** `pyphi.compute.complexes` returned every irreducible
  subsystem, including overlapping ones; this is now `substrate.irreducible_sias(state)`.
  `substrate.complexes(state)` returns only non-overlapping complexes, matching the former
  `condensed`.
- **φ values are no longer rounded.** Exact equality (`==`) can fail due to floating-point
  rounding differences; use `pyphi.numerics.eq(a, b)`. IIT 3.0 values from 1.x and 2.0 agree to
  roughly 10⁻⁵, so account for this tolerance when comparing against legacy outputs.
- **IIT 3.0 Φ can differ when purviews tie.** Both versions select the largest purview among tied
  candidates, but 1.x's earth mover's distance had small numerical inaccuracies that missed many
  ties. Larger concept purviews in 2.0 reflect this fix.
- **Actual causation produces different results.** PyPhi 1.x evaluated partitions that kept an
  occurrence intact while cutting off part of its purview; PyPhi 2.0 excludes these, matching
  Albantakis et al. (2019), which often increases α. When a purview ties in α with one of its
  subsets, 2.0 selects the subset.
- **`"PSQ2"` and `"MP2Q"` yield values 1.44 times larger,** because their logarithm now uses
  base 2.
- **Big-endian state-by-state matrices.** PyPhi 1.x conversion functions reordered only the rows,
  producing the TPM of a different network. PyPhi 2.0 reorders both rows and columns. Recompute
  any results that relied on such conversions.
- **Macro systems.** PyPhi 1.x partitioned micro units, including those internal to a single macro
  unit. `pyphi.macro` partitions macro units and computes φ only under IIT 4.0, so 1.x macro
  results cannot be reproduced and must be recomputed.
- **Three example networks have changed:** `iit3_2014_fig5b_substrate()` (formerly `fig5b()`),
  `propagation_delay_substrate()`, and `residue_substrate()`. Results for these substrates may
  differ.

Results saved by PyPhi 1.x or a 2.0 release candidate cannot be loaded and must be recomputed.

After porting legacy code, inform the user which results may change and why.
