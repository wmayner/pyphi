# Migration

PyPhi 2.0 is a rewrite around IIT 4.0. Most names have changed, and so has the
version of the theory that is computed by default, so code from PyPhi 1.x has
to be ported rather than only upgraded.

:::{div} pp-pages
{doc}`../whats-new-in-2.0`
: What you can do now that you could not do before. Start here if you want to
  know whether to move.

{doc}`migration-2.0`
: Port code from PyPhi 1.x or from the IIT 4.0 development branch, step by
  step, with tables of the names that changed.

{doc}`from-release-candidates`
: What changed between the 2.0 release candidates and the current version.
  Skip it unless you have used one.

{doc}`from-substrate-modeler`
: Replace the separate `substrate_modeler` package with
  `pyphi.substrate_generator`.
:::

If you don't need the new version, `pip install "pyphi<2"` keeps PyPhi 1.x,
which has [its own documentation](https://pyphi.readthedocs.io/en/1.2.0/).

```{toctree}
:hidden:
:maxdepth: 1

../whats-new-in-2.0
migration-2.0
from-release-candidates
from-substrate-modeler
```
