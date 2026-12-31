# Reference

Reference documentation for PyPhi. In Python, `help()` displays the same text as the API
reference for any object.

## The library

:::{div} pp-pages
{doc}`api`
: Every public function and class, starting with those used most frequently.

{doc}`configuration`
: Every setting, with its default value and effect.

{doc}`errors`
: What each error and warning means, and how to resolve it.
:::

## Networks and mechanisms

:::{div} pp-pages
{doc}`examples`
: Built-in networks included with PyPhi, with their connections and states.

{doc}`papers`
: The IIT papers PyPhi implements, and which example reproduces which figure.

{doc}`mechanisms`
: Built-in unit rules for constructing a network, with their formulas and
  parameters.
:::

## Conventions and terms

:::{div} pp-pages
{doc}`../conventions`
: The order of states and the layout of transition and connectivity matrices.

{doc}`glossary`
: IIT terminology as used in PyPhi.

{doc}`symbols`
: Mapping from symbols in the papers to names in the code.
:::

## The project

:::{div} pp-pages
{doc}`../citing`
: What to cite, and what to report along with a result.

{doc}`../platforms`
: Supported operating systems, Python versions, and optional extras.

{doc}`../contributing`
: Set up the repository, run the tests, and build these pages.

{doc}`../mutation-testing`
: How the test suite itself is verified.
:::

```{toctree}
:hidden:
:maxdepth: 1

api
configuration
errors
examples
papers
mechanisms
../conventions
glossary
symbols
../citing
../platforms
../contributing
../mutation-testing
```
