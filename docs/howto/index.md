# How-to guides

Each guide answers one practical question and can be read on its own. If you
haven't run an analysis yet, start with {doc}`../getting-started/index`.

## Describe a network

:::{div} pp-pages
{doc}`build-substrate`
: From a transition probability matrix, connection weights, or a function for
  each unit.

{doc}`estimate-from-data`
: From observed transitions, with the uncertainty of the estimate carried
  through to $\varphi$.

{doc}`dynamics`
: Simulate how a network evolves, and analyze every state along the way.
:::

## Understand and keep a result

:::{div} pp-pages
{doc}`read-result`
: What every quantity on the result card means, and why $\varphi_s$ can be zero.

{doc}`compare-results`
: What changed between two states, systems or versions of a network.

{doc}`query-relations`
: The strongest relations and the most important distinctions, even among millions.

{doc}`visualize`
: Plots of structures, connectivity, repertoires and trajectories.

{doc}`save-load`
: Write any result to a file and read it back.

{doc}`export`
: Tables for pandas and xarray, graphs for networkx and other tools.
:::

## Run larger or many analyses

:::{div} pp-pages
{doc}`estimate-cost`
: Find out whether a run will finish before you start it.

{doc}`sweep`
: One analysis for many states, systems or networks, in one table.

{doc}`large-systems`
: Options past the sizes where an exact analysis is practical, and what each
  one guarantees.

{doc}`parallel`
: Turn it on, and see which computations it makes faster.

{doc}`campaigns`
: Run a long computation in parts, on your computer or on a cluster.

{doc}`chtc`
: A complete example on UW–Madison's HTCondor pool.

{doc}`cache`
: Reuse earlier work, and limit how much memory that takes.
:::

## Ask a different question

:::{div} pp-pages
{doc}`grain-search`
: At which grain of units and time does a system exist?

{doc}`matching`
: How well does a system's structure match the causes in its environment?

{doc}`landscape`
: How does $\varphi$ change with a network's parameters, and where is it largest?
:::

## Change how PyPhi computes

:::{div} pp-pages
{doc}`configure`
: Read and change settings, for one call or for a project.

{doc}`tie-breaking`
: Find out whether a result depends on a tie, and choose how ties are resolved.

{doc}`earlier-versions`
: Reproduce results from IIT 3.0 or from the 2023 version of IIT 4.0.

{doc}`extend`
: Add your own unit function, measure, partition scheme or tie rule.
:::

## Work with an AI assistant

:::{div} pp-pages
{doc}`ai-assistants`
: Which tools help with the theory and which with computation.

{doc}`mcp-server`
: Let an assistant build networks and run analyses with PyPhi (experimental).
:::

## Get unstuck

:::{div} pp-pages
{doc}`faq`
: Common questions and surprising results.

{doc}`../reference/errors`
: What each error and warning means, and what to do about it.
:::

```{toctree}
:hidden:
:maxdepth: 1

build-substrate
estimate-from-data
dynamics
read-result
compare-results
query-relations
visualize
save-load
export
estimate-cost
sweep
large-systems
parallel
campaigns
chtc
cache
grain-search
matching
landscape
configure
tie-breaking
earlier-versions
extend
ai-assistants
mcp-server
faq
```
