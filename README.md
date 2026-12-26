<p>
  <a href="https://pyphi.readthedocs.io/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://github.com/wmayner/pyphi/raw/main/docs/_static/pyphi-logo-text-white-noborder-776x196.png">
      <source media="(prefers-color-scheme: light)" srcset="https://github.com/wmayner/pyphi/raw/main/docs/_static/pyphi-logo-text-noborder-776x196.png">
      <img alt="PyPhi logo" src="https://github.com/wmayner/pyphi/raw/main/docs/_static/pyphi-logo-text-noborder-776x196.png" height="90px" width="380px" style="max-width:100%">
    </picture>
  </a>
</p>

[![PyPI version][pypi-badge]][pypi-url]
[![Python versions][python-badge]][python-url]
[![License: GPLv3+][license-badge]][license-url]
[![DOI][doi-badge]][doi-url]\
[![Tests][tests-badge]][tests-url]
[![Lint][lint-badge]][lint-url]
[![Build][build-badge]][build-url]
[![Coverage][coverage-badge]][coverage-url]
[![Documentation][docs-badge]][docs-url]
[![Open in Colab][colab-badge]][colab-url]

PyPhi is a Python platform for research in [Integrated Information Theory
(IIT)](https://www.iit.wiki). Its core task is computing
**Φ** (integrated information) and the **cause–effect structure** a system
specifies; around that it provides a broad toolkit for the analyses IIT
research needs (see [Beyond Φ](#beyond-φ)).

Given a **substrate** — a network of interacting units defined by its
transition probabilities — and a **state**, PyPhi computes:

- **φ_s**, the system integrated information — whether a set of units exists
  as one integrated whole — by finding the partition that makes the least
  difference;
- the **cause–effect structure** (**Φ-structure**): the **distinctions**
  (irreducible mechanisms) a system specifies and the **relations** that bind
  them, whose total is **Φ**, the structure integrated information.

It implements **IIT 4.0** ([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465);
[Mayner, Marshall & Tononi, 2026](https://doi.org/10.3390/e28040410)).

## Installation

> **PyPhi 2.0 preview** · These examples use the development API.
> For the published 1.x series, pair `pyphi==1.2.0` with the
> [1.2.0 documentation](https://pyphi.readthedocs.io/en/1.2.0/).
> See the [migration guide](https://pyphi.readthedocs.io/en/latest/migration/migration-2.0.html)
> when upgrading.

For a reproducible example, use Git and [uv](https://docs.astral.sh/uv/) in an empty directory.

```bash
uv init --bare --python 3.13
uv add "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
uv run python
```

With pip, activate a fresh Python 3.13 or 3.14 environment and run

```bash
python -m pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
python
```

For optional features, replace `pyphi` before the `@` with e.g.
`pyphi[visualize,emd]`. See [platforms and extras](https://pyphi.readthedocs.io/en/latest/platforms.html).

[First computation](https://pyphi.readthedocs.io/en/latest/getting-started/index.html) ·
[Contribute](https://github.com/wmayner/pyphi/blob/main/docs/contributing.md) ·
[Ask a question](https://github.com/wmayner/pyphi/discussions/categories/q-a)

## Example

```python
import pyphi

# The example system from the IIT 4.0 paper (Fig. 1A).
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)

# Analyze the candidate system {A, B} in that state.
analysis = pyphi.analyze(substrate, state, subset=(0, 1))

print(analysis.phi)      # system integrated information, φ_s ≈ 0.04
print(analysis.big_phi)  # structure integrated information, Φ ≈ 1.56
```

The result carries the full Φ-structure — its distinctions, relations, and the
minimum-information partition. Try the [IIT 4.0 demo notebook in Google
Colab](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/examples/IIT_4.0_demo.ipynb)
with a Python 3.13+ kernel, or see the
[documentation](https://pyphi.readthedocs.io/en/latest/) for a complete
walkthrough.

## What's new in 2.0

PyPhi 2.0 is a rework of the library around IIT 4.0. Among the changes:

- **IIT 4.0 (2026) default & multi-formalism presets**: first-class support for
  IIT 4.0 (2026), IIT 4.0 (2023), IIT 3.0, and actual causation.
- **Analysis across scales**: macro units, the intrinsic-unit criteria and a
  bounded search over grains (Marshall et al., 2026).
- **Relations without enumeration**: the number of relations, their summed φ
  and their degree spectrum in closed form.
- **Multi-valued units**, a compact factored TPM that stores each unit over its
  inputs alone, exact matching, and estimation of a substrate from data.
- **Results that explain, display, save and export themselves**, and an MCP
  server for AI assistants.
- **Faster exact partition searches & large-system scaling**: exact system
  φ_s reaches 10 units in under a second and 18 units (8.05 quadrillion
  cuts) in 4.5 min to about an hour on one core, depending on the substrate,
  via O(4ⁿ) Dinkelbach–DP, and full cause–effect structures
  reach 7–9 units in seconds; opt-in `mip_search="UPPER_BOUND"` and scoped
  partial Φ-structures (`CESScope.up_to_order(...)`) scale to 18 dense
  units and 100–400 sparse units.

See [What's new in PyPhi 2.0](https://pyphi.readthedocs.io/en/latest/whats-new-in-2.0.html)
for a scannable overview of the new API, capabilities, reliability fixes, and
exact performance benchmarks (or the [migration
guide](https://pyphi.readthedocs.io/en/latest/migration/migration-2.0.html) if
you're upgrading from PyPhi 1.x).

## Beyond Φ

Around the core Φ and cause–effect-structure computations, PyPhi is a toolkit
for IIT research:

- **Actual causation** — which specific past events actually caused a given
  present event, and which effects it will actually cause (Albantakis et al.,
  2019).
- **Matching and perception** — quantify how well a system's cause–effect
  structure matches the causal structure of its environment, the basis of
  perception and intrinsic meaning in IIT (Mayner et al., 2024).
- **Macro and micro scales** — coarse-grain or black-box a substrate to
  analyze integrated information at different spatial and temporal scales.
- **Analytical bounds** — bound Φ and its components from above without the
  full combinatorial computation (Zaeemzadeh & Tononi, 2024).
- **Parameter sweeps** — evaluate many substrates, states, or configurations in
  one call, with optional parallelism.
- **Estimating substrates from data** — infer a substrate, with epistemic
  uncertainty, from observed state transitions.
- **Simulating dynamics** — settle a substrate to its most probable next states
  or sample stochastic trajectories.
- **Substrate generation** — build substrates from a library of unit
  mechanisms, weight matrices, or Ising models.
- **Visualization** — plot connectivity, repertoires, and Φ-structures
  (requires the `visualize` extra).
- **Export and interop** — export results to pandas DataFrames or xarray, and
  substrates to networkx, GraphML, or a two-timeslice dynamic Bayesian network.
- **Saving and loading** — persist any result to disk (JSON or msgpack,
  gzip-compressed when the path ends in `.gz`) and reload it later.

## Documentation

- [Getting started](https://pyphi.readthedocs.io/en/latest/getting-started/index.html)
  walks through installation and a first computation.
- [Latest development version](https://pyphi.readthedocs.io/en/latest/)
- Documentation for any object is also available in the interpreter with the
  `help` function.

### For AI assistants

[IIT Expert](https://learniit.org), a work in progress, helps an assistant
answer questions about the theory from IIT's primary literature, citing where
each claim comes from. In Claude Code:

```
claude plugin marketplace add wmayner/iit-expert-plugin
claude plugin install iit-expert@iit-expert
```

[Use PyPhi with an AI assistant](https://pyphi.readthedocs.io/en/latest/howto/ai-assistants.html)
covers Codex, Cursor, claude.ai and Claude Desktop.

PyPhi ships an [MCP server](https://pyphi.readthedocs.io/en/latest/howto/mcp-server.html)
(install the `mcp` extra, then run `pyphi-mcp install`) that gives an assistant
tools for building substrates, estimating cost, and running analyses, along with
the theory reference it needs to interpret results. The documentation site is
also readable without it:

- <https://pyphi.readthedocs.io/en/latest/llms.txt> lists every page with a
  one-line summary; `llms-full.txt` at the same location is the whole site as
  one markdown file.
- Every page's MyST source is served under `_sources/`, for example
  <https://pyphi.readthedocs.io/en/latest/_sources/theory/conditional-independence.md.txt>.
- <https://pyphi.readthedocs.io/en/latest/objects.inv> is the intersphinx
  inventory that maps API names to their pages.

## Contributing and support

- Ask a [usage question](https://github.com/wmayner/pyphi/discussions/categories/q-a),
  [discuss an idea](https://github.com/wmayner/pyphi/discussions/categories/ideas)
  or [report a reproducible bug](https://github.com/wmayner/pyphi/issues/new/choose).
- The [contributor guide](https://github.com/wmayner/pyphi/blob/main/docs/contributing.md)
  covers setup, testing and pull requests. Please follow the
  [code of conduct](https://github.com/wmayner/pyphi/blob/main/.github/CODE_OF_CONDUCT.md).
- [Report a security vulnerability privately](https://github.com/wmayner/pyphi/security/advisories/new).

## Citation

Please cite the [PyPhi paper](https://doi.org/10.1371/journal.pcbi.1006343)
and record the version or commit, formalism and configuration used for your
analysis. See the [citation guide](https://pyphi.readthedocs.io/en/latest/citing.html)
for the theory papers and BibTeX.

## Acknowledgements

The initial version of this project was inspired by a [previous
project](https://github.com/albantakis/iit) written in MATLAB by L. Albantakis,
M. Oizumi, A. Hashmi, A. Nere, U. Olcese, P. Rana, and B. Shababo.

## Correspondence

Correspondence regarding the PyPhi software should be directed to Will Mayner,
at [<mayner@wisc.edu>](mailto:mayner@wisc.edu).

[pypi-badge]: https://img.shields.io/pypi/v/pyphi?style=flat-square&logo=pypi&logoColor=white&labelColor=2b3137&color=007c85
[pypi-url]: https://pypi.org/project/pyphi/
[python-badge]: https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fwmayner%2Fpyphi%2Fmain%2Fpyproject.toml&style=flat-square&logo=python&logoColor=white&labelColor=2b3137&color=007c85
[python-url]: https://github.com/wmayner/pyphi/blob/main/pyproject.toml
[license-badge]: https://img.shields.io/badge/license-GPLv3%2B-007c85?style=flat-square&logo=gnu&logoColor=white&labelColor=2b3137
[license-url]: https://www.gnu.org/licenses/gpl-3.0
[doi-badge]: https://img.shields.io/badge/DOI-10.1371%2Fjournal.pcbi.1006343-007c85?style=flat-square&logo=doi&logoColor=white&labelColor=2b3137
[doi-url]: https://doi.org/10.1371/journal.pcbi.1006343
[tests-badge]: https://img.shields.io/github/actions/workflow/status/wmayner/pyphi/test.yml?branch=main&style=flat-square&label=tests&logo=githubactions&logoColor=white&labelColor=2b3137
[tests-url]: https://github.com/wmayner/pyphi/actions/workflows/test.yml?query=branch%3Amain
[lint-badge]: https://img.shields.io/github/actions/workflow/status/wmayner/pyphi/lint.yml?branch=main&style=flat-square&label=lint&logo=githubactions&logoColor=white&labelColor=2b3137
[lint-url]: https://github.com/wmayner/pyphi/actions/workflows/lint.yml?query=branch%3Amain
[build-badge]: https://img.shields.io/github/actions/workflow/status/wmayner/pyphi/build.yml?branch=main&style=flat-square&label=build&logo=githubactions&logoColor=white&labelColor=2b3137
[build-url]: https://github.com/wmayner/pyphi/actions/workflows/build.yml?query=branch%3Amain
[coverage-badge]: https://img.shields.io/codecov/c/github/wmayner/pyphi/main?style=flat-square&logo=codecov&logoColor=white&labelColor=2b3137
[coverage-url]: https://app.codecov.io/gh/wmayner/pyphi/tree/main
[docs-badge]: https://img.shields.io/readthedocs/pyphi?style=flat-square&logo=readthedocs&logoColor=white&labelColor=2b3137
[docs-url]: https://pyphi.readthedocs.io/
[colab-badge]: https://img.shields.io/badge/colab-IIT%204.0%20demo-007c85?style=flat-square&logo=googlecolab&logoColor=white&labelColor=2b3137
[colab-url]: https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/examples/IIT_4.0_demo.ipynb
