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

PyPhi is a Python library for [Integrated Information Theory](https://www.iit.wiki)
(IIT), a theory of consciousness. You describe a small network of interacting
units and the state it is in. PyPhi finds which of the units form one whole, and
works out the structure of causes and effects within it.

## Example

```python
import pyphi

# The network of Fig. 1A in the IIT 4.0 paper, with A OFF and B and C ON
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(substrate, state=(0, 1, 1), subset=("A", "B"))

print(analysis.phi)            # φₛ ≈ 0.04
print(analysis.big_phi)        # Φ ≈ 1.56
print(analysis.distinctions)   # what each part of the system specifies
```

The three units of this network are connected in a loop, but in this state they form two
wholes: C by itself, and the pair of A and B. `substrate.complexes((0, 1, 1))` finds them.

**φₛ**, the system integrated information, measures how strong a candidate a set of
units is for existing as one whole. **Φ**, the structure integrated information, is
the size of the structure within it: the sum over its *distinctions*, which are causes
and effects of the units and of groups of units, and the *relations* among them.

The [first analysis](https://pyphi.readthedocs.io/en/latest/getting-started/index.html)
in the documentation goes through this example step by step. You can also try
PyPhi in your browser with the [demo notebook on Google
Colab](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/examples/IIT_4.0_demo.ipynb).

## Installation

> This page describes the preview of **PyPhi 2.0**, which computes IIT 4.0. The
> release on PyPI is still 1.x, which computes IIT 3.0 and has [its own
> documentation](https://pyphi.readthedocs.io/en/1.2.0/).

PyPhi 2.0 needs Python 3.13 or later and Git. With pip, in a new environment:

```bash
python -m pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
```

With [uv](https://docs.astral.sh/uv/), in an empty directory:

```bash
uv init --bare --python 3.13
uv add "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
```

For plots and other optional features, replace `pyphi` before the `@` with
`pyphi[visualize]`. [Platforms and
extras](https://pyphi.readthedocs.io/en/latest/platforms.html) lists them all.

## What PyPhi can do

- **Analyze a system.** Compute φₛ, the distinctions and relations, and Φ under IIT 4.0
  ([Albantakis et al. 2023](https://doi.org/10.1371/journal.pcbi.1011465); [Mayner,
  Marshall & Tononi 2026](https://doi.org/10.3390/e28040410)). Earlier versions
  of the theory are included.
- **Find the complexes of a network**: the sets of units that form one whole, according
  to IIT.
- **Work across scales.** Search over groups of units and longer time steps for
  the grain at which a system exists (Marshall et al. 2026).
- **Trace actual causes.** Ask what caused a particular event (Albantakis et al.
  2019).
- **Measure perception and matching.** Quantify how a system's structure matches
  its environment (Mayner, Juel & Tononi 2024).
- **Start from data.** Estimate a network, and the uncertainty of its φ, from
  recorded activity.
- **Run many analyses** over states, subsets and parameters, on a laptop or a
  cluster.

By default, the computation is exact, and its cost grows faster than
exponentially with the number of units. On one core and within a few minutes,
PyPhi can compute the φₛ of a system of about 16 units, or the complete
structure of one of about 8. [Estimate the
cost](https://pyphi.readthedocs.io/en/latest/howto/estimate-cost.html) before
a large analysis.

## Documentation

- [Getting started](https://pyphi.readthedocs.io/en/latest/getting-started/index.html):
  installation and a first analysis
- [How-to guides](https://pyphi.readthedocs.io/en/latest/howto/index.html): your own
  network, reading a result, plots, large systems
- [Theory](https://pyphi.readthedocs.io/en/latest/theory/index.html): each quantity of
  IIT 4.0 beside the code that computes it
- [Reference](https://pyphi.readthedocs.io/en/latest/reference/index.html): the API,
  options, examples and error messages
- [Migration](https://pyphi.readthedocs.io/en/latest/migration/index.html): what is new
  in 2.0, and how to port code from PyPhi 1.x

### AI assistants

PyPhi includes an [MCP
server](https://pyphi.readthedocs.io/en/latest/howto/mcp-server.html) with which
an assistant can build networks, estimate costs and run analyses. [IIT
Expert](https://learniit.org) answers questions about the theory from its primary
literature. [Use PyPhi with an AI
assistant](https://pyphi.readthedocs.io/en/latest/howto/ai-assistants.html)
explains how to set up both.

For a program that reads the documentation,
[llms.txt](https://pyphi.readthedocs.io/en/latest/llms.txt) lists every page, and
[llms-full.txt](https://pyphi.readthedocs.io/en/latest/llms-full.txt) contains
all of them in one file.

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
