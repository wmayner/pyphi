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

# Citing PyPhi

If PyPhi contributed to your work, please cite the software and the papers behind
the analysis you ran. {download}`Download all the references as BibTeX <pyphi.bib>`,
or copy the ones you need from the bottom of this page.

## What to cite

Always
: [Mayner et al. (2018)](https://doi.org/10.1371/journal.pcbi.1006343), the PyPhi
  paper.

$\varphi_s$, $\Phi$, distinctions, relations, or complexes
: The two papers that define IIT 4.0:
  [Albantakis et al. (2023)](https://doi.org/10.1371/journal.pcbi.1011465) and
  [Mayner, Marshall & Tononi (2026)](https://doi.org/10.3390/e28040410). If you
  used `formalism="IIT_4_0_2023"`, the first is sufficient.

Macro units or a search across grains
: [Marshall et al. (2026)](https://doi.org/10.1093/nc/niag013).

Matching or perception
: [Mayner, Juel & Tononi (2024)](https://arxiv.org/abs/2412.21111).

Actual causation
: [Albantakis et al. (2019)](https://doi.org/10.3390/e21050459).

Upper bounds
: [Zaeemzadeh & Tononi (2024)](https://doi.org/10.1371/journal.pcbi.1012323).

IIT 3.0
: [Oizumi, Albantakis & Tononi (2014)](https://doi.org/10.1371/journal.pcbi.1003588).

The papers on particular parts of the theory are listed in
{doc}`reference/papers`.

## What to report with a result

$\varphi$ depends on more than the network, so a reader needs the following to
repeat your calculation:

- the transition probabilities, and how they were obtained
- the state, and which units were in the system
- the version of PyPhi and the version of IIT
- any setting that you changed from its default
- any {doc}`tie <theory/ties>` that affected the result
- any approximation, such as a
  {doc}`search that does not evaluate every partition <howto/large-systems>`.

A result records all of this except how the transition probabilities were obtained. Save it
with {doc}`analysis.save() <howto/save-load>` and share the file, or print the details
needed for a methods section:

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(
    substrate, (0, 1, 1), subset=("A", "B"), formalism="IIT_4_0_2023"
)

print("PyPhi version:", pyphi.__version__)
print("IIT version:  ", analysis.config.iit_version)
print("Tied choices: ", analysis.sia.tied_selections)
```

To list the settings in which a result differs from your current session, compare the two.
In a session where no settings have been changed, these are the settings that differ
from the defaults:

```{code-cell} python
analysis.config.diff(pyphi.config.snapshot())
```

In a methods section, this could read:

> $\varphi_s$ and $\Phi$ were computed with PyPhi 2.0.0 (Mayner et al., 2018)
> according to IIT 4.0 (Albantakis et al., 2023; Mayner, Marshall & Tononi, 2026),
> with default settings.

A development version has a longer version number that ends with the commit, such as
`2.0.0rc5.dev338+gbffcf18e`. Report it in full.

## BibTeX

```{literalinclude} pyphi.bib
:language: bibtex
```
