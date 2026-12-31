# Reading the documentation

This skill provides concise summaries. The full documentation at
https://pyphi.readthedocs.io/en/latest/ contains runnable examples, step-by-step explanations of
the theory, and API reference entries for every public function. Consult it when these reference
files do not answer a question, and share relevant links with the user for further reading.

## Machine-readable files

The site provides five kinds of file designed for programmatic access (paths are relative to the
URL above):

- `llms.txt` lists all non-API pages with their titles and links to their Markdown sources.
- `_sources/<page>.md.txt` provides the Markdown source of a page (for example,
  `_sources/howto/build-substrate.md.txt`), including code without output.
- `llms-full.txt` concatenates the text of all these pages into a single file (roughly 60,000
  words).
- `objects.inv` indexes every documented function, class, and method with its URL; inspect it with
  `sphinx.ext.intersphinx.inspect_main`.
- `sitemap.xml` lists the URLs of all pages, including API entries.

When PyPhi is installed, `help(pyphi.analyze)` displays the same docstring as the API reference.

## Where to look

| Section | Contents |
| --- | --- |
| `getting-started/index` | Installing PyPhi and running a first analysis |
| `tutorials/` | Complete examples, most of them from the IIT papers |
| `howto/` | One practical task per page, indexed in `howto/index`. `references/workflows.md` maps functions to their corresponding guides. |
| `theory/` | What PyPhi computes, from substrates to Φ-structures, with equations, plus macro units, tie resolution, computational complexity, and algorithms |
| `reference/` | API reference (`reference/api`), all settings (`reference/configuration`), errors and remedies (`reference/errors`), example networks (`reference/examples`), paper-figure reproductions (`reference/papers`), built-in unit functions (`reference/mechanisms`), and IIT terminology and notation (`reference/glossary`, `reference/symbols`) |
| `conventions` | State ordering and matrix layouts |
| `migration/` | Porting code from PyPhi 1.x, 2.0 release candidates, or `substrate_modeler` |
| `howto/faq` | Common questions and surprising results |
| `citing` | What to cite and what to report alongside results |
