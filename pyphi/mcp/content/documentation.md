# Reading the documentation

The topics on this server are short. The full documentation is at
https://pyphi.readthedocs.io/en/latest/. It has examples that run, explains the theory step by
step, and describes every public function. Go there when a topic doesn't answer the question, and
give the user a link when they may want to read more.

## Files made for programs

The site has five kinds of file that are easy to read with a program. The paths are relative to
the address above.

- `llms.txt` lists all pages except the API entries: the title, and a link to the Markdown source.
- `_sources/<page>.md.txt` is the Markdown source of a page, for example
  `_sources/howto/build-substrate.md.txt`. It has the code but not its output.
- `llms-full.txt` has the text of all these pages in one file (about 60,000 words).
- `objects.inv` lists every documented function, class and method with the address of its entry.
  Read it with `sphinx.ext.intersphinx.inspect_main`.
- `sitemap.xml` lists the addresses of all pages, including the API entries.

If PyPhi is installed, `help(pyphi.analyze)` shows the same text as the API entry.

## Where to look

| Section | What it is for |
| --- | --- |
| `getting-started/index` | Installing PyPhi and running a first analysis |
| `tutorials/` | Complete examples, most of them from the IIT papers |
| `howto/` | One practical task per page. `howto/index` lists them. `get_iit_reference("workflows")` says which page belongs to which function. |
| `theory/` | What PyPhi computes, from the network to the Φ-structure, with the equations. Also macro units, ties, the cost of an analysis, and the algorithms |
| `reference/` | The API (`reference/api`), all settings (`reference/configuration`), errors and what to do about them (`reference/errors`), the example networks (`reference/examples`), which paper's figure is reproduced where (`reference/papers`), built-in unit functions (`reference/mechanisms`), IIT's terms and symbols (`reference/glossary`, `reference/symbols`) |
| `conventions` | The order of states, and the layout of the matrices |
| `migration/` | Porting code from PyPhi 1.x, from a release candidate of 2.0, or from `substrate_modeler` |
| `howto/faq` | Common questions and surprising results |
| `citing` | What to cite, and what to report along with a result |
