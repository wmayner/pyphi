# Releasing PyPhi

A push of an authorized version tag starts [Build](.github/workflows/build.yml).
Only its final job can request a PyPI identity. The `pypi` environment
requires a manual review. `just dist` and manual Build runs only build and test.

## Prepare the release

1. Review open [milestone issues](https://github.com/wmayner/pyphi/milestones)
   and known scientific limitations. Check the migration guide against the
   final API and note which earlier results require recomputation.
2. Run `uv run towncrier build --version X.Y.Z --draft`. Consolidate the
   fragments under one `X.Y.Z (YYYY-MM-DD)` heading in `CHANGELOG.md`.
   Consume only the included fragments. Those for 2.0.0 describe the changes
   since the last release candidate, unlike the rest of its section, so put them
   under a heading that says so. Match the top-level `version` and
   `date-released` in `CITATION.cff` to that heading. Run
   `uv run --isolated --no-project --with cffconvert cffconvert --validate -i CITATION.cff`.
3. Replace preview instructions with `pyphi==X.Y.Z`, preserving extras, and
   correct the sentences that call the version a preview. They are in the
   README, on the front page of the documentation, in the quick start, in the
   guides for AI assistants and CHTC, and in the first cells of the notebooks.
   This lists the files:
   `git grep -liE "git\+https://github.com/wmayner/pyphi|preview" README.md "docs/*.md" "docs/*.ipynb"`.
   Update the migration links and version guard. Use versioned
   documentation URLs where possible. Keep a working 1.x link. Run
   `uv run --group docs jupytext --sync` with the edited Markdown paths and
   `just notebook-outputs`.
4. Use a full clone with tags. Run the commands below. Inspect each summary
   and resolve unexpected skips. Check the demo output and verify the
   rendered documentation, including the support matrix.

```bash
uv sync --locked --all-extras --group docs
uv run --no-sync pytest -q
uv run --no-sync pytest -m slow --slow -q
uv run --no-sync sphinx-build -W --keep-going -b html docs docs/_build/html
just dist
```

## Rehearse on main

Merge the reviewed release changes through a pull request. Wait for **Tests**,
**Build**, **Lint** and **Docs** push runs on that exact commit. Run

```bash
gh workflow run build.yml --ref main -f rehearsal_tag=vX.Y.Z
```

This creates a tag only in the disposable runner, checks both archive
versions, checks that the tests notice planted errors, installs the wheel
on all supported platforms and the sdist on Linux, and executes the demo
installer against the wheel. It skips the production metadata gate so a
preview can also be rehearsed. Before tagging, verify the release metadata
separately.

```bash
uv run --locked python scripts/check_release.py vX.Y.Z --publication
```

## Publish and verify

1. Confirm authorization, the unchanged main SHA, date and rehearsal.
   Create a signed tag `vX.Y.Z` or `vX.Y.ZrcN` on that SHA and push
   only that tag. Check the workflow's revision, tag, checksums and tests
   before approving the deployment. No API token is needed.
2. Compare PyPI hashes with the build summary. In a clean environment,
   check the public index. For a candidate, replace the first `pyphi`
   requirement with `pyphi==X.Y.ZrcN`. Run the demo in a fresh kernel.

   ```bash
   uv run --no-project --isolated --refresh --with pyphi python -I scripts/check_install.py X.Y.Z
   uv run --no-project --isolated --refresh --with "pyphi[mcp]==X.Y.Z" python -I scripts/check_install.py X.Y.Z
   uv run --no-project --isolated --with pip --with ipython python -I scripts/check_notebook_install.py
   ```

3. Activate the tag on Read the Docs. Check the rendered example,
   migration guide, API and citation page before switching the default
   to `stable` for the first stable 2.x release. Update the labels and
   preferred version in `docs/_static/switcher.json`. Preserve versioned
   links. Verify redirects before deactivating redundant branch builds.
   Run `uv run --no-project python scripts/check_docs_links.py`.
4. Publish a GitHub Release with the migration link, source SHA, hashes
   and citation. Mark candidates as prereleases.

## Recovery and maintenance

Cancel a pending deployment if the revision or metadata is wrong. For
a transient upload failure, verify the hashes of any files already present
and retry the failed job with the same artifacts. If the contents need
correction, stop and use a new version. Never move a public release tag.
Coordinate yanking an affected version with the PyPI maintainer.

The repository administrator checks scheduled failures and unresolved
scientific issues weekly. Link a reproducible failure and the last good
run in a single issue per problem. Look through the edits that no test
noticed in the weekly [survey](docs/mutation-testing.md). Verify recovery
access with GitHub, PyPI and Read the Docs owners before changing
maintainers. Keep recovery codes private. Update the trusted publisher,
environment reviewers and release rules together when access changes.
