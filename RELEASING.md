# Releasing PyPhi

The checklist for cutting a release. Every gate below has caught a real
defect at least once; skipping one is how regressions ship.

## Verification gates

1. **Full fast suite, no path argument**: `uv run pytest -q > log 2>&1`,
   then read the summary line in the log. The bare invocation uses
   `testpaths` and includes the doctest sweep over `pyphi/`; a
   path-scoped run silently skips it. Never take a piped exit code as the
   verdict.
2. **Slow lane**: `uv run pytest -m slow --slow -q > log 2>&1`, read the
   summary. This runs the remaining opt-in tests (large Hypothesis sweeps,
   the wheel-packaging skill check, and high-order partition-enumeration
   checks) not included in the default suite.
3. **Executed docs build**: `just docs` (sphinx with `-W`; every code cell
   executes at build). CI also runs this build on every push, but run it
   locally at the cut so a failure is diagnosed before tagging rather than
   after.
4. **Demo notebook**: `docs/examples/IIT_4.0_demo.ipynb` renders from its
   stored outputs, guarded by `test/docs/test_demo_notebook.py` (both the
   code-hash check and full re-execution diff run in the default suite). To
   refresh the outputs after a change, run `just notebook-outputs` and commit
   the notebook.
5. **Packaging**: `uv build` (both sdist and wheel — the sdist→wheel path
   has failed while `uv build --wheel` passed), then install the wheel into
   a fresh venv and `python -c "import pyphi"` with a clean `PATH`.

## Prepare a release branch

6. **Changelog**. Preview the notes with
   `uv run towncrier build --version <X.Y.Z> --draft`. For a new section,
   drop `--draft` to write the section and consume the fragments. If the
   section already exists, as it did for 2.0.0, integrate the draft into
   that section by hand. Check each entry against the final API, update
   the date and remove the incorporated fragments. Only
   `changelog.d/README.md` should remain at the cut.
7. **Citation**. Match `version` and `date-released` in `CITATION.cff` to
   the changelog. Run
   `uv run --isolated --no-project --with cffconvert cffconvert --validate -i CITATION.cff`.
   Update both dates if publication moves.
8. **Installation and migration**. Check the README, its badges and logo
   URLs, documentation landing page and announcement, migration guide
   and MCP content. Use the stable documentation for release links.
   Sync the paired getting-started page and tutorials with Jupytext.
   If the demo pins the package version, update the pin and re-execute it.
9. **Rehearse the tag**. PyPhi derives its version from Git. To test the
   exact release without tagging the shared repository, clone the release
   branch to a temporary directory with `git clone --no-tags`, create
   `v<X.Y.Z>` only in that clone and run the gates above. Use `uv build`
   and `uv run --locked --only-group release --isolated twine check --strict dist/*`.
   In a clean environment outside the checkout, verify that
   `importlib.metadata.version("pyphi")` agrees with the tag and execute
   the README example. Keep the release branch at the tested commit.

## Publish and verify

10. When publication is authorized, integrate the tested changes on
    `main` and check the branch CI results. If integration changed the
    release tree, repeat verification. Confirm the date and version before
    creating and pushing the release tag.
11. **Pushing a `v*` tag triggers publication.** The `publish` job in
    `.github/workflows/build.yml` uploads the distributions to PyPI after
    the fresh-install checks pass on Linux, macOS and Windows for each
    supported Python version. The workflow uses trusted publishing in the
    `pypi` environment. Check the tag workflow and package files on PyPI.
12. Verify the tag build on Read the Docs. For the first stable 2.x
    release, switch the default from `latest` to `stable` once the 2.x
    pages are available. Check the README links and
    <https://pyphi.readthedocs.io/en/stable/whats-new-in-2.0.html>.
13. Install from the public index in a fresh environment with
    `uv pip install pyphi`, verify the installed version and run the
    README example. A pre-release needs an explicit version or `--pre`.
