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

## Release mechanics

6. **Changelog**: for a release whose section does not exist yet, consume
   the fragments with `uv run towncrier build --version <X.Y.Z>`, which
   writes the section into `CHANGELOG.md` and removes the fragments.

   2.0.0 is different. `CHANGELOG.md` already holds a curated `2.0.0`
   section, written when the first release candidates were cut, and with it
   in place `towncrier build --version 2.0.0` stops with "It seems you've
   already produced newsfiles for this version?" and writes nothing. So for
   2.0.0:
   - render the pending fragments with `just changelog-draft` (it runs
     `towncrier build --version 2.0.0 --draft`, which changes no file);
   - move each entry by hand into the curated section, under the matching
     heading;
   - set the section's date line (now `_2026-10-14_`) to the release date;
   - remove the consumed fragments with `git rm 'changelog.d/*.*.md'`, which
     leaves `changelog.d/README.md` in place.

   Either way, verify that no fragments remain in `changelog.d/`.
7. **CITATION.cff**: set `version` to `<X.Y.Z>` and `date-released` to the
   release date, and remove the comment above them. Until then they name the
   latest tagged release candidate. Validate the file with
   `uvx --from cffconvert cffconvert --validate -i CITATION.cff`.
8. **README**: the README describes the pre-release state (PyPI ships 1.x)
   until the release is cut. On release day:
   - rewrite the release-status blockquote to say that `<X.Y.Z>` is the
     current release on PyPI, and that 1.x stays available as `"pyphi<2"`;
   - remove the `>=2.0.0rc1` version pins and the sentence that explains
     them from the install instructions, so that they read
     `pip install pyphi`;
   - change the documentation links from `/en/latest/` back to
     `/en/stable/` (they point at `latest` because the `stable` site is the
     1.x documentation until a 2.x release exists), and restore the two
     entries of the Documentation list to "latest stable release" and
     "latest development version"; also switch the `/en/latest/` URLs in
     `pyphi/__init__.py`, `pyphi/constants.py`, and `pyphi/substrate.py` to
     `/en/stable/`;
   - remove the temporary `Pre-release` badge and its `[prerelease-badge]` /
     `[prerelease-url]` definitions (once `<X.Y.Z>` is on PyPI, the
     `PyPI version` badge reports it directly);
   - check that the logo URLs in `README.md` load from the `main` branch URL.
9. **Documentation banner and landing page**: the same pre-release wording
   is in three places in `docs/`. Change or remove all three together:
   - `html_theme_options["announcement"]` in `docs/conf.py`;
   - the banner text in `docs/_templates/sections/announcement.html`, which
     is what readers see;
   - the opening paragraph and install command of `docs/index.md`, and the
     install commands of `docs/getting-started/index.md` (run the jupytext
     hook afterwards so that the paired `index.ipynb` matches).
10. **Version metadata**: tag `v<X.Y.Z>`; confirm
    `importlib.metadata.version("pyphi")` reports the tag in a build from
    the tag.
11. **Docs deploy**: switch Read the Docs's default version from `latest`
    to `stable` (which also flips the README's `Documentation` badge to
    `stable`), confirm the Read the Docs build for the tag is green, and
    confirm that `https://pyphi.readthedocs.io/en/stable/whats-new-in-2.0.html`
    serves the 2.x page.

## After tagging

12. Push the tag and the release branch only after every gate above is
    green. The `publish` job in `.github/workflows/build.yml` uploads to
    PyPI on any `v*` tag once the fresh-install test passes on every
    platform (PyPI trusted publishing, environment `pypi`; no token). A
    pre-release tag such as `v2.0.0rc1` publishes a pre-release that
    `pip` installs only with `--pre`.
13. Verify `pip install pyphi` in a fresh environment imports and runs the
    README example.
