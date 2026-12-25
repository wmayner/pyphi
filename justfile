# Default: list available commands
default:
    @just --list

# Run tests
test *args:
    uv run pytest {{ args }}

# Check the numerical and partition tests against deliberate code changes
mutation:
    UV_PROJECT_ENVIRONMENT=.venv-mutation uv run --locked --python 3.13 --group mutation python scripts/mutation.py

# Survey mutations in changed lines, specified modules, or the whole package
mutation-survey *args:
    UV_PROJECT_ENVIRONMENT=.venv-survey uv run --locked --python 3.14 --all-extras --group mutation python scripts/mutation_survey.py {{ args }}

# Measure branches in a separate Python 3.14 environment and write HTML and XML reports
coverage-report *args:
    UV_PROJECT_ENVIRONMENT=.venv-coverage uv run --locked --python 3.14 --all-extras \
        pytest -m "not perf" --cov --cov-report=term --cov-report=xml --cov-report=html {{ args }}

# Run the coverage suite and open the HTML report
coverage: coverage-report
    uv run --no-project python -m webbrowser -t "file://{{ justfile_directory() }}/htmlcov/index.html"

# Build documentation (warnings are errors, matching CI)
# Serial like the Read the Docs build: sphinx-tippy writes every page's hover
# tooltips from the whole site's data, which parallel writing loses.
docs:
    PYPHI_WELCOME_OFF=1 PYPHI_AGENT_NOTE_OFF=1 uv run --all-extras --group docs python scripts/prune_autosummary.py
    uv run --all-extras --group docs sphinx-build -W --keep-going -b html docs docs/_build/html

# Open the built docs in a browser, building them first if there is no build
open-docs:
    @test -f docs/_build/html/index.html || just docs
    uv run python -m webbrowser -t "file://{{ justfile_directory() }}/docs/_build/html/index.html"

# Serve documentation locally
serve-docs port="1337": docs
    cd docs/_build/html && uv run python -m http.server {{ port }}

# Serve docs with live reload: rebuilds on save (serial, like `docs`; executed pages come from the cache)
watch-docs port="1337":
    PYPHI_WELCOME_OFF=1 PYPHI_AGENT_NOTE_OFF=1 uv run --all-extras --group docs python scripts/prune_autosummary.py
    uv run --all-extras --group docs sphinx-autobuild -W --keep-going -b html --port {{ port }} docs docs/_build/html

# Run the benchmark suite once locally (current env, quick mode)
bench *args:
    cd benchmarks && uv run asv run --quick --python=same {{ args }}

# Build the ASV HTML dashboard and serve it locally (readable, left-aligned)
bench-dashboard:
    cd benchmarks && uv run asv publish && uv run asv preview

# Compare HEAD against the previous commit on one runner (builds both — slower)
bench-compare:
    cd benchmarks && uv run asv continuous --python=same HEAD~1 HEAD

# Run the deterministic perf-counter gate (the PR-blocking check)
perf-gate:
    uv run pytest test/integration/test_perf_counters.py

# Regenerate the pinned perf call counts (review the diff like a golden)
perf-pins:
    uv run python scripts/gen_perf_counts.py

# Render the unreleased changelog from changelog.d/ fragments (no files changed)
changelog-draft:
    uv run towncrier build --version 2.0.0 --draft

# The two recipes below are the manual fallback; a pushed version tag publishes
# through CI. Share the locked metadata reader and uploader with the CI check.

# Build and upload to PyPI
dist: clean-dist
    uv build
    uv run --locked --only-group release --isolated twine check --strict dist/*
    uv run --locked --only-group release --isolated twine upload dist/*

# Build and upload to Test PyPI
test-dist: clean-dist
    uv build
    uv run --locked --only-group release --isolated twine check --strict dist/*
    uv run --locked --only-group release --isolated twine upload --repository-url https://test.pypi.org/legacy/ dist/*

# Clean build artifacts
clean:
    rm -rf dist __pycache__ **/__pycache__ **/pyphi.log htmlcov .coverage

[private]
clean-dist:
    rm -rf dist

# Re-execute the demo notebook and store its outputs (about 15 minutes)
notebook-outputs:
    PYPHI_WELCOME_OFF=1 PYPHI_AGENT_NOTE_OFF=1 uv run python scripts/execute_notebook.py docs/examples/IIT_4.0_demo.ipynb
