---
description: Write release notes for user-facing changes
argument-hint: [scope]
---

Inspect the staged and unstaged diff within $ARGUMENTS, or the full change
when no scope is specified. Follow [the fragment guide](../../changelog.d/README.md).
Check for existing fragments, state the impact on users and preview with
`uv run towncrier build --version 2.0.0 --draft`. Keep fragments until the
release is authorized.
