---
name: pyphi-troubleshooting
description: Use when hitting a specific PyPhi error or surprising behavior — floating-point phi comparisons, pyphi_config.yml not being picked up, missing optional-dependency import errors, TPM format confusion, system state validation failures, cache memory growth, parallel computation not engaging, or mixing IIT 3.0/4.0 code paths.
---

# Diagnose a PyPhi result

Use [common pitfalls](../../../pyphi/.agents/skills/pyphi/references/gotchas.md) and
[configuration](../../../pyphi/.agents/skills/pyphi/references/configuration.md). Start with a
small synthetic example. Record the version, formalism, precision, unit
order, state and configuration overrides. For ambiguous interpretations
use [tie handling](../../../docs/howto/tie-breaking.md). Preserve a
reproducer before suggesting a fix.
