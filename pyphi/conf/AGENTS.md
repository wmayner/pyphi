# Configuration

[The configuration reference](../../docs/reference/configuration.md)
renders the option defaults from the implementation. Use
[the migration guide](../../docs/migration/migration-2.0.md) for earlier
names. Keep the loader, validation tests and both repository YAML
examples consistent with any new options.

## How configuration works

- **Layers.** `config.formalism` (with the sub-namespaces `iit` and
  `actual_causation`), `config.infrastructure` and `config.numerics` are frozen
  dataclasses. An option is read by flat name (`config.precision`), through its
  layer (`config.numerics.precision`), or by dotted path
  (`config["numerics.precision"]`, `config["iit.version"]`).
- **Writes.** `config.precision = 6`, `config["iit.version"] = ...`,
  `config.override(...)` (context manager or decorator, taking keywords or a
  dict of dotted paths), and `config.load_yaml(path)`. The layer objects
  themselves are read-only. `version` and `mechanism_partition_scheme` exist
  in both formalism sub-namespaces, so they are written by dotted path only.
- **Checks on every write.** Each layer's `__post_init__` checks types and
  the options that have a fixed set of values (`background_conditioning`,
  `parallel_backend`). `constraints.py` checks every option whose value names
  an entry of a registry, and the combinations of options that must agree; it
  runs only while `infrastructure.validate_config` is true, and only if an
  option of `formalism` changed. A rejected write leaves the configuration
  unchanged.
- **Computations rely on these checks** and do not repeat them. What a version
  of IIT accepts is listed once, in the `compatible_*` attributes of its class.
  Only values that come from elsewhere are checked where they are used, with
  `constraints.incompatibility`: measures given to a call (`formalism._queries.find_mip`)
  and the `background_conditioning` given to a system
  (`iit3._check_active_version`). `validate_config=False` turns these off too.
- **Errors.** `ConfigurationError` (a `ValueError`) naming the option's dotted
  path. A name that nothing is registered under raises its subclass
  `UnregisteredValueError`, which lists the registered names. A value of the
  wrong type written in code (`config.precision = "six"`) raises a plain
  `ValueError` from the layer.
- **Registries are read at the time of the write**, so an entry registered
  after import can be selected. The options and their registries:
  the three φ measures and `ces_measure` (`pyphi.measures`), both partition
  schemes (`pyphi.partition`), the four tie-resolution options
  (`pyphi.resolve_ties`), `version` (`pyphi.formalism.base`),
  `distinction_phi_normalization`
  (`pyphi.models.state_specification.distinction_phi_normalizations`),
  `relation_computation` (`pyphi.relations.relation_computations`), and under
  `actual_causation`: `version`, `alpha_measure`, `mechanism_partition_scheme`
  and `partitioned_repertoire_scheme`
  (`pyphi.formalism.actual_causation.compute.partitioned_repertoire_schemes`).
  The registries live in modules that import `pyphi.conf`, so they are imported
  inside the check. A new option of this kind goes in `registered.REGISTRIES`,
  not in a hard-coded set on the dataclass, and in the table in
  `test/conf/test_config_registry_validation.py`. The disk cache of results and
  the parallel workers use the same table.

## Configuration files

- `pyphi_config.yml` in the working directory is applied at the end of
  `import pyphi`, when the registries can be imported. Options are nested under
  `formalism` (`iit` / `actual_causation`), `infrastructure` and `numerics`.
- An empty file, or one with only comments, sets nothing.
- Anything wrong with a file raises `ConfigurationError` naming the file: a
  YAML syntax error (with its line and column), a file that is not a mapping,
  an unknown or misfiled option, and a value an option rejects (with the
  option's dotted path). The configuration is left unchanged.
- `background_scheme` and `alpha_aggregation` under
  `formalism.actual_causation` are ignored when a file or a saved result names
  them (`formalism.REMOVED_ACTUAL_CAUSATION_FIELDS`). Neither is an option:
  each had a single value and did not affect a result. Written through
  `config` in code (`config.override(background_scheme=...)`), they raise the
  "PyPhi 2.0 removed it" `ConfigurationError`.
