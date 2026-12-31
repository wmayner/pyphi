# Configuration

[The configuration reference](../../docs/reference/configuration.md)
renders the options from the implementation. Use
[the migration guide](../../docs/migration/migration-2.0.md) for earlier
names. Keep `pyphi_config_3.0.yml` consistent with any new options.

## How configuration works

- **One declaration per option**, in `settings.py`: a field of `Settings` with
  its type, its default, what it accepts and its description. Everything else
  (the attributes of `pyphi.config`, the checks, the presets, the disk cache,
  the workers and the reference page) reads these fields. The name of an option
  has to make sense on its own.
- **`affects_results=False`** marks an option that cannot change a result.
  Results that differ only in such options share an entry of the disk cache and
  count as computed with the same settings. If in doubt, leave it out.
- **Writes.** `config.precision = 6`, `config.update(...)`,
  `config.override(...)` (context manager or decorator) and
  `config.load_yaml(path)`. All of them make new `Settings`, which cannot be
  changed, and check them before they apply. A rejected write leaves the
  configuration unchanged.
- **Checks on every write.** `Settings` checks each value on its own.
  `constraints.py` checks every option whose value names an entry of a registry,
  and the combinations of options that must agree. It runs only while
  `validate_config` is true, and only if one of these options changed, because
  it imports every module with a registry.
- **Computations rely on these checks** and do not repeat them. What a version
  of IIT accepts is listed once, in the `compatible_*` attributes of its class.
  Only values that come from elsewhere are checked where they are used, with
  `constraints.incompatibility`: measures given to a call (`formalism._queries.find_mip`)
  and the `background_conditioning` given to a system
  (`iit3._check_active_version`). `validate_config=False` turns these off too.
- **Errors.** `ConfigurationError` (a `ValueError`) naming the option. A name
  that nothing is registered under raises its subclass `UnregisteredValueError`,
  which lists the registered names. If an option is renamed or removed, add it
  to `_former_names.py`, so that the error says what to write instead.
- **Registries are read at the time of the write**, so an entry registered
  after import can be selected. They are in modules that import `pyphi.conf`, so
  they are imported inside the check. A new option of this kind gets
  `registries=`, not a list of names. The disk cache of results and the parallel
  workers use the same declaration.

## Configuration files

- `pyphi_config.yml` in the working directory is applied at the end of
  `import pyphi`, when the registries can be imported. It has one line per
  option.
- An empty file, or one with only comments, sets nothing.
- Anything wrong with a file raises `ConfigurationError` naming the file: a
  YAML syntax error (with its line and column), a file that is not a mapping,
  an unknown option, and a value that an option rejects. The configuration is
  left unchanged.
