Settings are checked when they change, and computations no longer check them a second
time. `validate_config=False` therefore turns off every such check: IIT 3.0 with
`system_partition_scheme="DIRECTED_SET_PARTITION"`, for example, used to raise an
error when the computation started, and is now computed. `config.install_snapshot`
checks the settings too. A misspelled `system_phi_measure` or `specification_measure`
is also an error under IIT 3.0, which does not use them. A measure that is given to a
call and that the version of IIT does not have always raises
`MeasureNotCompatibleError`. The function `pyphi.conf.constraints.register_constraint`
and the `check_*` functions of `pyphi.formalism.base` are removed.
