The presets `pyphi.iit4_2023` and `pyphi.iit4_2026` set `precision` to 13, and so does
`formalism=`. Results that use them no longer depend on a `precision` in `pyphi_config.yml`. To
change it together with a preset, leave out the asterisks:
`pyphi.config.override(pyphi.iit4_2023, precision=6)`.
