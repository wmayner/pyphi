The time that `pyphi.estimate_analysis` gives (`estimated_seconds`) is now usually right
within a factor of three. It used to be much too high: 30 minutes for the structure of
eight fully connected units, for example, which takes about 75 seconds. The card of an
estimate shows the time. `system_partition_seconds`, `specified_state_seconds` and
`distinction_seconds` have the time of each step. The last one replaces
`distinction_units`.
