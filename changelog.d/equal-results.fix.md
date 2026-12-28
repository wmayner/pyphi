Two results of `analyze_trajectory` for networks with different unit labels are no longer
equal. The results of `sweep`, `analyze_trajectory`, `landscape_section`, `perturb`,
`optimize`, `estimate_substrate` and `phi_posterior` are now all compared in the same way:
by every attribute except `provenance`, and by the settings that affect computed values.
