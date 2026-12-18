System analyses now record the effective IIT version, measures, partition
scheme and background conditioning. Saved results use their recorded
precision for system-level truth tests, explanations and congruence.

A one-direction search given both specified states now uses only the
requested direction. Previously a tie could trigger a two-sided comparison
and turn a positive result into zero.

When overlapping candidates tie on φₛ, the complex search compares Φ using
each supplied system's partition, background settings and completed SIA.
Reconstructing candidates from their unit indices could change the winner.
Later rounds reuse the Φ values already computed for surviving candidates.

`System.ces()` checks precomputed results for incompatible scientific settings
and rejects distinctions filtered for another specified state. To reuse the
same mechanisms across tied states, pass the unfiltered collection from
`system.distinctions()`. Its settings and any filtering state survive saving
and loading. The lower-level IIT 4.0 structure builder also checks that
supplied relations refer to the resolved distinctions.

`Analysis.config` exposes the settings for replay with
`pyphi.config.override(analysis.config)`. For IIT 4.0, `Analysis.diff()`
reports both `delta_phi` and `delta_big_phi`. Both `System.distinctions()`
and `System.all_distinctions()` accept `formalism=`.
