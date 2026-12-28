The estimate of an analysis includes the average over the previous states of the units
outside the system (`AnalysisEstimate.background_seconds`). For a small system in a network
with many connections, this can take longer than everything else. If the network is too
densely connected for this average, `pyphi.estimate_analysis` raises the same
`IntractableCauseInversionError` as the analysis.
