`Campaign.collect(partial=True)` returns every result that was computed, also those
of tasks in which something else failed. An error in one mechanism no longer stops
the other mechanisms of its task. `ScopeReport.missing_groups` lists the mechanisms
that were not completed, such as `"mechanism:(0, 1)"`, instead of groups of tasks.
