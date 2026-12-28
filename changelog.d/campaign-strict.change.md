Removed the argument `strict` of `Campaign.sweep`, `Campaign.ces` and `Campaign.map`. If tasks take
longer than `warn_above`, there is a warning, and `plan.warnings` contains it too.
