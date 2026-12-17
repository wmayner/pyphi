Fixed a crash during concurrent first reads, macro history replay with
reordered labels, and loading under a different IIT preset.
Saved analyses now share one system analysis, preserve ordered
ties and nonfinite scientific values, and store shared repertoires and
distinctions once. Estimator provenance is protected from edits through copies.
Sweep and campaign exports preserve missing results alongside scalar values.
The reader warns when an older JSON file cannot distinguish NaN from `None`.
New files require a reader supporting format version 3. Versions 1 and 2
remain readable. Missing provenance and normalized repertoire values without
a recorded rule stay unknown. Recompute older results if you need alternatives
the original writer omitted.
