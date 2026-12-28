The cause and the effect of a distinction, which `system.mic` and `system.mie` also
return, are now themselves a `RepertoireIrreducibilityAnalysis`: the analysis of the
mechanism over the purview that was chosen. They have all its attributes, and the
attribute `ria`, which held the same analysis again, is gone. To make a cause or effect
from an analysis, call `MaximallyIrreducibleCause.from_analysis(analysis)` or
`MaximallyIrreducibleEffect.from_analysis(analysis)`. Causes, effects and specified
states can no longer be changed. If no other purview ties, `num_purview_ties` is 0 and
`purview_ties` holds only the cause or effect itself, also when there was no purview to
choose from; they used to be NaN and `None` then.
