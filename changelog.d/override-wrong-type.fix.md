`pyphi.config.override(iit="IIT_3_0")` is now an error, as the assignment
`pyphi.config.iit = "IIT_3_0"` is. It was ignored, so the analyses in the block used the
version of IIT that was active before. The same was true of `iit=pyphi.iit3`, of `None`
and of `actual_causation=`. Write `pyphi.config.override(**pyphi.iit3)` instead.
