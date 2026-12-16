Extend exact separable mechanism MIP search (`pyphi.formalism.iit4._separable_mip`
and `_mechanism_mip`) via direction-aware routing to support up to 10 source
units and 16 target units (`MAX_SOURCES = 10`, `MAX_TARGETS = 16`: up to 10
purview × 16 mechanism on cause, or 10 mechanism × 16 purview on effect),
cutting 2→11 exact cause/effect searches from `39.7–47.8 s` scalar fallback to
`14–16 ms` while preserving exact scores, ties, and margins.
