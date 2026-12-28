`CauseEffectStructure.relabel` now works for a structure whose `scope` names a
unit outside the system. It raised a `KeyError`. A new index without a label is
now an error at once, not when the result is printed.
