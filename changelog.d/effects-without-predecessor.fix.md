With `validate_system_states=False`, `System.effect_repertoire` now also works in a
state that no state leads to. It raised an error, although effects don't depend on
the past.
