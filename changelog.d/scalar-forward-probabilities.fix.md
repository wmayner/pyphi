Evaluate a single forward probability from its per-unit factors without
building the full distribution. Both `System.forward_effect_probability`
and `System.forward_probability` honor a supplied `mechanism_state` on
effect queries, including inputs given in a different order.
