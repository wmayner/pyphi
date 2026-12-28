`are_structures_isomorphic` and `structure_signature` give the same answer whether the
relations of a structure are listed (`relation_computation="CONCRETE"`) or not. Before, two
equal structures counted as different if only one of them listed its relations.
`are_structures_isomorphic` no longer has the option `state_relabeling`, and
`structure_signature` no longer renames units; use `ces.relabel` for this.
