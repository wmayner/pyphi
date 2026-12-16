State overrides and restricted states in system queries now use zero-based
positions in each unit's alphabet. An invalid position raises an error even
when that input has no effect. Booleans denote 0 and 1, including when
replaying a specified state. Stateful information distances follow the given
purview order. System construction still accepts alphabet labels.

IIT 3.0 partition scores now display and serialize when a distance takes
a state index. The index selects the distance entry. Only a supplied
`StateSpecification` is saved as the result's specified state.
