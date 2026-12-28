The card of `a.diff(b)` says in words what changed and names the units by their labels:
`distinction lost   AB` instead of `distinction_lost   (0, 1)`. Changes are listed in a fixed
order. For actual causation, the order used to differ from run to run. The `kind` and `key`
of each change are the same as before in `changes` and `to_pandas()`.

Values that are equal up to rounding error no longer count as changes: `delta_phi` is then
0, where it could be `1e-16`, and Φ is listed only if it differs. A relation between the
same distinctions in both structures is a `relation_changed` if its φ or purview differs.
Before, it was listed twice, as lost and as gained.
