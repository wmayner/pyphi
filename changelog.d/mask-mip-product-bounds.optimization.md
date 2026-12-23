Added a binary64 product-interval complete-cut screen
(`pyphi.formalism.iit4._product_bounds`) invoked when the binary mask mechanism
MIP search (`11–16` sources × `4–16` targets) exceeds its candidate budget under
a tie strategy starting with `("NORMALIZED_PHI", "NEGATIVE_PHI")`. On crowded
near-uniform and equal-rate tables where the complete cut uniquely maximizes raw
φ with a zero normalized margin, this certifies the exact unique winner and zero
margin without triggering `MechanismFallbackWarning` or exhaustive enumeration
(resolving 460 of 930 stress-grid deferrals and 56 of 70 public deferrals).
