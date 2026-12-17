One-step macro units on large binary substrates now keep the joint
posterior on their own background inputs. This avoids expanding unused
inputs until after rounding. Adding unrelated macro units no longer
disables the check for small positive probabilities in cases where
`MacroSystem.from_micro` could reject a reachable state. Wider one-step
products can be recomputed in blocks from the stored probabilities.
The posterior calculation still has a limit on intermediate table sizes.
