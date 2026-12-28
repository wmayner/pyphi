`distinction.mice(0)` returned `None`, although the methods of `System` accept the
integers 0 and 1 for `Direction.CAUSE` and `Direction.EFFECT`. It now returns the
cause. A loop over `sia.system_state`, which used to fail after the effect, now
says at once that the object can't be iterated.
