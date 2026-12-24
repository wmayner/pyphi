Binary state-by-state TPMs now share balanced partial sums across units.
Both OFF and ON probabilities are summed directly, reducing rounding error
on nearly deterministic inputs and speeding up conversion.
