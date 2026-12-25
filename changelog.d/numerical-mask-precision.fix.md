Vectorized equality and positivity now agree with scalar comparisons at
float32 tolerance boundaries. Equality handles extreme finite values and
zero tolerance without spurious floating-point exceptions.
