`estimate_substrate` takes several recordings of the same units, also of different
lengths, as a list of arrays: `estimate_substrate([first, second], ...)`. A list of two
recordings of equal length was read as the states before and after each transition, so
that the estimate was wrong without an error. Give those as a tuple `(current, next)`,
because a list of these two arrays now stands for two recordings.
