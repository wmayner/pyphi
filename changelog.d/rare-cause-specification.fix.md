Starting from the stored cause factors, preserve the specified cause and its intrinsic information when averaging
over inputs or multiplying likelihoods would erase a possible state.
System cuts retain the likelihood ratio even if both probabilities
underflow. A mechanism partition that needs a positive likelihood below
the smallest normal float now reports `FloatingPointError` consistently.
