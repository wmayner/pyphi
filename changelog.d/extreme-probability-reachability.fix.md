Fix false reachability errors for rare but possible events. PyPhi now checks
for a common predecessor without multiplying tiny probabilities. Bayesian
marginalization tracks exponents on underflow and delays normalization through
the weighted sum. For small systems, micro and macro background averages near
the rounding boundary between zero and the smallest positive binary64 value
use integer arithmetic. This last check covers at most 4,096 input and output
combinations and cannot recover information lost in earlier time steps.
