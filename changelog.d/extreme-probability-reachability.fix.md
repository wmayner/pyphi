Fix false reachability errors for rare but possible events. PyPhi now checks
for a common predecessor without multiplying tiny probabilities. Bayesian
marginalization tracks exponents on underflow and delays normalization through
the weighted sum. Binary background averages near
the subnormal range can use integer arithmetic on compact or streamed
factors. The 4,096-entry limit applies to each integer table. An unresolved
posterior raises `IntractableCauseInversionError`.
