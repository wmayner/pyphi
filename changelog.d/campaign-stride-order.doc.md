The campaign guide explains why `ordering="bottleneck_first"` can increase
the work on sparse substrates. The IIT 4.0 runner evaluates a reordered
stride in full so the merge can apply the early stop in the original order.
