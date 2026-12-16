Dense cause and effect repertoires now raise `ValueError` above 2²⁴
entries, including expanded and partitioned distributions. This prevents
large allocations on sparse substrates. To evaluate a single forward
probability without building the full distribution, use
`System.forward_probability`.
