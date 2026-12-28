`pyphi.measures.distribution.intrinsic_information` works with `state=` for a repertoire
as PyPhi returns it, and `intrinsic_differentiation` accepts one, too. The state is an
index into the repertoire, with one entry for each unit. Without `state=`, both return the
value of every state. `pointwise_intrinsic_differentiation` is gone, because
`intrinsic_differentiation` now does the same.
