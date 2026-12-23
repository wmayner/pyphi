Added compact, canonically ordered, lazily iterable ``partition_ties``
(``pyphi.models._lazy_ties.PartitionTieSequence`` and ``MappedMiceTieSequence``)
and exact-zero family certification in ``pyphi.formalism.iit4._product_bounds``,
preserving the complete mathematical tie set in exact ``all_joint_partitions``
order with arbitrary-precision ``.size``, $O(\mathrm{poly}(m + p))$ random
access/ranking, $O(m + p)$ ``diff`` checks, and compact Format 4 serialization.
Resolves all remaining precision-13 deferrals on the binary mask MIP stress
grid (``294 → 0``) and public benchmark suite (``70 → 0``) without changing
selection semantics.
