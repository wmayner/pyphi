The analysis of a mechanism over a purview, which `system.find_mip` returns, can no
longer be changed: assigning to an attribute raises an error, as for distinctions and
partitions. `to_dict()` gives all its attributes. If several partitions tie, each of the
analyses in `partition_ties` has the `partition_margin` 0; it used to be missing from
all but the first. Its constructor takes `signed_phi`, from which it derives `phi`.
