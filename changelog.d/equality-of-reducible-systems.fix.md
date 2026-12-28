The structure of a system with φₛ = 0 now equals its copy with the units in another order,
as it already did if φₛ > 0. The search stops at the first partition that shows that φₛ is
0, and which one that is depends on the order of the units. So `ces.relabel(...) == other`
was `False` for 73 of 247 random systems with φₛ = 0, although nothing differed that belongs to
the system. If φₛ is 0 in both, the partition and the values that were computed over it are
no longer compared.
