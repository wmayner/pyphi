Added `pyphi.formalism.iit4.bounds.system_effect_perturbation_upper_bound()`,
an `O(m²)` certified upper bound on system integrated information φₛ derived
from the current and single-bit-flipped rows of the effective effect TPM.
Integrated the bound into certified pruning (`prune="certified"`) in
`pyphi.macro` search drivers, tightening ceilings on weakly coupled systems
under IIT 4.0 (2026) and enabling certified pruning under IIT 4.0 (2023) with
`DIRECTED_SET_PARTITION`.
