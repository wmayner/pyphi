`pyphi.sweep`, `pyphi.landscape_section`, `pyphi.optimize`, `pyphi.phi_posterior`,
`pyphi.CESScope` and `pyphi.provenance.save_data` say what they expect if an argument has
the wrong type, for example a TPM instead of a substrate. The sizes in a scope must be
integers: `CESScope.up_to_order(2.5)` allowed mechanisms of 3 units.
