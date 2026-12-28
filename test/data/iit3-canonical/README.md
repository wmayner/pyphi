# Reference values for IIT 3.0

The tests compare PyPhi 2.0 with these values. They are the ones that PyPhi 1.2.0 gives,
while the results in `test/data/golden/v1/` are those of PyPhi 2.0 itself.

| File | System | Φ |
|---|---|---|
| `basic_sia_phi_canonical.json` | `examples.basic_substrate()` in state (1, 0, 0) | 2.3125 |
| `basic_tri_sia_phi_canonical.json` | the same, with wedge tripartitions of the mechanisms | 2.520833 |
| `rule110_sia_phi_canonical.json` | `examples.rule110_substrate()` in state (1, 0, 1) | 1.100015 |
| `grid3_sia_phi_canonical.json` | `examples.grid3_substrate()` in state (1, 0, 0) | 0.020341 |
| `background_conditioning_oracle.json` | units A and B of a noisy OR network, with C in the background; the basic network and its pairs of units | 0.72 for A and B |

If several purviews or partitions of a mechanism have the same φ, the file for the basic
network can have another one than PyPhi 1.2.0.

`test/integration/test_golden_regression.py` reads the first four files, and
`test/integration/test_background_conditioning_oracle.py` the last. To compute the values
again, install PyPhi 1.2.0 in an environment of its own.
`scripts/gen_iit3_emd_oracle.py` is for the basic network, rule 110 and the grid, and
`scripts/gen_iit3_background_oracle.py` for the last file. PyPhi 1.2.0 uses wedge
tripartitions if its setting `PARTITION_TYPE` is `"TRI"`.

## Background units

For causes, PyPhi 1.2.0 holds the units outside the system in their current state, while
IIT 4.0 averages them over their past states, given the current one (Albantakis et al.
2023, Eq. 4). The last file has a cause repertoire for which this makes a difference:
(0.1, 0.9) and (0.406, 0.594). PyPhi 2.0 has the setting `background_conditioning` for it.

## The basic network is not the one in the papers

In the example of Oizumi et al. (2014) and Mayner et al. (2018), B is the AND of A and C,
and Φ is 1.917. In the basic network B copies C, and Φ is 2.3125. For the network of the
papers, `examples.iit3_2014_fig4_substrate()`, PyPhi 1.2.0 and 2.0 both give 1.917, and
`test/integration/test_paper_reproduction.py` checks it.
