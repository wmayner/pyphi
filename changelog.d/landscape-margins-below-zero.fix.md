Where φₛ = 0 in a landscape, `partition_margin` is the difference between the two lowest
signed values, which decide which partition is the minimum. It is missing if both are
negative. Until now it was 0 there, so `effectively_tied` was `True` and
`Perturbation.switch_distances["partition"]` was 0 although the partition could be far from
changing.
