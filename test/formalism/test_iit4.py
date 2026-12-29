"""Count the distinctions and relations of the examples, and compute them twice."""

import pytest

from pyphi import config
from pyphi.conf import presets
from pyphi.examples import EXAMPLES

# (distinctions, relations) under the 2026 preset.
COUNTS = {
    "basic": (2, 1),
    "basic_noisy_selfloop": (2, 2),
    "iit3_2014_fig4": (4, 15),
    "iit3_2014_fig5a": (2, 3),
    "iit3_2014_fig5b": (1, 1),
    "grid3": (7, 39),
    "residue": (0, 0),
    "rule110": (4, 11),
    "rule154": (11, 121),
    "xor": (4, 15),
}


@pytest.mark.parametrize("name", COUNTS)
def test_ces_components_and_repeatability(name):
    with config.override(**presets.iit4_2026):
        system = EXAMPLES["system"][name]()
        result = system.ces()
        assert (len(result.distinctions), result.relations.num_relations()) == COUNTS[
            name
        ]
        for distinction in result.distinctions:
            assert set(distinction.mechanism) <= set(system.unit_indices)
        assert system.ces() == result
