"""Check the public CES against full 2023 fixtures and 2026 component counts.

The two presets give different structures for rule110. Its distinctions
vanish under the 2026 cap.
"""

from pathlib import Path

import pytest

from pyphi import config
from pyphi import serialize
from pyphi.conf import presets
from pyphi.examples import EXAMPLES
from test.conftest import IIT_4_CONFIG

DATA_PATH = Path(__file__).parents[1] / "data" / "phi_structure"

# (distinctions, relations) under the 2026 preset.
COUNTS = {
    "basic": (2, 1),
    "basic_noisy_selfloop": (2, 2),
    "iit3_2014_fig4": (4, 15),
    "iit3_2014_fig5a": (2, 3),
    "iit3_2014_fig5b": (1, 1),
    "grid3": (7, 39),
    "residue": (0, 0),
    "rule110": (0, 0),
    "rule154": (11, 121),
    "xor": (4, 15),
}

pytestmark = pytest.mark.parametrize("name", COUNTS)


def test_phi_structure_matches_golden(name):
    """Compare the complete 2023 structure with its serialized fixture."""
    with IIT_4_CONFIG, config.override(relation_computation="CONCRETE"):
        system = EXAMPLES["system"][name]()
        with (DATA_PATH / f"{name}.json").open() as f:
            assert system.ces() == serialize.load(f)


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
