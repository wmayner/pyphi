from unittest.mock import patch

import pytest

from pyphi.registry import InstanceRegistry
from pyphi.registry import Registry


def test_registry():
    registry = Registry()

    assert "DIFF" not in registry
    assert len(registry) == 0

    @registry.register("DIFF")
    def difference(a, b):
        return a - b

    assert "DIFF" in registry
    assert len(registry) == 1
    assert registry["DIFF"] == difference

    with pytest.raises(KeyError):
        registry["HEIGHT"]


@pytest.mark.parametrize("kind", [Registry, InstanceRegistry])
def test_membership_skips_missing_name_diagnostics(kind):
    # Measure resolution routinely probes several registries per call.
    registry = kind()
    with patch.object(registry, "all", wraps=registry.all) as listing:
        assert "ABSENT" not in registry
        listing.assert_not_called()
        with pytest.raises(KeyError, match="ABSENT"):
            registry["ABSENT"]
        listing.assert_called_once_with()
