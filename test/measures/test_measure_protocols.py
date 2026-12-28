"""The kinds of measure, which the parameters of a function determine."""

import pytest

from pyphi import measures
from pyphi.measures import distribution
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.measures.protocols import satisfies_distribution_measure

GID = "GENERALIZED_INTRINSIC_DIFFERENCE"


@pytest.mark.parametrize("name", list(distribution.distribution_measures))
def test_a_distribution_measure_is_of_no_other_kind(name):
    measure = distribution.distribution_measures[name]
    assert satisfies_distribution_measure(measure)
    assert not satisfies_composite_measure(measure)


@pytest.mark.parametrize("name", list(distribution.composite_measures))
def test_a_composite_measure_is_of_no_other_kind(name):
    measure = distribution.composite_measures[name]
    assert satisfies_composite_measure(measure)
    assert not satisfies_distribution_measure(measure)


def _two_distributions(p, q):
    return 0.0


def _other_names(x, y):
    return 0.0


def _short_names(forward, partitioned, selectivity, state=None):
    return 0.0


@pytest.mark.parametrize(
    ("registry", "measure", "expected"),
    [
        (distribution.distribution_measures, _other_names, r"\['p', 'q'\]"),
        (distribution.composite_measures, _two_distributions, "'forward_repertoire'"),
        # PyPhi passes the repertoires of a composite measure as keyword arguments,
        # so a measure with other names could be registered but not evaluated.
        (distribution.composite_measures, _short_names, "'forward_repertoire'"),
    ],
)
def test_a_measure_with_other_parameters_cannot_be_registered(
    registry, measure, expected
):
    with pytest.raises(TypeError, match=expected):
        registry.register("OTHER_PARAMETERS")(measure)
    assert "OTHER_PARAMETERS" not in registry


def test_registering_a_measure_again_replaces_its_properties():
    registry = type(measures.ces.measures)("measures", ("p", "q"))
    registry.register("NAME", asymmetric=True)(_two_distributions)
    assert registry["NAME"].name == "NAME"
    assert registry["NAME"].asymmetric
    registry.register("NAME")(_two_distributions)
    assert not registry["NAME"].asymmetric


def test_only_intrinsic_information_limits_phi_s():
    """φₛ is limited by the intrinsic information of the system's state under this
    measure only (Mayner et al. 2026, Eq. 23). Partitions are still scored with the
    generalized intrinsic difference."""
    ii = distribution.composite_measures["INTRINSIC_INFORMATION"]
    gid = distribution.composite_measures[GID]
    assert ii.applies_intrinsic_information_requirement
    assert ii.partition_measure is gid
    assert not gid.applies_intrinsic_information_requirement
    assert gid.partition_measure is None
