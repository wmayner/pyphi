import pytest

import pyphi
from pyphi import Direction
from pyphi.measures.distribution import hamming_emd

from .conftest import IIT_3_CONFIG
from .conftest import skip_if_no_emd_backend


@pytest.mark.emd
@skip_if_no_emd_backend
@IIT_3_CONFIG
def test_three_unit_cause_info_and_distinction(s):
    """Both IIT 3.0 queries exercise the packaged three-unit ground metric."""
    assert s.cause_info((0, 1), (0, 1, 2)) == 1.0
    assert s.distinction((0, 1, 2)).phi == 0.5


@pytest.mark.emd
@skip_if_no_emd_backend
@IIT_3_CONFIG
def test_cause_info(s):
    mechanism = (0, 1)
    purview = (0, 2)
    answer = hamming_emd(
        s.cause_repertoire(mechanism, purview),
        s.unconstrained_repertoire(Direction.CAUSE, purview),
    )
    assert s.cause_info(mechanism, purview) == answer


@pytest.mark.emd
@skip_if_no_emd_backend
@IIT_3_CONFIG
def test_effect_info(s):
    mechanism = (0, 1)
    purview = (0, 2)
    answer = hamming_emd(
        s.effect_repertoire(mechanism, purview),
        s.unconstrained_repertoire(Direction.EFFECT, purview),
    )
    assert s.effect_info(mechanism, purview) == answer


@pytest.mark.emd
@skip_if_no_emd_backend
@IIT_3_CONFIG
def test_cause_effect_info(s):
    mechanism = (0, 1)
    purview = (0, 2)
    answer = min(s.cause_info(mechanism, purview), s.effect_info(mechanism, purview))
    assert s.cause_effect_info(mechanism, purview) == answer


@pytest.mark.parametrize("query", ["cause_info", "effect_info", "cause_effect_info"])
def test_info_queries_reject_an_unknown_keyword(s, query):
    with pytest.raises(TypeError, match="bogus"):
        getattr(s, query)((0, 1), (0, 2), bogus=1)


@pytest.mark.parametrize("query", ["cause_info", "effect_info", "cause_effect_info"])
def test_info_queries_name_the_iit4_quantities_outside_iit3(s, query):
    with (
        pyphi.config.override(**pyphi.iit4_2026),
        pytest.raises(TypeError, match=r"IIT 3\.0 quantity.*System\.mic\(\)"),
    ):
        getattr(s, query)((0, 1), (0, 2))


@pytest.mark.emd
@skip_if_no_emd_backend
@pytest.mark.parametrize("query", ["cause_info", "effect_info", "cause_effect_info"])
def test_info_queries_run_under_iit3(s, query):
    with pyphi.config.override(**pyphi.iit3):
        value = getattr(s, query)((0, 1), (0, 2))
    assert value >= 0


@pytest.mark.parametrize("query", ["cause_info", "effect_info", "cause_effect_info"])
def test_info_queries_take_an_explicit_measure_under_iit4(s, query):
    """An explicit distance defines the quantity under any version of IIT, by
    name or as a measure."""
    from pyphi.core import repertoire_algebra as ra
    from pyphi.measures.distribution import resolve_mechanism_measure

    with pyphi.config.override(**pyphi.iit4_2026):
        kld = resolve_mechanism_measure("KLD")
        by_name = getattr(s, query)((0, 1), (0, 2), repertoire_distance="KLD")
        by_measure = getattr(s, query)((0, 1), (0, 2), repertoire_distance=kld)
        direct = getattr(ra, query)(s, (0, 1), (0, 2), repertoire_distance=kld)
    assert by_name == by_measure == direct


def test_info_queries_reject_an_unknown_measure_name(s):
    with pytest.raises(ValueError, match="NOT_A_MEASURE"):
        s.cause_info((0, 1), (0, 2), repertoire_distance="NOT_A_MEASURE")
