"""Compare analytical counts, face counts and strength with exact enumeration."""

import math

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi.relations import AnalyticalRelations
from test.hypothesis_utils import example_budget
from test.relations.oracle import Oracle
from test.relations.oracle import make_distinctions
from test.relations.oracle import mechanisms


@st.composite
def distinction_specs(draw):
    """Small enough to enumerate every nonempty subset and all its faces."""
    side = st.dictionaries(st.integers(0, 2), st.integers(0, 1), min_size=1)
    # Repeated strengths induce ties. A wide exponent range exercises scaling.
    strength = st.one_of(
        st.sampled_from([0.25, 0.5, 1.0]), st.integers(-200, 200).map(lambda k: 2.0**k)
    )
    return [
        (mechanism, draw(strength), draw(side), draw(side))
        for mechanism in mechanisms(draw(st.integers(1, 5)), n_units=3)
    ]


@settings(max_examples=example_budget(30), deadline=None)
@given(distinction_specs())
def test_analytical_relations_match_every_face(specs):
    distinctions = make_distinctions(specs, n_units=3)
    reference = Oracle(distinctions)
    actual = AnalyticalRelations(distinctions)
    assert actual.num_relations() == reference.num_relations()
    assert actual.num_faces() == reference.num_faces()
    assert math.ldexp(*actual.sum_phi_scaled()) == float(reference.sum_phi())
    for degree in range(1, len(specs) + 1):
        assert actual.num_relations_of_degree(
            degree
        ) == reference.num_relations_of_degree(degree)
