import numpy as np

from pyphi import Substrate
from pyphi import System
from pyphi import examples
from pyphi.conf import config

# A random connectivity matrix leaves out connections. They are averaged over, which
# gives a network with few of them.
_NO_CM_VALIDATION = {"validate_connectivity": False, "welcome_off": True}


def test_substrate_fingerprint_ignores_labels():
    s = examples.basic_substrate()
    relabeled = Substrate(s.tpm, unit_labels=("X", "Y", "Z"))
    assert relabeled == s  # same math
    assert s._fingerprint == relabeled._fingerprint


def test_fingerprint_is_32_bytes_and_deterministic():
    s = examples.basic_substrate()
    assert len(s._fingerprint) == 32
    assert s._fingerprint == examples.basic_substrate()._fingerprint


def test_system_fingerprint_ignores_labels_but_tracks_state_and_cut():
    from pyphi.direction import Direction
    from pyphi.models.partitions import DirectedBipartition

    base = examples.basic_substrate()
    relabeled = Substrate(base.tpm, unit_labels=("X", "Y", "Z"))
    s1 = System(base, (0, 0, 0))
    s2 = System(relabeled, (0, 0, 0))
    assert s1._fingerprint == s2._fingerprint  # label-free

    s_other_state = System(base, (1, 0, 0))
    assert s1._fingerprint != s_other_state._fingerprint

    s_cut = System(
        base, (0, 0, 0), partition=DirectedBipartition(Direction.CAUSE, (0,), (1, 2))
    )
    assert s1._fingerprint != s_cut._fingerprint


def test_system_fingerprint_tracks_the_background():
    def fingerprint(**background):
        return System(
            examples.basic_substrate(), (1, 0, 0), subset=(0, 1), **background
        ).fingerprint

    prints = [
        fingerprint(),
        fingerprint(external_indices=()),
        fingerprint(background_state=(1, 0, 1)),
        fingerprint(background_conditioning="CONDITION_CURRENT_STATE"),
    ]
    assert len(set(prints)) == len(prints)


def test_equivalent_systems_share_fingerprint_and_phi():
    s1 = examples.basic_system()
    s2 = examples.basic_system()  # re-constructed, distinct object
    assert s1 is not s2
    assert s1._fingerprint == s2._fingerprint
    assert s1.sia().phi == s2.sia().phi


# ---- Hypothesis soundness invariants ----

from hypothesis import given  # noqa: E402
from hypothesis import settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from test.hypothesis_utils import example_budget  # noqa: E402


@st.composite
def _small_substrate_arrays(draw):
    n = draw(st.integers(min_value=2, max_value=3))
    rows = 2**n
    tpm = np.array(
        draw(
            st.lists(
                st.lists(
                    st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
                    min_size=n,
                    max_size=n,
                ),
                min_size=rows,
                max_size=rows,
            )
        )
    )
    cm = np.array(
        draw(
            st.lists(
                st.lists(st.integers(0, 1), min_size=n, max_size=n),
                min_size=n,
                max_size=n,
            )
        )
    )
    return tpm, cm


@settings(max_examples=example_budget(150), deadline=None)
@given(_small_substrate_arrays())
def test_relabeling_collides_and_agrees(arrays):
    tpm, cm = arrays
    n = cm.shape[0]
    labels = tuple("PQRST"[:n])
    aliased_space = tuple(tuple(f"s{j}" for j in range(2)) for _ in range(n))
    with config.override(**_NO_CM_VALIDATION):
        base = Substrate(tpm, cm)
        relabeled = Substrate(tpm, cm, unit_labels=labels, state_space=aliased_space)
    # Relabeling (node names + state-label strings) never changes the math.
    assert base == relabeled
    assert base._fingerprint == relabeled._fingerprint


@settings(max_examples=example_budget(150), deadline=None)
@given(_small_substrate_arrays(), _small_substrate_arrays())
def test_math_difference_separates(a, b):
    with config.override(**_NO_CM_VALIDATION):
        sa = Substrate(*a)
        sb = Substrate(*b)
    # Equal value identity <=> equal fingerprint (no false sharing or splitting).
    if sa == sb:
        assert sa._fingerprint == sb._fingerprint
    else:
        assert sa._fingerprint != sb._fingerprint


def test_fingerprint_separates_dependence_structure():
    """Factors with identical flat bytes but different shapes (different
    dependence structure) must not share a fingerprint. Otherwise the disk cache
    would return the results of another substrate."""
    from pyphi.core.tpm.factored import FactoredTPM

    flat = np.array([0.9, 0.1, 0.2, 0.8])
    with config.override(**_NO_CM_VALIDATION):
        # Each node depends on node 0 vs. each node depends on node 1.
        a = Substrate.from_factored(FactoredTPM([flat.reshape(2, 1, 2)] * 2))
        b = Substrate.from_factored(FactoredTPM([flat.reshape(1, 2, 2)] * 2))
    assert a != b
    assert a._fingerprint != b._fingerprint
