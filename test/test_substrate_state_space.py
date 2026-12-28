"""Tests for Substrate's state_space and alphabet= keyword parameters."""

from __future__ import annotations

import numpy as np
import pytest

import pyphi


def _k3_marginals():
    f = np.full((3, 3, 3), 1.0 / 3.0)
    return [f, f.copy()]


def test_substrate_default_state_space_binary() -> None:
    """Binary substrate via tpm= has default integer state_space."""
    joint = np.full((2, 2, 2), 0.5)
    sub = pyphi.Substrate(tpm=joint)
    assert sub.state_space == ((0, 1), (0, 1))


def test_substrate_state_space_uniform_string_labels() -> None:
    sub = pyphi.Substrate(marginals=_k3_marginals(), state_space=("LOW", "MID", "HIGH"))
    assert sub.state_space == (("LOW", "MID", "HIGH"), ("LOW", "MID", "HIGH"))


def test_substrate_state_space_per_node_heterogeneous() -> None:
    f_binary = np.full((2, 3, 2), 0.5)
    f_ternary = np.full((2, 3, 3), 1.0 / 3.0)
    sub = pyphi.Substrate(
        marginals=[f_binary, f_ternary],
        state_space=(("OFF", "ON"), ("LOW", "MID", "HIGH")),
    )
    assert sub.state_space == (("OFF", "ON"), ("LOW", "MID", "HIGH"))


@pytest.mark.parametrize(
    "state_space",
    [
        ["OFF", "ON"],
        np.array(["OFF", "ON"]),
        [["OFF", "ON"]] * 3,
        (["OFF", "ON"], ("OFF", "ON"), ["OFF", "ON"]),
        np.array([["OFF", "ON"]] * 3),
    ],
    ids=["list", "array", "lists", "mixed", "2d-array"],
)
@pytest.mark.parametrize("shape", [(8, 3), (2, 2, 2, 3)], ids=["2d", "multidimensional"])
def test_state_space_can_be_any_sequence(state_space, shape) -> None:
    sub = pyphi.Substrate(np.full(shape, 0.5), state_space=state_space)
    assert sub.state_space == (("OFF", "ON"),) * 3
    assert {type(label) for labels in sub.state_space for label in labels} == {str}


@pytest.mark.parametrize("alphabet", [3, [3, 3], np.array([3, 3])])
def test_a_2d_table_for_units_with_more_states_is_refused_with_the_right_forms(
    alphabet,
) -> None:
    for rows in (4, 9):
        with pytest.raises(ValueError, match="marginals="):
            pyphi.Substrate(np.full((rows, 2), 0.5), alphabet=alphabet)
    sub = pyphi.Substrate(marginals=_k3_marginals(), alphabet=alphabet)
    assert sub.state_space == ((0, 1, 2), (0, 1, 2))


def test_substrate_alphabet_shortcut() -> None:
    """alphabet=k is sugar for state_space=tuple(range(k))."""
    sub = pyphi.Substrate(marginals=_k3_marginals(), alphabet=3)
    assert sub.state_space == ((0, 1, 2), (0, 1, 2))


def test_substrate_alphabet_and_state_space_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match=r"alphabet.*state_space|state_space.*alphabet"):
        pyphi.Substrate(
            marginals=_k3_marginals(),
            alphabet=3,
            state_space=("L", "M", "H"),
        )


def test_substrate_alphabet_sizes_kwarg_removed() -> None:
    """alphabet_sizes is no longer a Substrate constructor kwarg."""
    joint = np.full((2, 2, 2), 0.5)
    with pytest.raises(TypeError):
        pyphi.Substrate(tpm=joint, alphabet_sizes=(2, 2))  # type: ignore[call-arg]


def test_substrate_state_space_delegates_to_factored_tpm() -> None:
    """Substrate.state_space is a delegated property."""
    sub = pyphi.Substrate(marginals=_k3_marginals(), state_space=("L", "M", "H"))
    assert sub.state_space == sub.factored_tpm.state_space


def test_system_state_as_labels_resolves_to_indices() -> None:
    """System(state=labels) resolves to System(state=int_indices) via state_space."""
    # 2 nodes, each with 3-state alphabet {"L", "M", "H"}
    sub = pyphi.Substrate(marginals=_k3_marginals(), state_space=("L", "M", "H"))
    # State has one entry per node (2), not per alphabet-size (3).
    sys_via_labels = pyphi.System(sub, state=("L", "M"))
    sys_via_indices = pyphi.System(sub, state=(0, 1))
    assert sys_via_labels.state == sys_via_indices.state


def test_numpy_integer_states_accepted_with_non_integer_labels():
    """States produced by numpy code (e.g. ``dynamics.simulate``) coerce as
    indices even when the alphabet labels are strings."""
    import numpy as np

    from pyphi import Substrate
    from pyphi import System

    rng = np.random.default_rng(0)
    substrate = Substrate(rng.random((2, 2, 2)), state_space=("lo", "hi"))
    state = tuple(np.array([0, 1]))
    system = System(substrate, state)
    assert system.state == (0, 1)
    assert all(type(s) is int for s in system.state)
