"""FactoredTPM storage ownership: stored factors are read-only and immune
to post-construction mutation of the caller's arrays."""

import numpy as np
import pytest

from pyphi.core.tpm.factored import FactoredTPM
from pyphi.substrate import Substrate


def _uniform_factors():
    """Two binary nodes, each factor shape (2, 2, 2), uniform outputs."""
    return np.full((2, 2, 2), 0.5), np.full((2, 2, 2), 0.5)


def test_writable_input_is_copied_and_frozen():
    f0, f1 = _uniform_factors()
    tpm = FactoredTPM([f0, f1])
    before = tpm.factor(0).copy()
    h = hash(tpm)
    f0[...] = 0.9  # caller mutates their own array after construction
    assert np.array_equal(tpm.factor(0), before)
    assert hash(tpm) == h
    assert not tpm.factor(0).flags.writeable
    assert f0.flags.writeable, "the caller's own array must stay writable"


def test_non_float64_input_is_frozen_and_detached():
    f0 = np.zeros((2, 2, 2), dtype=int)
    f0[..., 0] = 1
    f1 = np.zeros((2, 2, 2), dtype=int)
    f1[..., 1] = 1
    tpm = FactoredTPM([f0, f1])
    f0[...] = 7
    assert not tpm.factor(0).flags.writeable
    assert tpm.factor(0).max() <= 1.0


def test_read_only_view_input_is_copied():
    """A read-only view (e.g. from broadcast_to) of a writable buffer must be
    copied: storing it would alias caller memory, so mutating the source
    after construction would change the stored factors and the hash."""
    src = np.array([[[0.9, 0.1]], [[0.2, 0.8]]])
    f0 = np.broadcast_to(src, (2, 2, 2))
    f1 = np.full((2, 2, 2), 0.5)
    tpm = FactoredTPM([f0, f1])
    assert not np.shares_memory(tpm.factor(0), src)
    before = tpm.factor(0).copy()
    h = hash(tpm)
    src[0, 0, :] = [0.0, 1.0]  # caller mutates the view's source
    assert np.array_equal(tpm.factor(0), before)
    assert hash(tpm) == h
    assert not tpm.factor(0).flags.writeable


def test_read_only_input_that_owns_its_memory_is_detached():
    """A read-only array that owns its memory can be made writable again by
    whoever holds it, so storing it would alias memory the caller can still
    change after the hash is taken."""
    f0, f1 = _uniform_factors()
    f0.flags.writeable = False
    f1.flags.writeable = False
    tpm = FactoredTPM([f0, f1])
    assert not np.shares_memory(tpm.factor(0), f0)
    before = tpm.factor(0).copy()
    h = hash(tpm)
    f0.flags.writeable = True
    f0[...] = 0.9
    assert np.array_equal(tpm.factor(0), before)
    assert hash(tpm) == h


@pytest.mark.parametrize("accessor", ["factor", "compact_factor"])
def test_stored_factors_cannot_be_made_writable(accessor):
    """Neither a returned factor nor the array that holds its memory accepts
    ``setflags(write=True)``; a read-only flag on an owning array would."""
    f0, f1 = _uniform_factors()
    tpm = FactoredTPM([f0, f1])
    stored = getattr(tpm, accessor)(0)
    owner = stored
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    for array in (stored, owner):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            array.setflags(write=True)
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0.9
    assert float(tpm.factor(0).max()) == 0.5


def test_factors_view_one_stable_object_per_unit():
    """``factor(i)`` is a view of the stored table, the same object each call."""
    tpm = FactoredTPM(list(_uniform_factors()))
    assert tpm.factor(0) is tpm.factor(0)
    assert np.shares_memory(tpm.factor(0), tpm.compact_factor(0))


def test_substrate_cannot_be_mutated_through_its_factor():
    """A substrate's cached fingerprint and its repertoires must describe the
    same TPM, so the factor a substrate hands out must not be changeable."""
    from pyphi import System

    sub = Substrate(np.array([[0.1], [0.9]]))
    factor = sub.tpm.factor(0)
    fingerprint = sub._fingerprint
    before = System(sub, (0,)).effect_repertoire((0,), (0,)).ravel().tolist()
    with pytest.raises(ValueError, match="WRITEABLE"):
        factor.setflags(write=True)
    system = System(sub, (0,))
    system.clear_caches()
    assert sub._fingerprint == fingerprint
    assert system.effect_repertoire((0,), (0,)).ravel().tolist() == before


def test_xarray_backend_factors_are_read_only():
    pytest.importorskip("xarray")
    f0, f1 = _uniform_factors()
    tpm = FactoredTPM([f0, f1], backend="xarray")
    assert not tpm.factor(0).flags.writeable
    f0[...] = 0.9
    assert float(tpm.factor(0).max()) == 0.5


def test_substrate_fingerprint_immune_to_caller_mutation():
    f0, f1 = _uniform_factors()
    sub = Substrate(marginals=[f0, f1])
    # Mutate before the (lazily cached) fingerprint is first computed: the
    # digest must reflect the values at construction, not the mutation.
    f0[...] = 0.9
    pristine = Substrate(marginals=[np.full((2, 2, 2), 0.5), np.full((2, 2, 2), 0.5)])
    assert sub._fingerprint == pristine._fingerprint
