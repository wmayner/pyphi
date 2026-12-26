"""Small independent witnesses for domain-specific errors in IIT calculations."""

from itertools import combinations
from itertools import permutations
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from pyphi import convert
from pyphi import distribution
from pyphi import relations
from pyphi import resolve_ties
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _lagrangian_mip
from pyphi.formalism.iit4 import _product_bounds
from test.conftest import IIT_4_CONFIG


def test_normalize_by_total_mass():
    mass = np.array([[1, 3], [4, 8]])
    np.testing.assert_array_equal(distribution.normalize(mass), mass / 16)
    zero = np.zeros((2, 3))
    assert distribution.normalize(zero) is zero


def test_marginal_retains_unit_positions():
    rep = np.array([[[1, 2, 3]], [[4, 5, 1]]]) / 16
    np.testing.assert_array_equal(
        distribution.marginal(rep, 0), np.array([6, 10])[:, None, None] / 16
    )
    np.testing.assert_array_equal(
        distribution.marginal(rep, 2), np.array([5, 7, 4])[None, None, :] / 16
    )


def test_first_unit_varies_fastest():
    rep = np.array([[[1, 2, 3]], [[4, 5, 1]]]) / 16
    np.testing.assert_array_equal(
        distribution.flatten(rep), np.array([1, 4, 2, 5, 3, 1]) / 16
    )
    np.testing.assert_array_equal(
        distribution.flatten(rep, big_endian=True), np.array([1, 2, 3, 4, 5, 1]) / 16
    )
    assert distribution.flatten(None) is None
    assert convert.state2le_index((1, 0, 0)) == 1
    assert convert.state2le_index((0, 1, 1)) == 6


def test_signed_losses_before_clipping():
    with IIT_4_CONFIG:
        result = _kernels.integrated_information(0.25, 0.5, np.array([1.0, 0.5, 0.125]))
        np.testing.assert_array_equal(result, [-0.25, 0.0, 0.5])


def test_assignment_must_split_the_mechanism():
    # Each positive slot denotes a distinct source block. A single nonempty
    # block receiving all targets leaves the cause mechanism intact.
    for size in range(1, 4):
        for slots in product(range(3), repeat=size):
            assert _lagrangian_mip._legal_assignment(slots, cause=False)
            valid = len(set(slots)) > 1 or 0 in slots
            assert _lagrangian_mip._legal_assignment(slots, cause=True) == valid


def test_exact_product_requires_every_significand_bit():
    exact = _product_bounds._exact_intact_product
    # Integer numerators of the reduced products have 53 and 54 bits.
    a = (2**53 - 1) / 2**53
    b = (2**52 - 1) / 2**52
    assert exact(np.array([0.5, a]), a / 2)
    assert not exact(np.array([0.5, a]), 0.5)
    assert not exact(np.array([0.75, b]), 0.75 * b)
    assert not exact(np.array([0.0, 0.25]), 0.0)


def test_relation_maximum_from_intersections():
    # Enumerate ordinary sets independently of mask arithmetic, both pair
    # orders and every prefix used when seeding a partial search.
    items = [({0, 2}, 0.25), ({0, 1, 2}, 0.375), ({1}, 0.125), ({3}, 0.75)]
    with IIT_4_CONFIG:
        maximum = relations._max_phi_from_bitmasks
        assert maximum([], [], []) == 0
        for order in permutations(items):
            masks = [sum(2**u for u in units) for units, _ in order]
            densities = [d for _, d in order]
            for prefix in range(len(items) + 1):
                expected = max(
                    [0.125]
                    + [
                        len(a & b) * min(x, y)
                        for (i, (a, x)), (_, (b, y)) in combinations(enumerate(order), 2)
                        if i < prefix
                    ]
                )
                assert (
                    maximum(
                        masks,
                        densities,
                        [SimpleNamespace(phi=0.125)],
                        seed_prefix=prefix,
                    )
                    == expected
                )
            assert maximum(masks, densities, []) == 0.5


def test_float_extremum_alone_selects_tolerant_comparison():
    # The extremum can be supplied separately from the key sequence.
    keys = [10**15, 10**15 + 1]
    with IIT_4_CONFIG:
        tied = resolve_ties._tied_with_extremum(("a", "b"), keys, float(min(keys)))
        assert tied == ("a", "b")


@pytest.mark.parametrize("key", [1.0, 1])
def test_tie_resolution_rejects_misaligned_keys(key):
    with pytest.raises(ValueError), IIT_4_CONFIG:
        resolve_ties._tied_with_extremum(["a", "b"], [key], key)
