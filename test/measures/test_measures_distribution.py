import numpy as np
import pytest

from pyphi.measures import distribution
from pyphi.measures.distribution import DistanceResult
from pyphi.utils import all_states
from test.conftest import skip_if_no_emd_backend

TEST_DATA = (
    (np.ones((2, 2, 2)) / 8, np.ones((2, 2, 2)) / 8),
    (np.array([[[1.0]], [[0.0]]]), np.array([[[0.25]], [[0.75]]])),
    (np.array([[[0.25]], [[0.75]]]), np.array([[[1.0]], [[0.0]]])),
    (np.array([[[0.25]], [[0.75]]]), np.array([[[0.75]], [[0.25]]])),
    (np.array([[[0.25]]]), np.array([[[0.75]]])),
    (np.array([[9, 12], [4, 5]]) / 30, np.ones(4).reshape((2, 2)) / 4),
    (np.ones(4).reshape((2, 2)) / 4, np.array([[9, 12], [4, 5]]) / 30),
    (np.array([0, 1.0]), np.array([0.5, 0.5])),
    (np.array([0.5, 0.5]), np.array([0, 1.0])),
    (np.array([0.0, 0.0]), np.array([0.0, 0.0])),
    (
        np.array(
            [
                0.60183152,
                0.09236264,
                0.94829783,
                0.3360443,
                0.36940628,
                0.18902953,
                0.00986186,
                0.35108897,
                0.29617025,
                0.19815334,
            ]
        ),
        np.array(
            [
                0.02444988,
                0.11994048,
                0.34864668,
                0.00275309,
                0.01829823,
                0.41558419,
                0.7682337,
                0.7468439,
                0.58376815,
                0.28925836,
            ]
        ),
    ),
    (
        np.array(
            [
                0.67061961,
                0.94509532,
                0.76696495,
                0.80548176,
                0.16206401,
                0.40453888,
                0.78306659,
                0.28769049,
                0.56400422,
                0.34757965,
            ]
        ),
        np.array(
            [
                0.31790194,
                0.04752617,
                0.55990994,
                0.96821618,
                0.63266059,
                0.36250555,
                0.94535072,
                0.76372157,
                0.39726735,
                0.90495261,
            ]
        ),
    ),
)


def test_suppress_np_warnings():
    @distribution.np_suppress()
    def divide_by_zero():
        np.ones((2,)) / np.zeros((2,))

    @distribution.np_suppress()
    def multiply_by_nan():
        np.array([1, 0]) * np.log(0)

    # Try and trigger an error:
    with np.errstate(divide="raise", invalid="raise"):
        divide_by_zero()
        multiply_by_nan()


def test_hamming_matrix():
    # fmt: off
    answer = np.array([
        [0, 1, 1, 2, 1, 2, 2, 3],
        [1, 0, 2, 1, 2, 1, 3, 2],
        [1, 2, 0, 1, 2, 3, 1, 2],
        [2, 1, 1, 0, 3, 2, 2, 1],
        [1, 2, 2, 3, 0, 1, 1, 2],
        [2, 1, 3, 2, 1, 0, 2, 1],
        [2, 3, 1, 2, 1, 2, 0, 1],
        [3, 2, 2, 1, 2, 1, 1, 0],
    ]).astype(float)
    # fmt: on
    assert np.array_equal(distribution._hamming_matrix((2, 2, 2)), answer)


@pytest.mark.parametrize("sizes", [(), (3,), (2, 3), (3, 2, 4)])
def test_hamming_matrix_counts_the_units_that_differ(sizes):
    states = np.array(list(all_states(sizes)), dtype=int)
    expected = (states[:, None] != states[None, :]).sum(axis=-1)
    assert np.array_equal(distribution._hamming_matrix(sizes), expected)


@pytest.mark.emd
@skip_if_no_emd_backend
@pytest.mark.parametrize("dtype", ["<f8", ">f8"])
def test_hamming_emd_supplies_native_solver_buffers(dtype, monkeypatch):
    """Three binary units require the transport solver even for balanced mass."""
    backend = distribution.EMD.ot
    solve = backend.emd2
    calls = []

    def checked(first, second, matrix, **kwargs):
        for array in (first, second, matrix):
            assert array.dtype == np.float64 and array.flags.c_contiguous
        calls.append(matrix.shape)
        return solve(first, second, matrix, **kwargs)

    monkeypatch.setattr(backend, "emd2", checked)
    p, q = np.zeros((2, 2, 2, 2), dtype=dtype)
    p[0, 0, 0] = 1
    q[0, 0, 0], q[1, 1, 1] = 0.25, 0.75
    # Three quarters of the mass moves a Hamming distance of three.
    assert distribution.hamming_emd(p, q) == 2.25
    assert calls == [(8, 8)]


@pytest.mark.emd
@skip_if_no_emd_backend
def test_large_hamming_emd_writes_no_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p, q = np.zeros((2, *[2] * 10))
    p[(0,) * 10] = q[(1,) * 10] = 1
    assert distribution.hamming_emd(p, q) == 10
    assert not list(tmp_path.iterdir())


@pytest.mark.emd
@skip_if_no_emd_backend
def test_hamming_emd_validates_distribution_shapes():
    a = np.ones((2, 2, 2)) / 8
    b = np.ones((3, 3, 3)) / 27
    with pytest.raises(ValueError):
        distribution.hamming_emd(a, b)


@pytest.mark.emd
@skip_if_no_emd_backend
@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                0.0,
                0.75,
                0.75,
                0.5,
                0.0,
                0.266667,
                0.266667,
                0.5,
                0.5,
                0.0,
            ],
            strict=False,
            # NOTE: The EMD as currently implemented requires the input to have a
            # size that is a power of 2, so we omit the last two tests in TEST_DATA
            # by not providing an expected value (using behavior of `zip`).
        )
    ),
)
def test_hamming_emd(pq, answer):
    assert np.allclose(distribution.hamming_emd(*pq), answer)


@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                0.0,
                1.5,
                1.5,
                1.0,
                0.5,
                0.4,
                0.4,
                1.0,
                1.0,
                0.0,
                3.64839424,
                3.4951311999999994,
            ],
            strict=False,
        )
    ),
)
def test_l1(pq, answer):
    assert np.allclose(distribution.l1(*pq), answer)


@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                0.0,
                0.8112781244591328,
                0.8112781244591328,
                0.0,
                0.18872187554086717,
                0.1317265875938649,
                0.1317265875938649,
                1.0,
                1.0,
                0.0,
                0.6621482247726478,
                0.5216594185459629,
            ],
            strict=False,
        )
    ),
)
def test_entropy_difference(pq, answer):
    result = distribution.entropy_difference(*pq)
    if np.isnan(answer):
        assert np.isnan(result)
    else:
        assert np.allclose(result, answer)


@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                0.0,
                2.0,
                float("inf"),
                0.7924812503605783,
                -0.3962406251802891,
                0.13172658759386474,
                0.1376866963458108,
                1.0,
                float("inf"),
                0.0,
                6.989064076830283,
                3.866290893689359,
            ],
            strict=False,
        )
    ),
)
def test_kld(pq, answer):
    assert np.allclose(distribution.kld(*pq), answer)


@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                0.0,
                0.7334585933443496,
                0.7334585933443496,
                0.0,
                0.10845859334434962,
                0.09979314351221324,
                0.09979314351221324,
                1.0,
                1.0,
                0.0,
                0.1833287731088058,
                1.7318178465283829,
            ],
            strict=False,
        )
    ),
)
def test_psq2(pq, answer):
    assert np.allclose(distribution.psq2(*pq), answer)


@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                0.0,
                4.0,
                float("inf"),
                1.717042709114586,
                -0.13208020839342968,
                0.09979314351221327,
                0.1209295836848425,
                1.0,
                float("inf"),
                0.0,
                38.83048445250753,
                8.277494548476637,
            ],
            strict=False,
        )
    ),
)
def test_mp2q(pq, answer):
    result = distribution.mp2q(*pq)
    if np.isnan(answer):
        assert np.isnan(result)
    else:
        assert np.allclose(result, answer)


@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                np.zeros((2, 2, 2)),
                np.array([[[2.0]], [[0.0]]]),
                np.array([[[-0.5]], [[float("inf")]]]),
                np.array([[[-0.39624063]], [[1.18872188]]]),
                np.array([[[-0.39624063]]]),
                np.array([[0.07891032, 0.27122876], [-0.12091875, -0.09749375]]),
                np.array([[-0.0657586, -0.16951798], [0.22672265, 0.14624063]]),
                np.array([0.0, 1.0]),
                np.array([float("inf"), -0.5]),
                np.array([0.0, 0.0]),
                np.array(
                    [
                        2.78134052,
                        -0.03481493,
                        1.36893856,
                        2.32927623,
                        1.60153595,
                        -0.21483757,
                        -0.06196741,
                        -0.38232538,
                        -0.28994143,
                        -0.10814048,
                    ]
                ),
                np.array(
                    [
                        0.72219888,
                        4.07682535,
                        0.3481759,
                        -0.21383711,
                        -0.31843438,
                        0.06402851,
                        -0.21277068,
                        -0.40522047,
                        0.28515812,
                        -0.47983323,
                    ]
                ),
            ],
            strict=False,
        )
    ),
)
def test_information_density(pq, answer):
    assert np.allclose(distribution.information_density(*pq), answer)


@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                0.0,
                2.0,
                float("inf"),
                1.18872188,
                -0.39624063,
                0.27122876204505514,
                0.22672264890212962,
                1.0,
                float("inf"),
                0.0,
                2.7813405239249747,
                4.07682535456649,
            ],
            strict=False,
        )
    ),
)
def test_intrinsic_difference(pq, answer):
    assert np.allclose(distribution.intrinsic_difference(*pq), answer)


@pytest.mark.parametrize(
    "pq,answer",
    list(
        zip(
            TEST_DATA,
            [
                0.0,
                2.0,
                float("inf"),
                1.18872188,
                0.39624063,
                0.27122876204505514,
                0.22672264890212962,
                1.0,
                float("inf"),
                0.0,
                2.7813405239249747,
                4.07682535456649,
            ],
            strict=False,
        )
    ),
)
def test_absolute_intrinsic_difference(pq, answer):
    assert np.allclose(distribution.absolute_intrinsic_difference(*pq), answer)


class TestDistanceResult:
    """Test suite for DistanceResult class and type preservation."""

    def test_distance_result_creation(self):
        """Test creating DistanceResult with auxiliary data."""
        dr = DistanceResult(0.5, method="EMD", direction="CAUSE", state=1)

        assert float(dr) == 0.5
        assert dr.method == "EMD"
        assert dr.direction == "CAUSE"
        assert dr.state == 1
        assert isinstance(dr, float)
        assert isinstance(dr, DistanceResult)

    def test_distance_result_repr(self):
        """Test DistanceResult string representation."""
        dr = DistanceResult(0.42, method="L1", direction="EFFECT")
        repr_str = repr(dr)
        assert "DistanceResult(0.42" in repr_str
        assert "method='L1'" in repr_str
        assert "direction='EFFECT'" in repr_str

    def test_distance_result_comparison(self):
        """Test DistanceResult comparison operations."""
        dr1 = DistanceResult(0.5, method="EMD", direction="CAUSE")
        dr2 = DistanceResult(0.3, method="L1", direction="EFFECT")
        dr3 = DistanceResult(0.5, method="KLD", direction="CAUSE")

        assert dr1 > dr2
        assert dr2 < dr1
        assert dr1 == dr3  # Equal values should be equal regardless of aux data
        assert dr1 >= dr3
        assert dr1 <= dr3

    def test_min_preserves_distance_result_type(self):
        """Test that min() preserves DistanceResult type and auxiliary data."""
        dr1 = DistanceResult(0.6, method="EMD", direction="CAUSE", partition="A|B")
        dr2 = DistanceResult(0.3, method="L1", direction="EFFECT", partition="AB|")

        result = min(dr1, dr2)

        assert isinstance(result, DistanceResult)
        assert float(result) == 0.3
        assert result.method == "L1"
        assert result.direction == "EFFECT"
        assert result.partition == "AB|"

    def test_max_preserves_distance_result_type(self):
        """Test that max() preserves DistanceResult type and auxiliary data."""
        dr1 = DistanceResult(0.6, method="EMD", direction="CAUSE", partition="A|B")
        dr2 = DistanceResult(0.3, method="L1", direction="EFFECT", partition="AB|")

        result = max(dr1, dr2)

        assert isinstance(result, DistanceResult)
        assert float(result) == 0.6
        assert result.method == "EMD"
        assert result.direction == "CAUSE"
        assert result.partition == "A|B"

    def test_min_with_generator_expression(self):
        """Test min() with generator expression (simulates original issue)."""
        distance_results = [
            DistanceResult(0.8, method="EMD", direction="CAUSE", partition="X|Y"),
            DistanceResult(0.2, method="L1", direction="EFFECT", partition="Y|Z"),
            DistanceResult(0.6, method="KLD", direction="CAUSE", partition="Z|X"),
        ]

        # Simulate: phi = min(integration[direction].phi for direction in directions)
        min_phi = min(dr for dr in distance_results)

        assert isinstance(min_phi, DistanceResult)
        assert float(min_phi) == 0.2
        assert min_phi.method == "L1"
        assert min_phi.direction == "EFFECT"
        assert min_phi.partition == "Y|Z"

    def test_mixed_types_with_plain_float(self):
        """Test behavior when mixing DistanceResult and a plain float."""
        dr = DistanceResult(0.7, method="KLD", direction="CAUSE")
        pf = 0.4

        # When the plain float wins, it stays a plain float.
        result_min = min(dr, pf)
        assert not isinstance(result_min, DistanceResult)
        assert type(result_min) is float
        assert float(result_min) == 0.4

        # When DistanceResult wins, it should remain DistanceResult
        result_max = max(dr, pf)
        assert isinstance(result_max, DistanceResult)
        assert float(result_max) == 0.7
        assert result_max.method == "KLD"

    def test_distance_result_copy(self):
        """Test DistanceResult copying preserves auxiliary data."""
        import copy

        dr = DistanceResult(0.42, method="EMD", direction="CAUSE", state=1)

        # Shallow copy
        dr_copy = copy.copy(dr)
        assert isinstance(dr_copy, DistanceResult)
        assert float(dr_copy) == 0.42
        assert dr_copy.method == "EMD"
        assert dr_copy.direction == "CAUSE"
        assert dr_copy.state == 1

        # Deep copy
        dr_deepcopy = copy.deepcopy(dr)
        assert isinstance(dr_deepcopy, DistanceResult)
        assert float(dr_deepcopy) == 0.42
        assert dr_deepcopy.method == "EMD"
        assert dr_deepcopy.direction == "CAUSE"
        assert dr_deepcopy.state == 1

    def test_distance_measure_functions_return_distance_result(self):
        """Test that distance measure functions return DistanceResult objects."""
        p = np.array([0.6, 0.4])
        q = np.array([0.3, 0.7])

        # Test L1
        result_l1 = distribution.l1(p, q)
        assert isinstance(result_l1, DistanceResult)
        assert hasattr(result_l1, "method")
        assert result_l1.method == "L1"

        # Test KLD
        result_kld = distribution.kld(p, q)
        assert isinstance(result_kld, DistanceResult)
        assert hasattr(result_kld, "method")
        assert result_kld.method == "KLD"
        assert hasattr(result_kld, "asymmetric")
        assert result_kld.asymmetric

        # Test entropy difference
        result_entropy = distribution.entropy_difference(p, q)
        assert isinstance(result_entropy, DistanceResult)
        assert hasattr(result_entropy, "method")
        assert result_entropy.method == "ENTROPY_DIFFERENCE"

    def test_distance_result_numpy_array_protocol(self):
        """DistanceResult should auto-convert to float64 in NumPy arrays.

        The __array__ protocol ensures that creating NumPy arrays from
        DistanceResult objects automatically extracts float values, preventing
        performance issues from object dtype arrays.
        """
        # Create test results with metadata
        results = [
            DistanceResult(0.5, method="EMD", direction="CAUSE"),
            DistanceResult(0.3, method="L1"),
            DistanceResult(0.7, method="GID"),
        ]

        # Creating array should auto-extract float values
        arr = np.array(results)

        # Should be float64, not object dtype
        assert arr.dtype == np.float64, f"Expected float64, got {arr.dtype}"

        # Values should match
        np.testing.assert_array_equal(arr, [0.5, 0.3, 0.7])

        # Metadata is lost in array (expected behavior)
        # Array elements are plain floats, not DistanceResult
        assert not hasattr(arr[0], "method")

        # But metadata is still available on original objects
        assert results[0].method == "EMD"
        assert results[0].direction == "CAUSE"
        assert results[1].method == "L1"
        assert results[2].method == "GID"

        # Test with explicit dtype specification
        arr_float32 = np.array(results, dtype=np.float32)
        assert arr_float32.dtype == np.float32
        np.testing.assert_array_almost_equal(arr_float32, [0.5, 0.3, 0.7], decimal=6)


class TestIntrinsicDifferentiationPrecision:
    def test_certain_node_noise_surprisal_is_excluded(self):
        # A probability of 1 up to floating-point noise has surprisal
        # ~3e-16 — mathematically zero. It must not be selected as the
        # "smallest positive surprisal".
        p = np.array([0.9999999999999998, 0.5])
        result = distribution.intrinsic_differentiation(p, (slice(None),))
        assert float(result) == pytest.approx(1.0)  # -log2(0.5), not 3e-16

    def test_exactly_certain_node_still_excluded(self):
        p = np.array([1.0, 0.25])
        result = distribution.intrinsic_differentiation(p, (slice(None),))
        assert float(result) == pytest.approx(2.0)

    def test_all_certain_returns_zero(self):
        p = np.array([1.0, 0.9999999999999998])
        result = distribution.intrinsic_differentiation(p, (slice(None),))
        assert float(result) == 0.0


def test_pointwise_mutual_information_vector_undefined_ratios_are_zero():
    # Entries where p or q is zero are documented to be 0 (matching the
    # scalar pointwise_mutual_information), not the float-max values that
    # np.nan_to_num substitutes for +/-inf by default.
    p = np.array([0.5, 0.0, 0.5, 0.0])
    q = np.array([0.25, 0.25, 0.0, 0.0])
    result = distribution.pointwise_mutual_information_vector(p, q)
    assert np.array_equal(result, np.array([1.0, 0.0, 0.0, 0.0]))


# --------------------------------------------------------------------------- #
# Barbosa, Marshall, Streipert, Albantakis & Tononi (2020), "A measure for
# intrinsic information", Sci Rep 10:18803 -- the ID on the paper's channels
# --------------------------------------------------------------------------- #


def _wire_channel(n_wires, reliabilities):
    """P over 2^N symbols given the sent symbol: wire i delivers its bit with
    probability reliabilities[i] (independent); the sent symbol is all-zeros."""
    p = np.ones(1)
    for r in reliabilities:
        p = np.kron(p, np.array([r, 1 - r]))
    return p


def _uniform(n_wires):
    return np.full(2**n_wires, 2.0**-n_wires)


def test_barbosa_2020_fig2_enclosures():
    """Fig 2A-C: a noiseless bit carries 1 ibit, a noiseless byte 8 ibits,
    and a byte with one noiseless and seven fully noisy wires close to 0."""
    _id = distribution.intrinsic_difference
    assert float(_id(_wire_channel(1, [1.0]), _uniform(1))) == pytest.approx(1.0)
    assert float(_id(_wire_channel(8, [1.0] * 8), _uniform(8))) == pytest.approx(8.0)
    assert float(_id(_wire_channel(8, [1.0] + [0.5] * 7), _uniform(8))) < 0.01


def test_barbosa_2020_fig2e_one_ibit_byte():
    """Fig 2E: one noiseless wire plus seven at s ~ 0.78 conveys 1 ibit."""
    value = float(
        distribution.intrinsic_difference(
            _wire_channel(8, [1.0] + [0.78] * 7), _uniform(8)
        )
    )
    assert value == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize(
    ("n_wires", "expected", "tolerance"),
    [(1, 0.72, 0.01), (8, 2.41, 0.07), (16, 1.77, 0.09)],
)
def test_barbosa_2020_fig3_channel_size(n_wires, expected, tolerance):
    """Fig 3: at r = 0.88 per wire the ID peaks at N = 8 wires
    (0.72 / 2.41 / 1.77 ibits for N = 1 / 8 / 16).

    Deviation (documented, not forced): the closed form for this channel is
    ``r^N * N * log2(2r)``, which at r = 0.88 gives 0.72 / 2.35 / 1.69, and
    PyPhi computes 0.7200 / 2.3465 / 1.6877. The paper's two larger values
    are both consistent with r ~ 0.882 instead (2.41 / 1.76). N = 1 is pinned
    at the paper's precision; N = 8 and 16 at a tolerance that admits the
    closed form but not a wrong exponent or a wrong maximizer.
    """
    value = float(
        distribution.intrinsic_difference(
            _wire_channel(n_wires, [0.88] * n_wires), _uniform(n_wires)
        )
    )
    assert value == pytest.approx(expected, abs=tolerance)
    assert value == pytest.approx(0.88**n_wires * n_wires * np.log2(2 * 0.88), abs=1e-9)


def _neuron_fanout(n, t=1.0):
    """Fig 4: N sender neurons all firing (+1) drive N outputs, each firing
    with sigmoid probability of h + b, h = sum of inputs, b = 1 - N. Returns
    (P, Q) over the 2^N output patterns."""
    from math import comb

    b = 1 - n

    def p_fire(h):
        return 1.0 / (1.0 + np.exp(-2.0 / t * (h + b)))

    p_all = p_fire(n)  # every input +1
    P = np.zeros(2**n)
    Q = np.zeros(2**n)
    for y in range(2**n):
        k = bin(y).count("1")  # outputs firing
        P[y] = p_all**k * (1 - p_all) ** (n - k)
        Q[y] = sum(
            comb(n, ones)
            / 2**n
            * p_fire(2 * ones - n) ** k
            * (1 - p_fire(2 * ones - n)) ** (n - k)
            for ones in range(n + 1)
        )
    return P, Q


@pytest.mark.parametrize(("n", "expected"), [(1, 0.72), (8, 2.90), (16, 2.10)])
def test_barbosa_2020_fig4_neuron_fanout(n, expected):
    """Fig 4C-E (t = 1): senders with 1 / 8 / 16 outputs convey 0.72 / 2.90 /
    2.10 ibits; the maximum is at eight outputs."""
    P, Q = _neuron_fanout(n)
    assert float(distribution.intrinsic_difference(P, Q)) == pytest.approx(
        expected, abs=0.01
    )


def test_hamming_emd_closed_forms_match_lp_solver():
    """1-unit (binary/k-ary) and 2-unit binary closed forms match EMD.compute."""
    from pyphi.distribution import flatten

    rng = np.random.default_rng(2026)
    for shape in ((2,), (3,), (5,), (2, 2)):
        n_states = int(np.prod(shape))
        metric = distribution._hamming_matrix(shape)
        for _ in range(50):
            p = rng.dirichlet(np.full(n_states, 0.3)).reshape(shape)
            q = rng.dirichlet(np.full(n_states, 0.3)).reshape(shape)
            expected = distribution.EMD.compute(flatten(p), flatten(q), metric)
            assert distribution.hamming_emd(p, q) == pytest.approx(expected, abs=1e-13)
        # Identical distributions short-circuit to exact 0.0.
        assert distribution.hamming_emd(p, p) == 0.0


def test_effect_emd_skips_singleton_axes_exactly():
    rng = np.random.default_rng(77)
    p1 = rng.dirichlet(np.ones(2)).reshape(1, 2, 1, 1)
    q1 = rng.dirichlet(np.ones(2)).reshape(1, 2, 1, 1)
    assert distribution.effect_emd(p1, q1) == pytest.approx(
        abs(p1[0, 0, 0, 0] - q1[0, 0, 0, 0]), abs=1e-15
    )
    pk = rng.dirichlet(np.ones(3)).reshape(1, 3, 1)
    qk = rng.dirichlet(np.ones(3)).reshape(1, 3, 1)
    assert distribution.effect_emd(pk, qk) == pytest.approx(
        0.5 * float(np.abs(pk - qk).sum()), abs=1e-15
    )


def test_emd_rejects_invalid_direction_and_mismatched_shapes():
    p = np.ones((2, 3)) / 6
    q = np.ones((3, 2)) / 6
    with pytest.raises(ValueError, match="equal shape"):
        distribution.hamming_emd(p, q)
    with pytest.raises(ValueError, match="equal shape"):
        distribution.effect_emd(p, q)
    with pytest.raises(ValueError):
        distribution.emd(p, p, direction="NOT_A_DIRECTION")  # type: ignore[arg-type]


def test_approximate_specified_state_edge_cases():
    # Regression: fixed node with P == Q == [0.25, 0.75] must record Q[1]=0.75
    # (not Q[0]=0.25) so tmp_inform stays 0.0 and node 1 picks state 0 (+0.1875)
    # rather than state 1 (-0.1251).
    p = np.outer([0.25, 0.75], [0.25, 0.75])
    q = np.outer([0.25, 0.75], [0.125, 0.875])
    assert np.array_equal(
        distribution.approximate_specified_state(p, q), np.array([[1, 0]])
    )

    # Regression: equal marginals with float-sum noise and deterministic 0/0
    # entries must not raise ValueError/IndexError or emit RuntimeWarnings.
    p_eq = np.outer([0.2, 0.8], [0.3, 0.7])
    q_eq = np.outer([0.2, 0.8], [0.2, 0.8])
    assert np.array_equal(
        distribution.approximate_specified_state(p_eq, q_eq), np.array([[1, 0]])
    )

    p_det = np.outer([0.0, 1.0], [0.25, 0.75])
    q_det = np.outer([0.0, 1.0], [0.125, 0.875])
    with np.errstate(divide="raise", invalid="raise"):
        assert np.array_equal(
            distribution.approximate_specified_state(p_det, q_det), np.array([[1, 0]])
        )

    # Single-node purview works cleanly.
    single = distribution.approximate_specified_state(
        np.array([0.2, 0.8]), np.array([0.5, 0.5])
    )
    assert np.array_equal(single, np.array([[1]]))


def test_measure_caches_registered_and_clearable():
    import pyphi

    expected_caches = {
        "measures.hamming_matrices",
        "measures.distribution_measure_params",
        "measures.satisfies_distribution_measure",
        "measures.satisfies_state_aware_measure",
        "measures.satisfies_composite_measure",
        "measures.satisfies_stateful_distribution_measure",
    }
    info = pyphi.cache.info()
    assert expected_caches.issubset(info)

    distribution._cached_hamming_matrix((3, 2))
    assert pyphi.cache.info()["measures.hamming_matrices"].currsize >= 1
    pyphi.cache.clear_all()
    assert pyphi.cache.info()["measures.hamming_matrices"].currsize == 0


def test_actual_causation_registry_asymmetric_copy_and_dedupe():
    reg = distribution.ActualCausationMeasureRegistry()

    @reg.register("M1", asymmetric=True)
    def m1(p, q):
        return 0.0

    @reg.register("M1", asymmetric=True)
    def m1_again(p, q):
        return 0.0

    asym = reg.asymmetric()
    assert asym == ["M1"]
    asym.append("MUTATED")
    assert reg.asymmetric() == ["M1"]

    @reg.register("M1", asymmetric=False)
    def m1_sym(p, q):
        return 0.0

    assert reg.asymmetric() == []
