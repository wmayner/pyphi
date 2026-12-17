"""Tests for pyphi.landscape: parameter sections and local derivatives."""

import itertools
import math
import warnings

import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import examples
from pyphi import exceptions
from pyphi import numerics
from pyphi.landscape import _COLUMNS
from pyphi.landscape import LandscapeSection
from pyphi.landscape import Perturbation
from pyphi.landscape import _binding
from pyphi.landscape import landscape_section
from pyphi.landscape import perturb
from pyphi.landscape import weight_axis
from pyphi.substrate_generator import build_substrate
from pyphi.substrate_generator import ising
from pyphi.warnings import PyPhiWarning
from test.conftest import skip_if_no_emd_backend

# The IIT 4.0 (2023) Fig. 1A substrate, with the A→B weight as the parameter
# axis. Known facts at the published point θ = 0.7 (default config): φ_s =
# 0.133873, partition margin 0.026941, cause state margin 0.003492, effect
# state margin 0.030059; a MIP switch (regime boundary) lies near θ ≈ 0.4527.
FIG1A_WEIGHTS = np.array(
    [
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ]
)
STATE = (1, 0, 0)


@pytest.fixture(autouse=True)
def _quiet():
    with pyphi.config.override(progress_bars=False):
        yield


@pytest.fixture(scope="module")
def axis():
    return weight_axis([ising.probability] * 3, FIG1A_WEIGHTS, (0, 1), temperature=0.25)


def test_weight_axis_does_not_mutate_weights(axis):
    original = FIG1A_WEIGHTS.copy()
    axis(0.9)
    axis(0.1)
    np.testing.assert_array_equal(FIG1A_WEIGHTS, original)


def test_section_matches_direct_analyze(axis):
    grid = [0.55, 0.60, 0.65]
    section = landscape_section(axis, STATE, grid)
    assert list(section.df["theta"]) == grid
    assert isinstance(section.df.index, pd.RangeIndex)
    for _, row in section.df.iterrows():
        theta = row["theta"]
        sia = pyphi.analyze(axis(theta), STATE, compute="sia")
        assert row["phi"] == pytest.approx(float(sia.phi))
        assert row["signed_phi"] == pytest.approx(float(sia.signed_phi))
        assert row["normalized_phi"] == pytest.approx(float(sia.normalized_phi))
        assert row["partition_margin"] == pytest.approx(float(sia.partition_margin))
        assert row["cause_state"] == tuple(sia.system_state.cause.state)
        assert bool(row["effectively_tied"]) == sia.effectively_tied
    assert len(section.sias) == len(grid)
    assert section.skipped == []


def test_fig1a_published_point(axis):
    section = landscape_section(axis, STATE, [0.7])
    row = section.df.iloc[0]
    assert row["phi"] == pytest.approx(0.133873, abs=1e-6)
    assert row["partition_margin"] == pytest.approx(0.026941, abs=1e-6)
    assert row["cause_state_margin"] == pytest.approx(0.003492, abs=1e-6)
    assert row["effect_state_margin"] == pytest.approx(0.030059, abs=1e-6)
    assert not row["effectively_tied"]


def test_regime_boundary_detected(axis):
    section = landscape_section(axis, STATE, np.linspace(0.44, 0.46, 9))
    assert section.df["regime"].nunique() >= 2
    assert any(left < 0.4527 < right for left, right in section.boundaries)


def test_section_skips_unreachable():
    # A deterministic substrate analyzed at a state it can never reach:
    # every grid point is skipped.
    substrate = examples.basic_substrate()

    def build(_theta):
        return substrate

    section = landscape_section(build, (0, 1, 1), [0.0, 1.0])
    assert section.df.empty
    assert section.skipped == [0.0, 1.0]
    with pytest.raises(exceptions.StateUnreachableError):
        landscape_section(build, (0, 1, 1), [0.0, 1.0], on_unreachable="raise")
    with pytest.raises(ValueError, match="on_unreachable"):
        landscape_section(build, (0, 1, 1), [0.0], on_unreachable="ignore")


def test_landscape_section_parallel_equals_sequential(axis):
    grid = [0.2, 0.4, 0.6, 0.7, 0.8]
    with pyphi.config.override(progress_bars=False):
        seq = landscape_section(axis, STATE, grid, parallel=False)
        par = landscape_section(axis, STATE, grid, parallel=True)
    assert par == seq


def test_perturb_generic_point(axis):
    h = 1e-4
    result = perturb(axis, STATE, 0.60, h=h)
    lo = float(pyphi.analyze(axis(0.60 - h), STATE, compute="sia").signed_phi)
    hi = float(pyphi.analyze(axis(0.60 + h), STATE, compute="sia").signed_phi)
    assert result.derivative == pytest.approx((hi - lo) / (2 * h))
    assert result.left_derivative == pytest.approx(result.right_derivative, rel=1e-2)
    assert result.same_regime
    assert result.value == pytest.approx(
        float(pyphi.analyze(axis(0.60), STATE, compute="sia").signed_phi)
    )
    # Margin derivative matches a manual central difference.
    m_lo = float(pyphi.analyze(axis(0.60 - h), STATE, compute="sia").partition_margin)
    m_hi = float(pyphi.analyze(axis(0.60 + h), STATE, compute="sia").partition_margin)
    assert result.margin_derivatives["partition"] == pytest.approx(
        (m_hi - m_lo) / (2 * h)
    )


def test_perturb_signed_vs_clamped_in_plateau(axis):
    # At θ = 0.72 the raw integration is negative: the clamped phi is
    # exactly flat while the signed value still moves.
    clamped = perturb(axis, STATE, 0.72, quantity="phi")
    signed = perturb(axis, STATE, 0.72, quantity="signed_phi")
    assert clamped.derivative == pytest.approx(0.0)
    assert not numerics.eq(signed.derivative, 0.0)


def test_perturb_flags_regime_straddle(axis):
    result = perturb(axis, STATE, 0.4527, h=5e-3)
    assert not result.same_regime
    assert not math.isclose(result.left_derivative, result.right_derivative, rel_tol=0.5)


def test_switch_distance_matches_known_cliff(axis):
    # The specified-cause-state switch lies at θ ≈ 0.7016623 (bisected to
    # 1e-8), i.e. 0.0016623 above the published point in the A→B weight.
    # The linearized estimate agrees with the true distance to ~1%.
    result = perturb(axis, STATE, 0.7)
    distance = result.switch_distances["cause_state"]
    assert distance == pytest.approx(0.0016623, rel=0.01)


def test_perturb_rejects_unknown_quantity(axis):
    with pytest.raises(ValueError, match="unknown quantity"):
        perturb(axis, STATE, 0.6, quantity="big_phi")


def test_perturb_unreachable_raises():
    substrate = examples.basic_substrate()

    def build(_theta):
        return substrate

    with pytest.raises(exceptions.StateUnreachableError):
        perturb(build, (0, 1, 1), 0.5)


@skip_if_no_emd_backend
def test_landscape_section_iit3_rows_carry_defaults():
    """A documented non-4.0 preset produces rows, not AttributeErrors.

    IIT 4.0-only columns carry NaN/None, the contract established by
    ``pyphi.sweeps._row_sia``.
    """
    substrate = examples.basic_substrate()
    section = landscape_section(
        lambda _theta: substrate, (1, 0, 0), [0.0], formalism="IIT_3_0"
    )
    row = section.df.iloc[0]
    assert math.isfinite(row["phi"])
    assert isinstance(row["partition"], str)
    for column in (
        "signed_phi",
        "normalized_phi",
        "signed_normalized_phi",
        "partition_margin",
        "cause_state_margin",
        "effect_state_margin",
    ):
        assert math.isnan(row[column])
    assert row["cause_state"] is None
    assert row["effect_state"] is None
    assert row["effectively_tied"] is None


def test_an_empty_grid_raises():
    substrate = examples.basic_substrate()
    with pytest.raises(ValueError, match="grid is empty"):
        landscape_section(lambda _theta: substrate, (1, 0, 0), [])


@pytest.mark.parametrize("suffix", [".json", ".msgpack"])
@pytest.mark.usefixtures("parquet")
def test_section_round_trip(axis, tmp_path, suffix):
    with pyphi.config.override(**pyphi.iit4_2026):
        section = landscape_section(axis, STATE, [0.55, 0.7])
    path = tmp_path / f"section{suffix}"
    pyphi.save(section, path)
    assert pyphi.load(path) == section


@pytest.mark.parametrize("suffix", [".json", ".msgpack"])
def test_perturbation_round_trip(axis, tmp_path, suffix):
    with pyphi.config.override(**pyphi.iit4_2026):
        perturbation = perturb(axis, STATE, 0.7)
    path = tmp_path / f"perturbation{suffix}"
    pyphi.save(perturbation, path)
    loaded = pyphi.load(path)
    pd.testing.assert_frame_equal(loaded.to_pandas(), perturbation.to_pandas())
    assert loaded.sias == perturbation.sias
    assert loaded == perturbation


def test_perturbation_with_an_undefined_margin_round_trips(axis, tmp_path):
    """An undefined margin derivative is NaN, and NaN must compare equal to
    itself for a loaded Perturbation to equal the original.

    A single-unit candidate system has one partition, so no partition margin.
    """
    with pyphi.config.override(**pyphi.iit4_2026):
        perturbation = perturb(axis, STATE, 1.1, subset=(0,))
    assert math.isnan(perturbation.margin_derivatives["partition"])
    path = tmp_path / "perturbation.json"
    pyphi.save(perturbation, path)
    assert pyphi.load(path) == perturbation


def test_single_results_are_one_row_frames(axis):
    with pyphi.config.override(**pyphi.iit4_2026):
        sia = pyphi.analyze(axis(0.7), STATE, compute="sia")
        perturbation = perturb(axis, STATE, 0.7)
    for frame in (sia.to_pandas(), perturbation.to_pandas()):
        assert isinstance(frame, pd.DataFrame)
        assert len(frame) == 1
    record = sia.to_pandas().iloc[0]
    assert record["subset"] == (0, 1, 2)
    assert record["phi"] == pytest.approx(float(sia.phi))


def test_optimization_result_card_is_compact():
    from pyphi.optimization import weight_axes

    builder = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    with pyphi.config.override(**pyphi.iit4_2026):
        result = pyphi.optimize(builder, STATE, [(-1, 1)], seed=0, maxiter=2, popsize=3)
    text = repr(result)
    assert text.count("\n") < 15
    assert "OptimizationResult" in text
    assert "Substrate" not in text


def test_landscape_partition_column_matches_the_sia_frame():
    with pyphi.config.override(**pyphi.iit4_2026):
        substrate = examples.iit4_2023_fig1a_substrate()
        section = landscape_section(lambda _theta: substrate, (0, 1, 1), [0.0])
        sia = pyphi.analyze(substrate, (0, 1, 1), compute="sia")
    assert section.df["partition"].iloc[0] == sia.to_pandas()["partition"].iloc[0]


def _rc_part_id(partition):
    """The partition string release candidates 1-3 wrote."""
    if partition is None or getattr(partition, "is_null", False):
        return "NullCut"
    set_partition = getattr(partition, "set_partition", None)
    if set_partition is not None:
        parts = str(sorted(sorted(part) for part in set_partition))
    else:
        parts = type(partition).__name__
    return f"{parts}|{sorted(partition.removed_edges())}"


@pytest.mark.parametrize(
    ("formalism", "subset", "state"),
    [
        ("IIT_4_0_2026", None, (0, 1, 1)),
        ("IIT_4_0_2026", (0, 2), (1, 0, 0)),
        pytest.param("IIT_3_0", None, (1, 0, 0), marks=skip_if_no_emd_backend),
    ],
)
@pytest.mark.usefixtures("parquet")
def test_a_section_saved_by_a_release_candidate_loads_with_current_partitions(
    tmp_path, formalism, subset, state
):
    """rc1-rc3 wrote '[[0, 1], [2]]|[(2, 0), (2, 1)]'; loading gives the string
    SystemIrreducibilityAnalysis.to_pandas() writes."""
    from dataclasses import replace

    substrate = examples.iit4_2023_fig1a_substrate()
    with pyphi.config.override(**pyphi.conf.presets.by_name[formalism]):
        section = landscape_section(
            lambda _theta: substrate, state, [0.0, 1.0], subset=subset
        )
    old = section.df.copy()
    old["partition"] = [_rc_part_id(sia.partition) for sia in section.sias]
    assert (old["partition"] != section.df["partition"]).all()
    path = tmp_path / "section.json"
    pyphi.save(replace(section, df=old), path)
    pd.testing.assert_frame_equal(pyphi.load(path).df, section.df)


@pytest.mark.parametrize(
    "formalism",
    ["IIT_4_0_2023", pytest.param("IIT_3_0", marks=skip_if_no_emd_backend)],
)
@pytest.mark.parametrize("subset", [None, (0, 1)])
def test_section_rows_match_direct_analysis_under_other_formalisms(
    axis, formalism, subset
):
    """Under 2023 and IIT 3.0, each section row equals the SIA of the
    substrate at that point computed directly, for the whole system and for
    a subset."""
    grid = [0.3, 0.7, 1.1]
    with pyphi.config.override(**pyphi.conf.presets.by_name[formalism]):
        section = landscape_section(
            axis, STATE, grid, subset=subset, formalism=formalism
        )
        direct = [
            pyphi.analyze(axis(theta), STATE, subset=subset, compute="sia")
            for theta in grid
        ]
    assert any(sia.phi > 0 for sia in direct)
    assert list(section.df["theta"]) == grid
    for (_, row), sia in zip(section.df.iterrows(), direct, strict=True):
        assert row["phi"] == pytest.approx(float(sia.phi), rel=1e-10, abs=1e-10)
        if formalism != "IIT_3_0":
            assert row["normalized_phi"] == pytest.approx(
                float(sia.normalized_phi), rel=1e-10, abs=1e-10
            )
            assert row["cause_state"] == tuple(sia.system_state.cause.state)
            assert row["effect_state"] == tuple(sia.system_state.effect.state)


# --- Signed scores on the reducible part of the Fig. 1A axis ----------------

# On the Fig. 1A axis at θ = 0.9 the system is reducible. The minimum over all
# 22 system partitions of the normalized integration before the clamp is
# −0.100602930 (enumerated independently of the analysis). The early stop
# reports −0.022078495 or −0.028758688 instead, depending on the unit order.
PLATEAU_THETA = 0.9
PLATEAU_SIGNED_NORMALIZED_PHI = -0.100602930


def _permuted_axis(order):
    """The Fig. 1A axis with the units listed in ``order``, and the state in
    that order."""
    order = list(order)

    def build(theta):
        weights = FIG1A_WEIGHTS.copy()
        weights[0, 1] = theta
        return build_substrate(
            [ising.probability] * 3, weights[np.ix_(order, order)], temperature=0.25
        )

    return build, tuple(STATE[i] for i in order)


@pytest.mark.parametrize("formalism", ["IIT_4_0_2026", "IIT_4_0_2023"])
@pytest.mark.parametrize("shortcircuit_sia", [True, False])
def test_signed_values_ignore_the_ambient_early_stop(axis, formalism, shortcircuit_sia):
    """A reducible point is evaluated over every partition whatever
    ``shortcircuit_sia`` says, also when ``formalism=`` applies a preset
    (which carries its own value of the option)."""
    with pyphi.config.override(shortcircuit_sia=shortcircuit_sia):
        section = landscape_section(axis, STATE, [PLATEAU_THETA], formalism=formalism)
        perturbation = perturb(axis, STATE, PLATEAU_THETA, formalism=formalism)
    row = section.df.iloc[0]
    assert row["phi"] == 0.0
    assert row["signed_normalized_phi"] == pytest.approx(
        PLATEAU_SIGNED_NORMALIZED_PHI, abs=1e-9
    )
    assert row["signed_phi"] == pytest.approx(-0.201205859, abs=1e-9)
    # Several partitions have non-positive integration and tie at a clamped
    # value of zero, so the partition margin is defined and zero.
    assert row["partition_margin"] == 0.0
    assert row["effectively_tied"]
    assert not section.sias[0].config.formalism.iit.shortcircuit_sia
    assert perturbation.value == pytest.approx(-0.201205859, abs=1e-9)
    assert perturbation.derivative == pytest.approx(-0.000402574, abs=1e-6)


def test_fig1a_plateau_score_and_derivative_agree_across_unit_orders():
    values, derivatives = [], []
    with pyphi.config.override(**pyphi.iit4_2026):
        for order in itertools.permutations(range(3)):
            builder, state = _permuted_axis(order)
            section = landscape_section(builder, state, [PLATEAU_THETA])
            values.append(section.df["signed_normalized_phi"].iloc[0])
            derivatives.append(perturb(builder, state, PLATEAU_THETA).derivative)
    assert values == pytest.approx([PLATEAU_SIGNED_NORMALIZED_PHI] * 6, abs=1e-9)
    assert derivatives == pytest.approx([derivatives[0]] * 6, abs=1e-8)


def test_the_early_stop_alone_would_depend_on_unit_order():
    """The defect the override guards against: a direct analysis with the
    early stop reports a different signed value for two orders of the same
    units."""
    values = set()
    with pyphi.config.override(**pyphi.iit4_2026, shortcircuit_sia=True):
        for order in ((0, 1, 2), (1, 0, 2)):
            builder, state = _permuted_axis(order)
            sia = pyphi.analyze(builder(PLATEAU_THETA), state, compute="sia")
            values.add(round(float(sia.signed_normalized_phi), 9))
    assert values == {-0.022078495, -0.028758688}


# --- The terms of φ_s and the binding term ----------------------------------


def test_section_records_the_terms_of_phi_and_which_one_binds(axis):
    """Between θ = 0.471 and 0.475 the smaller of the cause and effect
    integrations changes, with the partition and both specified states
    fixed. φ_s has a corner there, and the regime changes."""
    with pyphi.config.override(**pyphi.iit4_2026):
        section = landscape_section(axis, STATE, [0.471, 0.475])
    left, right = section.df.iloc[0], section.df.iloc[1]
    assert left["cause_phi"] == pytest.approx(0.262872030, abs=1e-8)
    assert left["effect_phi"] == pytest.approx(0.262452443, abs=1e-8)
    assert left["intrinsic_information"] == pytest.approx(0.950997, abs=1e-6)
    assert right["cause_phi"] == pytest.approx(0.260222605, abs=1e-8)
    assert right["effect_phi"] == pytest.approx(0.260558447, abs=1e-8)
    assert (left["binding"], right["binding"]) == ("effect", "cause")
    for row in (left, right):
        assert row["signed_phi"] == min(row["cause_phi"], row["effect_phi"])
    for column in ("partition", "cause_state", "effect_state"):
        assert left[column] == right[column]
    assert list(section.df["regime"]) == [0, 1]
    assert section.boundaries == [(0.471, 0.475)]
    assert list(section.df.columns) == list(_COLUMNS)


def test_perturb_flags_a_corner_inside_one_partition_and_state(axis):
    with pyphi.config.override(**pyphi.iit4_2026):
        result = perturb(axis, STATE, 0.473, h=2e-3)
    assert result.left_derivative == pytest.approx(-0.47333, abs=1e-4)
    assert result.right_derivative == pytest.approx(-0.64159, abs=1e-4)
    assert len({sia.partition for sia in result.sias}) == 1
    assert not result.same_regime


def _symmetric(theta):
    weights = np.full((3, 3), float(theta))
    np.fill_diagonal(weights, 0.2)
    return build_substrate([ising.probability] * 3, weights, temperature=0.5)


def test_intrinsic_information_binds_only_under_the_requirement():
    """On a symmetric substrate at θ = 0.9, ii(s) is smaller than both
    integrations. It sets φ_s under IIT 4.0 (2026) and is not a term of φ_s
    under IIT 4.0 (2023)."""
    rows = {}
    for formalism in ("IIT_4_0_2026", "IIT_4_0_2023"):
        section = landscape_section(_symmetric, (1, 1, 1), [0.9], formalism=formalism)
        rows[formalism] = section.df.iloc[0]
    capped, uncapped = rows["IIT_4_0_2026"], rows["IIT_4_0_2023"]
    assert capped["intrinsic_information"] < min(
        capped["cause_phi"], capped["effect_phi"]
    )
    assert capped["binding"] == "intrinsic_information"
    assert capped["phi"] == pytest.approx(capped["intrinsic_information"])
    assert uncapped["binding"] in ("cause", "effect")
    assert uncapped["phi"] == pytest.approx(
        min(uncapped["cause_phi"], uncapped["effect_phi"])
    )
    assert uncapped["intrinsic_information"] == pytest.approx(
        capped["intrinsic_information"]
    )


class _Terms:
    def __init__(self, requirement):
        self._requirement = requirement

    def _applies_requirement(self):
        return self._requirement


def test_binding_joins_terms_that_are_equal_within_tolerance():
    """Terms equal by symmetry differ in the last bit; one label names both,
    so the regime does not alternate with rounding."""
    nan = math.nan
    tied = {"cause": 0.5, "effect": 0.5 + 1e-16, "intrinsic_information": 0.9}
    assert _binding(_Terms(True), tied) == "cause+effect"
    assert _binding(_Terms(True), {**tied, "effect": 0.5 - 1e-16}) == "cause+effect"
    assert _binding(_Terms(True), {**tied, "intrinsic_information": 0.5}) == (
        "cause+effect+intrinsic_information"
    )
    # Without the requirement, ii(s) is not a candidate even when smallest.
    smallest = {"cause": 0.5, "effect": 0.7, "intrinsic_information": 0.1}
    assert _binding(_Terms(False), smallest) == "cause"
    assert _binding(_Terms(True), smallest) == "intrinsic_information"
    # A null analysis evaluated no partition.
    empty = {"cause": nan, "effect": nan, "intrinsic_information": nan}
    assert _binding(_Terms(True), empty) is None


# --- Sections with no rows ---------------------------------------------------


def _all_skipped():
    substrate = examples.basic_substrate()
    return landscape_section(lambda _theta: substrate, (0, 1, 1), [0.0, 1.0])


def test_an_all_skipped_section_has_every_column_and_displays():
    section = _all_skipped()
    assert section.df.empty
    assert list(section.df.columns) == list(_COLUMNS)
    assert section.boundaries == []
    for text in (repr(section), str(section), section._repr_html_()):
        assert "LandscapeSection" in text
    assert "Skipped" in repr(section)


@pytest.mark.parametrize("suffix", [".json", ".msgpack"])
@pytest.mark.usefixtures("parquet")
def test_an_all_skipped_section_round_trips(tmp_path, suffix):
    section = _all_skipped()
    path = tmp_path / f"section{suffix}"
    pyphi.save(section, path)
    loaded = pyphi.load(path)
    assert loaded == section
    assert list(loaded.df.columns) == list(_COLUMNS)
    assert "LandscapeSection" in repr(loaded)


def test_a_section_without_columns_still_displays():
    """Sections with no rows were once saved without columns."""
    section = LandscapeSection(df=pd.DataFrame(), sias=[], skipped=[0.0, 1.0])
    assert "LandscapeSection" in repr(section)
    assert section.boundaries == []


@skip_if_no_emd_backend
def test_iit3_rows_have_no_terms_or_binding():
    substrate = examples.basic_substrate()
    section = landscape_section(
        lambda _theta: substrate, (1, 0, 0), [0.0], formalism="IIT_3_0"
    )
    row = section.df.iloc[0]
    assert row["binding"] is None
    for column in ("cause_phi", "effect_phi", "intrinsic_information"):
        assert math.isnan(row[column])


# --- weight_axis indices -----------------------------------------------------


@pytest.mark.parametrize("index", [[0, 1], np.array([0, 1]), (np.int64(0), 1)])
def test_weight_axis_reads_any_pair_as_one_entry(index):
    """A list or array index varies entry (0, 1), not rows 0 and 1."""
    expected = weight_axis(
        [ising.probability] * 3, FIG1A_WEIGHTS, (0, 1), temperature=0.25
    )
    built = weight_axis([ising.probability] * 3, FIG1A_WEIGHTS, index, temperature=0.25)
    np.testing.assert_array_equal(
        np.asarray(built(0.9).joint_tpm()), np.asarray(expected(0.9).joint_tpm())
    )
    weights = FIG1A_WEIGHTS.copy()
    weights[0, 1] = 0.9
    direct = build_substrate([ising.probability] * 3, weights, temperature=0.25)
    np.testing.assert_array_equal(
        np.asarray(built(0.9).joint_tpm()), np.asarray(direct.joint_tpm())
    )


@pytest.mark.parametrize(
    ("index", "error", "message"),
    [
        ((0, 5), IndexError, "out of bounds"),
        ((3, 0), IndexError, "out of bounds"),
        ((0.0, 1), TypeError, "pair \\(i, j\\) of integers"),
        ([[0, 1], [1, 2]], TypeError, "pair \\(i, j\\) of integers"),
        ((0, 1, 2), ValueError, "pair \\(i, j\\) of integers"),
        (1, ValueError, "pair \\(i, j\\) of integers"),
    ],
)
def test_weight_axis_rejects_a_bad_index_at_construction(index, error, message):
    with pytest.raises(error, match=message):
        weight_axis([ising.probability] * 3, FIG1A_WEIGHTS, index, temperature=0.25)


# --- perturb: argument checks and step size ---------------------------------


def _counting(builder):
    calls = []

    def build(theta):
        calls.append(theta)
        return builder(theta)

    return build, calls


@pytest.mark.parametrize("h", [0.0, -5e-3, math.inf, -math.inf, math.nan])
def test_perturb_rejects_a_step_that_is_not_positive_and_finite(axis, h):
    builder, calls = _counting(axis)
    with pytest.raises(ValueError, match="h must be a positive finite step"):
        perturb(builder, STATE, 0.6, h=h)
    assert calls == []


@skip_if_no_emd_backend
def test_perturb_under_iit3_rejects_a_quantity_iit3_lacks(axis):
    """IIT 3.0 defines no signed value; the default quantity raises after
    one analysis instead of returning NaN for everything."""
    builder, calls = _counting(axis)
    with pytest.raises(ValueError, match="'signed_phi' is not available under IIT_3_0"):
        perturb(builder, STATE, 0.6, formalism="IIT_3_0")
    assert calls == [0.6]


@skip_if_no_emd_backend
def test_perturb_under_iit3_warns_when_rounding_hides_the_derivative(axis):
    """Φ is rounded to 6 decimals under IIT 3.0. At θ = 0.6 the derivative
    is about −0.1147; a step of 1e-3 resolves it, the default step resolves
    it only to 0.005, and a step of 1e-6 gives exactly 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", PyPhiWarning)
        resolved = perturb(axis, STATE, 0.6, h=1e-3, quantity="phi", formalism="IIT_3_0")
    assert resolved.derivative == pytest.approx(-0.1147, abs=1e-3)
    with pytest.warns(PyPhiWarning, match="rounded to 6 decimal places"):
        coarse = perturb(axis, STATE, 0.6, quantity="phi", formalism="IIT_3_0")
    assert coarse.derivative == pytest.approx(-0.115, abs=0.0051)
    with pytest.warns(PyPhiWarning, match="use a larger h"):
        flat = perturb(axis, STATE, 0.6, h=1e-6, quantity="phi", formalism="IIT_3_0")
    assert flat.derivative == 0.0


@skip_if_no_emd_backend
def test_perturb_under_iit3_is_silent_where_phi_is_exactly_zero():
    """Unit C has no output to A or B, so the system is reducible at every
    θ: Φ is exactly 0, and so is its derivative."""
    weights = np.array([[0.2, 0.7, 0.3], [0.7, 0.2, 0.3], [0.0, 0.0, 0.2]])
    builder = weight_axis([ising.probability] * 3, weights, (0, 1), temperature=0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PyPhiWarning)
        result = perturb(builder, STATE, 0.6, quantity="phi", formalism="IIT_3_0")
    assert result.value == 0.0
    assert result.derivative == 0.0


def test_perturb_under_iit4_does_not_warn_at_a_small_step(axis):
    with warnings.catch_warnings():
        warnings.simplefilter("error", PyPhiWarning)
        with pyphi.config.override(**pyphi.iit4_2026):
            small = perturb(axis, STATE, 0.6, h=1e-7)
            default = perturb(axis, STATE, 0.6)
    assert small.derivative == pytest.approx(default.derivative, rel=1e-5)


# --- switch_distances --------------------------------------------------------


def _perturbation(margin, slope, h=1e-4):
    return Perturbation(
        theta=0.5,
        h=h,
        quantity="phi",
        value=0.1,
        derivative=0.0,
        left_derivative=0.0,
        right_derivative=0.0,
        margins=dict.fromkeys(("partition", "cause_state", "effect_state"), margin),
        margin_derivatives=dict.fromkeys(
            ("partition", "cause_state", "effect_state"), slope
        ),
        same_regime=True,
        sias=(None, None, None),
    )


@pytest.mark.parametrize(
    ("margin", "slope", "expected"),
    [
        # A margin that is zero up to rounding is a tie, whatever its slope.
        (1.388e-16, 2.776e-13, 0.0),
        (4.163e-17, 0.0, 0.0),
        (5.551e-17, -2.776e-13, 0.0),
        (0.0, 3.0, 0.0),
        # A positive margin whose outer values agree within tolerance is flat.
        (0.1, 0.0, math.inf),
        (0.1, 2.776e-13, math.inf),
        (0.1, -2.776e-13, math.inf),
        # Otherwise the linearized distance.
        (0.1, -2.0, 0.05),
        (0.1, 2.0, 0.05),
    ],
)
def test_switch_distance_decides_zeros_with_the_library_tolerance(
    margin, slope, expected
):
    distances = _perturbation(margin, slope).switch_distances
    assert distances == dict.fromkeys(
        ("partition", "cause_state", "effect_state"), expected
    )


def test_switch_distance_is_nan_where_the_margin_is_undefined():
    for margin, slope in ((math.nan, 1.0), (0.1, math.nan), (math.nan, math.nan)):
        distances = _perturbation(margin, slope).switch_distances
        assert all(math.isnan(value) for value in distances.values())


@pytest.mark.parametrize("theta", [0.35, 0.375, 0.525])
def test_a_partition_tied_by_symmetry_is_at_distance_zero(theta):
    """On a symmetric substrate the minimum partition is tied at every θ:
    the margin is rounding error (1e-16) and so is its slope (0 or ±3e-13).
    The distance to a switch is 0 at each of these points."""
    with pyphi.config.override(**pyphi.iit4_2026):
        result = perturb(_symmetric, (1, 1, 1), theta)
    assert result.sias[1].phi > 0
    assert result.sias[1].effectively_tied
    assert abs(result.margins["partition"]) < 1e-15
    assert result.switch_distances["partition"] == 0.0
