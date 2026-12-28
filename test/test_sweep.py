"""pyphi.sweep: cartesian batch driver over states / subsets / formalisms."""

from __future__ import annotations

import math
import pickle
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import System
from pyphi import analyze_trajectory
from pyphi import examples
from pyphi import sweep
from pyphi.campaign import Campaign
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.exceptions import StateUnreachableError
from pyphi.exceptions import WorkLimitExceeded
from pyphi.sweeps import SweepResult
from test.conftest import skip_if_no_emd_backend


def test_sweep_over_states_shape_and_parity():
    substrate = examples.basic_substrate()  # 3 binary nodes; 6 of 8 reachable
    with config.override(**presets.iit4_2023):
        result = sweep(substrate, states="all")
    assert isinstance(result, SweepResult)
    assert len(result.df) == 6  # one row per reachable state
    assert len(result.skipped) == 2  # 2 unreachable, recorded
    # Long format: every axis is a column, whether or not it varies.
    assert list(result.df.columns[:4]) == ["substrate", "formalism", "subset", "state"]
    assert len(result.results) == 6
    # parity: each row's phi == a direct recompute
    with config.override(**presets.iit4_2023):
        for state, phi in zip(result.df.state, result.df.phi, strict=True):
            direct = System(substrate, state).sia().phi
            assert math.isclose(phi, float(direct))


def test_sweep_explicit_unreachable_state_fails_loud():
    import pytest

    from pyphi import exceptions

    substrate = examples.basic_substrate()
    with config.override(**presets.iit4_2023):  # noqa: SIM117
        with pytest.raises(exceptions.StateUnreachableForwardsError):
            sweep(substrate, states=[(0, 1, 0)])


def test_sweep_over_formalisms():
    substrate = examples.basic_substrate()
    result = sweep(substrate, states=[(1, 0, 0)], formalisms=["IIT_4_0_2023", "IIT_3_0"])
    assert list(result.df["formalism"]) == ["IIT_4_0_2023", "IIT_3_0"]
    # Genuine-difference guard: the axis must change the computed value, not
    # just the formalism labels (the two formalisms disagree on this substrate).
    phi_by_formalism = result.df.set_index("formalism")["phi"]
    assert phi_by_formalism["IIT_4_0_2023"] != phi_by_formalism["IIT_3_0"]


def test_sweep_compute_ces_columns():
    substrate = examples.basic_substrate()
    with config.override(**presets.iit4_2023):
        result = sweep(substrate, states=[(1, 0, 0)], compute="ces")
        direct = System(substrate, (1, 0, 0)).ces()
    row = result.df.iloc[0]
    assert row["n_distinctions"] == len(direct.distinctions)
    assert math.isclose(row["sum_phi_r"], float(direct.relations.sum_phi()))
    assert math.isclose(row["sum_phi_d"], float(direct.distinctions.sum_phi()))
    assert math.isclose(row["big_phi"], float(direct.big_phi))
    assert math.isclose(row["phi"], float(direct.sia.phi))


def test_sweep_over_subsets_enumerates_powerset():
    substrate = examples.basic_substrate()  # 3 nodes -> 7 non-empty subsets
    with config.override(**presets.iit4_2023):
        result = sweep(substrate, states=[(1, 0, 0)], subsets="all")
    # subsets="all" auto-enumerates, so cells unreachable for a sub-subsystem
    # are skipped and recorded rather than raising.
    assert len(result.df) + len(result.skipped) == 7
    assert "subset" in result.df.columns


@pytest.mark.parametrize("axis", ["states", "subsets"])
def test_too_many_combinations_are_refused_before_they_are_listed(axis):
    copy = np.array([[0.9, 0.1], [0.1, 0.9]])
    ring = pyphi.Substrate.from_factors(
        [copy] * 60, parents=[((i - 1) % 60,) for i in range(60)]
    )
    axes = {"states": [(0,) * 60], "subsets": [(0, 1)], axis: "all"}
    with pytest.raises(WorkLimitExceeded, match="random sample of the states"):
        sweep(ring, **axes)


def test_number_of_combinations_is_right(monkeypatch):
    three = examples.basic_substrate()
    two = pyphi.Substrate(np.array([[0.2, 0.3], [0.4, 0.9], [0.1, 0.8], [0.7, 0.6]]))
    axes = [
        {"substrates": three, "states": "all"},
        {"substrates": [three, two], "states": "all", "subsets": "all"},
        {"substrates": three, "states": [(1, 0, 0)] * 2, "subsets": [(0,), (1, 2)]},
        {
            "substrates": three,
            "states": [(1, 0, 0)],
            "subsets": "all",
            "formalisms": ["IIT_4_0_2023", "IIT_3_0"],
        },
    ]
    for given in axes:
        result = sweep(**given, compute=len, on_unreachable="skip")
        number = len(result) + len(result.skipped)
        with monkeypatch.context() as patch:
            patch.setattr("pyphi.sweeps._MAX_COMBINATIONS", number - 1)
            with pytest.raises(WorkLimitExceeded) as error:
                sweep(**given, compute=len)
        assert error.value.required == number


def test_sweep_custom_callable():
    substrate = examples.basic_substrate()
    with config.override(**presets.iit4_2023):
        result = sweep(substrate, states=[(1, 0, 0)], compute=lambda s: s.sia())
    assert "phi" in result.df.columns
    assert len(result.results) == 1


def test_parallel_equals_sequential():
    substrate = examples.basic_substrate()
    with config.override(**presets.iit4_2023):
        seq = sweep(substrate, states="all", parallel=False)
        par = sweep(substrate, states="all", parallel=True)
    pd.testing.assert_frame_equal(seq.df, par.df)
    assert len(par.results) == len(seq.results) == 6
    assert len(par.skipped) == len(seq.skipped) == 2


def _fail_if_all_are_on(system):
    if all(system.state):
        raise ZeroDivisionError("a mistake in a function")


@pytest.mark.parametrize("parallel", [False, True])
def test_an_error_says_where_it_happened(parallel):
    networks = {name: _fig1a() for name in ("first", "second")}
    options = {"compute": _fail_if_all_are_on, "parallel": parallel}
    with pytest.raises(ZeroDivisionError, match="a mistake in a function") as failure:
        sweep(networks, states=[(1, 1, 1)], subsets=[(0, 2)], **options)
    cell = "substrate 'first', subset ('A', 'C'), state (1, 1, 1)"
    assert failure.value.__notes__ == [f"This happened for {cell}"]
    with pytest.raises(ZeroDivisionError) as failure:
        analyze_trajectory(_fig1a(), [(0, 1, 1), (1, 1, 1)], **options)
    assert "state (1, 1, 1)" in failure.value.__notes__[0]


def test_an_error_of_an_unreachable_state_names_the_substrate():
    networks = {"possible": _fig1a(), "impossible": examples.basic_substrate()}
    with pytest.raises(StateUnreachableError) as failure:
        sweep(networks, states=[(0, 1, 0)])
    assert "substrate 'impossible'" in failure.value.__notes__[0]


def test_each_process_receives_only_the_substrate_that_it_analyzes(monkeypatch):
    """What is sent for one cell doesn't grow with the number of substrates."""
    sent = []

    def run_batch(worker, items, **_kwargs):
        sent.append(len(pickle.dumps((worker, items[0]))))
        return [worker(item) for item in items]

    monkeypatch.setattr("pyphi.sweeps.run_batch", run_batch)
    for number in (1, 20):
        substrates = [examples.basic_substrate() for _ in range(number)]
        sweep(substrates, states=[(1, 0, 0)], compute=len)
    assert sent[0] == sent[1]


def test_sweep_on_unreachable_overrides_default():
    import pytest

    from pyphi import exceptions

    substrate = examples.basic_substrate()
    # Explicit state list normally raises on unreachable (0, 1, 0); on_unreachable="skip" skips it.
    with config.override(**presets.iit4_2026, progress_bars=False):
        with pytest.raises(exceptions.StateUnreachableError):
            sweep(substrate, states=[(0, 1, 0), (1, 0, 0)])
        skipped = sweep(substrate, states=[(0, 1, 0), (1, 0, 0)], on_unreachable="skip")
        assert len(skipped.df) == 1
        assert len(skipped.skipped) == 1
        empty = sweep(substrate, states=[(0, 1, 0)], on_unreachable="skip")
        assert "Substrates" in str(skipped) and "Substrates" not in str(empty)
        # Enumerated "all" normally skips; on_unreachable="raise" fails loud.
        with pytest.raises(exceptions.StateUnreachableError):
            sweep(substrate, states="all", on_unreachable="raise")
        with pytest.raises(ValueError, match="on_unreachable"):
            sweep(substrate, states=[(1, 0, 0)], on_unreachable="ignore")


@pytest.mark.parametrize("subsets", ["full", "all", [(0, 1), (2,)]])
def test_an_impossible_state_that_was_given_is_an_error_at_once(subsets):
    def unexpected(system):
        pytest.fail("began to compute before all states were checked")

    impossible = [(1, 0, 0), (0, 1, 0)]
    for function in (sweep, Campaign.sweep, Campaign.ces):
        compute = unexpected if function is sweep else "distinctions"
        given = {"states": impossible, "subsets": subsets, "compute": compute}
        with pytest.raises(StateUnreachableError):
            function(examples.basic_substrate(), **given)
        with pytest.raises(StateUnreachableError):
            function(examples.basic_substrate(), **given, on_unreachable="raise")


def test_a_system_that_cannot_be_in_a_given_state_is_skipped_if_others_can():
    """Under IIT 3.0, whether a state is possible depends on the system."""
    options = {"states": [(0, 0, 1)], "formalisms": "IIT_3_0", "compute": len}
    result = sweep(examples.basic_substrate(), subsets="all", **options)
    assert set(result.df.subset) == {("A", "C"), ("B", "C"), ("A", "B", "C")}
    impossible = [subset for _, _, subset, _ in result.skipped]
    assert impossible == [("A",), ("B",), ("C",), ("A", "B")]
    with pytest.raises(StateUnreachableError):
        sweep(examples.basic_substrate(), subsets=[(0, 2), (0, 1)], **options)


def test_sweep_parallel_false_overrides_global_parallel():
    substrate = examples.basic_substrate()
    seen: list[bool] = []

    def probe(system):
        seen.append(config.infrastructure.parallel)
        return system.sia()

    with config.override(**presets.iit4_2026, parallel=True, progress_bars=False):
        sweep(substrate, states=[(1, 0, 0)], compute=probe, parallel=False)
    assert seen == [False]


def test_sweep_unknown_compute_string_raises_valueerror():
    """A compute-string typo must raise, not crash opaquely in the cell."""
    import pytest

    substrate = examples.basic_substrate()
    with config.override(**presets.iit4_2023):  # noqa: SIM117
        with pytest.raises(ValueError, match="SIA"):
            sweep(substrate, states=[(1, 0, 0)], compute="SIA")


def test_sweep_progress_false_silences_sequential_path():
    """progress=False must reach the cells on the sequential path too.

    The documented force semantics: the inner computations see
    ``progress_bars=False`` regardless of the config default.
    """
    substrate = examples.basic_substrate()
    seen: list[bool] = []

    def probe(system):
        seen.append(config.infrastructure.progress_bars)
        return system.sia()

    with config.override(**presets.iit4_2023, progress_bars=True):
        sweep(
            substrate,
            states=[(1, 0, 0)],
            compute=probe,
            parallel=False,
            progress=False,
        )
    assert seen == [False]


def test_sia_rows_describe_the_analysis():
    substrate = examples.iit4_2023_fig1a_substrate()
    state = (1, 0, 0)
    with config.override(**presets.iit4_2026):
        row = sweep(substrate, states=[state]).df.iloc[0]
        sia = System(substrate, state).sia()
    assert row["phi"] == row["signed_phi"] == sia.phi > 0
    assert row["is_irreducible"]
    assert row["intrinsic_information"] == sia.intrinsic_information
    for name, direction in (("cause", Direction.CAUSE), ("effect", Direction.EFFECT)):
        assert row[f"{name}_phi"] == sia[direction].signed_phi
        assert row[f"{name}_state"] == tuple(sia.system_state[direction].state)
        assert row[f"{name}_state_margin"] == sia.state_margins[direction]
    assert row[f"{row['binding']}_phi"] == row["phi"]
    assert row["partition_margin"] == sia.partition_margin
    assert not row["effectively_tied"]


def test_iit3_sia_rows_have_no_margins():
    substrate = examples.basic_substrate()
    result = sweep(substrate, states=[(1, 0, 0)], formalisms=["IIT_3_0"])
    row = result.df.iloc[0]
    assert row["partition_margin"] is None or math.isnan(row["partition_margin"])
    assert row["effectively_tied"] is None


class TestSubstratesAxis:
    def test_single_substrate_constant_column(self):
        substrate = examples.basic_substrate()
        result = sweep(
            substrate,
            states=[(1, 0, 0)],
            formalisms=["IIT_4_0_2026"],
            parallel=False,
            progress=False,
        )
        assert list(result.df["substrate"]) == [0]

    def test_dict_labels_become_substrate_values(self):
        subs = {"basic": examples.basic_substrate(), "xor": examples.xor_substrate()}
        result = sweep(
            subs,
            states=[(1, 0, 1)],
            formalisms=["IIT_4_0_2026"],
            parallel=False,
            progress=False,
        )
        assert list(result.df["substrate"]) == ["basic", "xor"]

    @pytest.mark.parametrize(
        "labels", [(0.1, np.float32(0.5)), (1, 0.5), ("T=0.3", "é")]
    )
    def test_a_mapping_can_label_the_rows_with_a_parameter(self, labels, tmp_path):
        substrates = {
            labels[0]: examples.basic_substrate(),
            labels[1]: examples.xor_substrate(),
        }
        with config.override(**presets.iit4_2023):
            result = sweep(substrates, states="all")
        assert result.skipped
        assert set(result.df.substrate) == set(labels)
        assert {label for label, *_ in result.skipped} == set(labels)
        assert result.df.groupby("substrate").phi.mean().index.tolist() == sorted(labels)
        result.save(path := tmp_path / "sweep.json.gz")
        assert pyphi.load(path) == result

    @pytest.mark.parametrize("labels", [(0.1, "x"), (("a", 1), ("b", 2)), (None, 0.5)])
    def test_labels_are_all_strings_or_all_numbers(self, labels):
        substrates = dict.fromkeys(labels, examples.basic_substrate())
        with pytest.raises(ValueError, match="all strings or all numbers"):
            sweep(substrates, states="all")

    def test_sequence_labels_are_positions(self):
        subs = [examples.basic_substrate(), examples.xor_substrate()]
        result = sweep(
            subs,
            states=[(1, 0, 1)],
            formalisms=["IIT_4_0_2026"],
            parallel=False,
            progress=False,
        )
        assert list(result.df["substrate"]) == [0, 1]

    def test_all_states_enumerated_per_substrate(self):
        # Substrates of different sizes coexist under states="all".
        subs = {
            "small": examples.basic_substrate(),
            "fig4": examples.iit3_2014_fig4_substrate(),
        }
        result = sweep(
            subs,
            states="all",
            formalisms=["IIT_4_0_2026"],
            parallel=False,
            progress=False,
        )
        computed_plus_skipped = len(result.df) + len(result.skipped)
        n_small = len(examples.basic_substrate())
        n_fig4 = len(examples.iit3_2014_fig4_substrate())
        assert computed_plus_skipped == 2**n_small + 2**n_fig4

    def test_skipped_entries_are_4_tuples(self):
        result = sweep(
            examples.basic_substrate(),
            states="all",
            formalisms=["IIT_4_0_2026"],
            parallel=False,
            progress=False,
        )
        assert len(result.skipped) > 0
        for entry in result.skipped:
            label, formalism, _subset, _state = entry
            assert label == 0
            assert formalism == "IIT_4_0_2026"


def test_sweep_default_formalism_honors_ambient_customizations():
    """sweep(formalisms=None) must compute under the live config, exactly as
    pyphi.analyze does — not silently reset it to the version preset.

    The fixture has power: under IIT_3_0 the customized ces_measure changes
    Phi from 2.3125 (preset) to 1.0833, so a preset substitution is visible.
    """
    from dataclasses import replace

    substrate = examples.basic_substrate()
    state = (1, 0, 0)
    preset = presets.by_name["IIT_3_0"]
    custom_iit = replace(preset["iit"], ces_measure="SUM_SMALL_PHI")
    with config.override(
        **{k: v for k, v in preset.items() if k != "iit"},
        iit=custom_iit,
        parallel=False,
        progress_bars=False,
    ):
        direct = float(System(substrate, state).sia().phi)
        preset_value = None
        with config.override(iit=preset["iit"]):
            preset_value = float(System(substrate, state).sia().phi)
        assert direct != preset_value  # the customization has an effect
        result = sweep(substrate, states=[state], parallel=False)
        assert float(result.df["phi"].iloc[0]) == direct
        # The table still reports the active version name.
        assert result.df["formalism"].iloc[0] == "IIT_3_0"


@pytest.mark.parametrize(
    "value",
    [
        1.5,
        np.array([1.5, np.nan]),
        {"x": [np.arange(3), math.nan]},
        pd.DataFrame({"x": [1, 2]}),
    ],
    ids=["number", "array", "dictionary", "table"],
)
def test_sweeps_are_equal_if_their_results_are(value):
    def run(value, **kwargs):
        given = {"states": [(0, 0, 0), (1, 0, 0)], **kwargs}
        return sweep(_fig1a(), **given, compute=lambda _: value)

    result = run(value)
    assert result == run(deepcopy(value))
    assert result != run("another value")
    assert result != run(value, states=[(0, 0, 0)])
    assert result != object()


def test_a_sweep_records_its_settings():
    """Two results with different settings are different, also if the values are equal."""
    options = {"states": [(1, 0, 0)], "compute": len}
    with config.override(precision=6):
        rough = sweep(_fig1a(), **options)
        one = sweep(_fig1a(), **options, formalisms="IIT_3_0")
        two = sweep(_fig1a(), **options, formalisms=["IIT_3_0", "IIT_4_0_2023"])
    assert rough.config.numerics.precision == 6
    assert rough != sweep(_fig1a(), **options)
    assert one.config.formalism.iit.version == "IIT_3_0"
    # The preset of each version is applied to the active configuration.
    assert two.config == rough.config


def test_flat_label_subset_is_one_subset_like_indices():
    """A flat sequence of labels is one subset, as analyze(subset=...) reads it."""
    substrate = examples.basic_substrate()
    with config.override(**presets.iit4_2023):
        by_label = sweep(substrate, states=[(1, 0, 0)], subsets=("A", "B"))
        by_index = sweep(substrate, states=[(1, 0, 0)], subsets=(0, 1))
    assert len(by_label.df) + len(by_label.skipped) == 1
    assert list(by_label.df["phi"]) == list(by_index.df["phi"])


# ---- axis normalization ----


def _fig1a():
    return examples.iit4_2023_fig1a_substrate()


def test_iterator_axes_survive_several_formalisms_and_substrates():
    import itertools

    substrate = _fig1a()
    result = sweep(
        substrate,
        states=itertools.product([0, 1], repeat=len(substrate)),
        formalisms=["IIT_4_0_2023", "IIT_4_0_2026"],
        progress=False,
    )
    assert len(result.df) == 2 * 2 ** len(substrate)
    result = sweep(
        [substrate, substrate],
        states=[(1, 0, 0)],
        subsets=itertools.combinations(range(3), 2),
        progress=False,
    )
    assert len(result.df) == 2 * 3


@pytest.fixture(scope="module")
def mixed_subset_sweep():
    return sweep(
        _fig1a(),
        states=(1, 0, 0),
        subsets=[("A", "B"), (1, "A"), (1, 0), (0, 1, 2)],
        progress=False,
    )


def test_the_same_system_given_in_several_ways_has_one_row(mixed_subset_sweep):
    assert list(mixed_subset_sweep.df.subset) == [("A", "B"), ("A", "B", "C")]


def test_every_table_gives_a_system_by_its_labels():
    names, state, units = ["V1", "MT", "PFC"], (1, 0, 0), (2, 1)
    substrate = pyphi.Substrate(_fig1a().tpm, unit_labels=names)
    posterior = pyphi.estimate_substrate(
        np.eye(3, dtype=int), regime="observational", unit_labels=names
    )
    analysis = pyphi.analyze(substrate, state, subset=units)
    results = {
        "analysis": analysis,
        "sia": analysis.sia,
        "IIT 3.0": pyphi.analyze(
            substrate, state, subset=units, formalism="IIT_3_0"
        ).sia,
        "trajectory": analyze_trajectory(substrate, [state], subset=units),
        "sweep": sweep(substrate, states=[state], subsets=[units]),
        "posterior": pyphi.phi_posterior(
            posterior, state, subset=units, n_samples=1, seed=0
        ),
    }
    shown = {name: result.to_pandas()["subset"][0] for name, result in results.items()}
    assert shown == dict.fromkeys(results, ("MT", "PFC"))


def test_mixed_subset_sweep_round_trips(mixed_subset_sweep, tmp_path):
    path = tmp_path / "mixed.json"
    mixed_subset_sweep.save(path)
    assert SweepResult.load(path) == mixed_subset_sweep


def test_duplicate_formalisms_run_once():
    with config.override(**presets.iit3):
        result = sweep(
            examples.basic_substrate(),
            states=(1, 0, 0),
            formalisms=["iit3", "IIT_3_0", "IIT_3_0"],
            progress=False,
        )
    assert len(result.df) == 1


def test_repeated_states_are_analyzed_once_and_have_one_row_each():
    """An average over the rows is then an average over the states that were drawn."""
    analyzed = []

    def number(system):
        analyzed.append(system.state)
        return len(analyzed)

    states = [(1, 0, 0), (0, 0, 0), (1, 0, 0)]
    result = sweep(_fig1a(), states=states, compute=number, parallel=False)
    assert analyzed == states[:2]
    assert list(result.df.state) == states
    assert list(result.df.value) == result.results == [1, 2, 1]


def test_campaign_merges_subset_spellings_and_keeps_repeated_states(tmp_path):
    campaign = Campaign.sweep(
        _fig1a(), states=[(1, 0, 0), (1, 0, 0)], subsets=[(0, 1), ("A", "B"), (1, 0)]
    ).write(tmp_path / "campaign")
    assert campaign.n_cells == 2


def test_subsets_none_is_the_whole_system():
    result = sweep(_fig1a(), states=[(1, 0, 0)], subsets=None, progress=False)
    assert list(result.df.subset) == [("A", "B", "C")]


@pytest.mark.parametrize(
    ("subsets", "match"),
    [
        ([(0, 1), "full"], "expected a list or tuple"),
        (("A", 0), "more than once"),
        ((True, False), "boolean"),
        ([(0, 5)], "out of range"),
    ],
)
def test_invalid_subsets_raise_before_computing(subsets, match):
    with pytest.raises((TypeError, ValueError), match=match):
        sweep(_fig1a(), states=(1, 0, 0), subsets=subsets)


def test_boolean_state_array_is_one_state():
    import numpy as np

    result = sweep(_fig1a(), states=np.array([True, False, False]), progress=False)
    assert list(result.df.state) == [(1, 0, 0)]


def test_unknown_states_mode_message_describes_states():
    with pytest.raises(ValueError, match="one state tuple"):
        sweep(_fig1a(), states="bogus")


def test_callable_scalar_fills_a_value_column():
    result = sweep(_fig1a(), states=[(1, 0, 0)], compute=_forty_two, progress=False)
    assert "phi" not in result.df.columns
    assert result.df.value.tolist() == [42]


def test_a_function_that_returns_an_analysis_adds_no_second_subset_column(tmp_path):
    result = sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0)],
        subsets=[(0, 1), (0, 1, 2)],
        compute=System.sia,
    )
    assert result.df.columns.is_unique
    assert result.df["subset"].tolist() == [("A", "B"), ("A", "B", "C")]
    assert result.df["phi"].tolist() == [sia.phi for sia in result.results]
    result.save(path := tmp_path / "sweep.json")
    assert SweepResult.load(path) == result


def _several_values(system):
    distinction = system.distinction((0,))
    return {
        "phi": distinction.phi,
        "purview": distinction.effect_purview,
        "partition": distinction.effect.partition,
        "state": "a second column with this name would be ambiguous",
    }


def test_each_key_of_a_dictionary_is_a_column(tmp_path):
    result = sweep(_fig1a(), states=[(1, 0, 0), (0, 0, 0)], compute=_several_values)
    axes = ["substrate", "formalism", "subset", "state"]
    # A partition can't be saved in a table. It is still in the results.
    assert list(result.df.columns) == [*axes, "phi", "purview"]
    assert result.df["phi"].tolist() == [values["phi"] for values in result]
    assert result.df["purview"].tolist() == [values["purview"] for values in result]
    result.save(path := tmp_path / "sweep.json")
    assert SweepResult.load(path) == result


def test_callable_object_adds_no_invented_columns():
    result = sweep(_fig1a(), states=[(1, 0, 0)], compute=_an_object, progress=False)
    assert list(result.df.columns) == ["substrate", "formalism", "subset", "state"]


def _forty_two(system):
    return 42


def _an_object(system):
    return object()


@pytest.mark.parametrize("compute", ["sia", "ces"])
@pytest.mark.parametrize(
    ("name", "kwargs", "state"),
    [
        pytest.param(
            "IIT_3_0",
            {"seed": 52, "n": 3},
            (0, 0, 1),
            marks=skip_if_no_emd_backend,
            id="iit3",
        ),
        pytest.param(
            "IIT_4_0_2026",
            {"seed": 18, "n": 3, "alphabet": (3, 2, 2)},
            (1, 1, 1),
            id="2026-kary",
        ),
        pytest.param(
            "IIT_4_0_2023",
            {"seed": 18, "n": 3, "alphabet": (3, 2, 2)},
            (1, 1, 1),
            id="2023-kary",
        ),
    ],
)
def test_every_subset_row_matches_a_direct_analysis(name, kwargs, state, compute):
    """Each row of a sweep over every subset equals the analysis of that
    subset computed directly."""
    from pyphi import analyze
    from test.hypothesis_utils import random_substrate

    def approx(x):
        return pytest.approx(x, rel=1e-10, abs=1e-10)

    substrate = random_substrate(**kwargs)
    with config.override(**presets.by_name[name]):
        result = sweep(
            substrate,
            states=[state],
            subsets="all",
            formalisms=[name],
            compute=compute,
            parallel=False,
        )
        direct = {
            tuple(row["subset"]): analyze(
                substrate, state, subset=tuple(row["subset"]), parallel=False
            )
            for _, row in result.df.iterrows()
        }
    assert len(direct) == 2**substrate.size - 1 - len(result.skipped)
    assert any(a.phi > 0 for a in direct.values())
    for _, row in result.df.iterrows():
        analysis = direct[tuple(row["subset"])]
        assert row["phi"] == approx(analysis.phi)
        if name != "IIT_3_0":
            assert row["normalized_phi"] == approx(analysis.sia.normalized_phi)
        if compute == "ces":
            ces = analysis.ces
            assert row["n_distinctions"] == len(ces.distinctions)
            assert row["sum_phi_d"] == approx(
                sum(float(d.phi) for d in ces.distinctions)
            )
            if name != "IIT_3_0":
                assert row["big_phi"] == approx(analysis.big_phi)
                assert row["sum_phi_r"] == approx(ces.sum_phi_relations)
