"""A unit's state is given by its position in the list of states, or by its name."""

from dataclasses import replace

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import serialize
from pyphi.actual import Transition
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.exceptions import InvalidTPM
from pyphi.formalism.iit4 import _large_systems
from pyphi.formalism.iit4 import _upper_bound_mip
from pyphi.measures.distribution import absolute_information_density
from pyphi.measures.protocols import MeasureRegistry
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG


@MeasureRegistry("measures at one state", ("p", "q", "state")).register("DENSITY_AT")
def _density_at(p, q, state):
    """A measure of two repertoires at one state."""
    return absolute_information_density(p, q).squeeze()[state]


def _independent_units():
    t = np.array([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.125, 0.25, 0.625]])
    u = np.array([[0.75, 0.25], [0.125, 0.875]])
    return Substrate.from_factors(
        [t, u], parents=[(0,), (1,)], state_space=[("low", "mid", "high"), (0, 1)]
    )


@pytest.mark.parametrize(
    "names", [(1, 0), (-1, 1), (1, 2), (0.5, 1.5), ("off", 1), (0, None)]
)
def test_names_of_states_are_strings(names):
    """Another integer would have two meanings: the state's name and its position."""
    table = np.array([[0.9, 0.1], [0.2, 0.8]])
    for build in (
        lambda: Substrate(np.array([[0.1], [0.8]]), state_space=names),
        lambda: Substrate.from_factors([table], [(0,)], state_space=[names]),
        lambda: FactoredTPM([table], state_space=np.array(names, dtype=object)),
    ):
        with pytest.raises(InvalidTPM, match="use strings, such as"):
            build()


@pytest.mark.parametrize("states", [(0, 1), np.arange(2), [[0.0, 1.0]], (False, True)])
def test_the_positions_can_be_given_as_states(states):
    substrate = Substrate(np.array([[0.1], [0.8]]), state_space=states)
    assert substrate == Substrate(np.array([[0.1], [0.8]]))
    assert substrate.state_space == ((0, 1),)
    assert all(type(state) is int for state in substrate.state_space[0])


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_names_and_positions_give_the_same_results(direction):
    substrate = _independent_units()
    parts = JointPartition(Part((0,), (1,)), Part((1,), (0,)))
    # The purview is given as (1, 0), so the state of unit 1 comes first.
    named, positions = (1, "high"), (1, 2)
    with IIT_4_CONFIG:
        system = System(substrate, ("mid", 1))
        assert system == System(substrate, (1, 1))
        assert Transition(substrate, ("mid", 1), ("low", 0), (0,), (0,)) == (
            Transition(substrate, (1, 1), (0, 0), (0,), (0,))
        )
        for query in (
            lambda state: system.forward_probability(direction, (0, 1), (1, 0), state),
            lambda state: system.forward_repertoire(direction, (0, 1), (1, 0), state),
            lambda state: system.effect_repertoire((1, 0), (0,), mechanism_state=state),
            lambda state: system.partitioned_repertoire(
                direction,
                parts,
                state=state[::-1],
                mechanism_state=state[::-1],
                mechanism_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            ),
        ):
            np.testing.assert_array_equal(query(named), query(positions))


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_impossible_states_are_refused(direction):
    with IIT_4_CONFIG:
        substrate = _independent_units()
        with pytest.raises(
            ValueError, match=r"'low', 'mid', 'high', or by position 0 to 2"
        ):
            System(substrate, ("off", 0))
        with pytest.raises(
            ValueError, match=r"unit 1 has no state '1'. Its states are 0, 1"
        ):
            System(substrate, ("low", "1"))
        system = System(substrate, ("low", 0))
        for other in [(0,), (1,)]:
            for bad in [-1, 3, "off", 0.5, None]:
                with pytest.raises(ValueError, match="Invalid state"):
                    system.forward_probability(
                        direction, (0,), other, (0,), mechanism_state=(bad,)
                    )
                with pytest.raises(ValueError, match="Invalid state"):
                    system.forward_repertoire(direction, other, (0,), (bad,))
                with pytest.raises(ValueError, match="Invalid state"):
                    system.effect_repertoire((0,), other, mechanism_state=(bad,))
        # Entries move with their units. Only the first unit admits index 2.
        assert system.forward_probability(direction, (0,), (1, 0), (1, 2)) == (
            system.forward_probability(direction, (0,), (0, 1), (2, 1))
        )
        with pytest.raises(ValueError, match="unit 1"):
            system.forward_probability(direction, (0,), (1, 0), (2, 1))
        for bad in [(0,), 0, "low", {0: 0, 1: 0}]:
            with pytest.raises(ValueError, match="one entry per unit"):
                system.forward_probability(direction, (0,), (1, 0), bad)


def test_no_false_tie_from_negative_position():
    with IIT_4_CONFIG:
        system = System(_independent_units(), (0, 0))
        with pytest.raises(ValueError, match="Invalid state"):
            system.intrinsic_specification(
                Direction.EFFECT,
                (1,),
                (1,),
                states=[(0,), (-2,)],
                specification_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            )


@pytest.mark.parametrize("name", ["cause_info", "effect_info", "cause_effect_info"])
def test_stateful_distance_follows_supplied_order(name):
    with IIT_4_CONFIG:
        system = System(examples.iit4_2023_fig1a_substrate(), (0, 1, 1))

        def info(units, state):
            return getattr(system, name)(
                units, units, state=state, repertoire_distance=_density_at
            )

        expected = info((0, 2), (1, 0))
        assert expected != info((0, 2), (0, 1))
        assert info(("C", "A"), [False, np.bool_(True)]) == expected
        with pytest.raises(ValueError, match="Invalid state"):
            info((0, 2), (1, -2))


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_partition_and_mip_validate_a_supplied_position(direction):
    with IIT_4_CONFIG:
        system = System(examples.iit4_2023_fig1a_substrate(), (0, 1, 1))
        units = (0, 2)
        mip = system.find_mip(direction, units, units)
        bad = replace(mip.specified_state, state=(-1, 1), _ties=())
        with pytest.raises(ValueError, match="Invalid state"):
            system.find_mip(direction, units, units, state=bad)
        with pytest.raises(ValueError, match="Invalid state"):
            system.evaluate_partition(direction, units, units, mip.partition, state=bad)


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_model_indices_are_scalars_and_serialize(fmt):
    with IIT_4_CONFIG:
        system = System(examples.iit4_2023_fig1a_substrate(), (0, 1, 1))
        result = system.find_mip(Direction.CAUSE, (0, 2), (0, 2))
        spec = replace(
            result.specified_state,
            state=(np.bool_(True), True),
            runner_up_state=(np.int64(1), np.uint64(0)),
            _ties=(),
        )
        assert all(type(i) is int for i in spec.state + spec.runner_up_state)
        restored = serialize.loads(serialize.dumps(spec, format=fmt), format=fmt)
        assert restored.state == (1, 1)
        assert restored.runner_up_state == (1, 0)
        with pytest.raises(TypeError):
            replace(spec, state=(0.5, 0))


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_partition_distance_keeps_its_iit3_state_argument(direction):
    units = (0, 2)
    system = System(examples.iit4_2023_fig1a_substrate(), (0, 1, 1))
    with IIT_4_CONFIG:
        specified = system.find_mip(direction, units, units).specified_state
        specified = replace(specified, state=(1, 0), _ties=())
    with IIT_3_CONFIG:
        system = System(examples.iit4_2023_fig1a_substrate(), (0, 1, 1))
        part = system.find_mip(direction, units, units).partition
        direct = system.evaluate_partition(
            direction,
            units,
            units,
            part,
            state=(1, 0),
            mechanism_measure=_density_at,
        )
        expected = _density_at(direct.repertoire, direct.partitioned_repertoire, (1, 0))
        assert direct.phi == pytest.approx(float(expected), abs=1e-6)
        assert direct.specified_state is None
        with_specification = system.evaluate_partition(
            direction,
            units,
            units,
            part,
            state=specified,
            mechanism_measure=_density_at,
        )
        assert with_specification.phi == direct.phi
        assert with_specification.specified_state is specified
        ordered = system.evaluate_partition(
            direction,
            units,
            ("C", "A"),
            part,
            state=[False, np.bool_(True)],
            mechanism_measure=_density_at,
        )
        assert ordered.phi == direct.phi
        for result in (direct, ordered):
            assert result.purview_label
            assert result.state_margin is None
            assert repr(result)
            for fmt in ("json", "msgpack"):
                raw = serialize.dumps(result, format=fmt)
                assert serialize.loads(raw, format=fmt) == result
        with pytest.raises(ValueError, match=r"IIT 3\.0 has no specified states"):
            system.find_mip(direction, units, (), state=(1, 0))
        with pytest.raises(ValueError, match="Invalid state"):
            system.evaluate_partition(
                direction,
                units,
                units,
                part,
                state=(-1, 0),
                mechanism_measure=_density_at,
            )


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_partitioned_repertoire_checks_the_whole_state_before_a_zero(direction):
    with IIT_4_CONFIG:
        system = System(Substrate.from_factors([np.eye(2)] * 2, [(0,), (1,)]), (0, 1))
        part = JointPartition(Part((0,), (0,)), Part((1,), (1,)))

        def probability(state):
            return system.partitioned_repertoire(
                direction,
                part,
                state=state,
                mechanism_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            )

        assert probability([True, np.bool_(True)]) == 0
        for bad in [(-1, 1), (1, 2), (1, 0.5), (1,), (1, 1, 1)]:
            with pytest.raises(ValueError):
                probability(bad)
        assert system.partitioned_repertoire(
            direction, part, mechanism_measure="L1"
        ).shape == (2, 2)


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_parts_receive_their_own_mechanism_state(direction):
    with IIT_4_CONFIG:
        system = System(
            Substrate.from_factors([np.eye(2)] * 3, [(0,), (1,), (2,)]),
            (0, 1, 0),
        )
        part = JointPartition(Part((0, 2), (0, 2)), Part((1,), (1,)))
        assert part.mechanism == (0, 2, 1)
        assert part.purview == (0, 1, 2)

        def probability(mechanism_state):
            return system.partitioned_repertoire(
                direction,
                part,
                state=(1, 0, 1),
                mechanism_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
                mechanism_state=mechanism_state,
            )

        assert probability(None) == 0
        assert probability([True, np.int64(1), 0]) == 1
        assert probability((1, 0, 1)) == 0
        for bad in [(0, 0, -1), (0, 0, 2), (0, 0, 0.5), (1,), (0, 0, 1, 1)]:
            with pytest.raises(ValueError):
                probability(bad)


def test_partitioned_effect_distribution_accepts_empty_mechanism_part():
    with IIT_3_CONFIG:
        system = System(Substrate.from_factors([np.eye(2)] * 2, [(0,), (1,)]), (0, 0))
        part = JointPartition(Part((), (1,)), Part((0,), (0,)))

        def distribution(direction, mechanism_state):
            return system.partitioned_repertoire(
                direction, part, mechanism_measure="L1", mechanism_state=mechanism_state
            )

        np.testing.assert_array_equal(
            distribution(Direction.EFFECT, (1,)), [[0, 0], [0.5, 0.5]]
        )
        with pytest.raises(ValueError):
            distribution(Direction.EFFECT, (-1,))
        with pytest.raises(TypeError, match="accepts no state overrides"):
            distribution(Direction.CAUSE, (1,))


def test_partition_kwargs_follow_the_partition_mechanism_in_iit3():
    with IIT_3_CONFIG:
        system = System(
            Substrate.from_factors([np.eye(2)] * 3, [(0,), (1,), (2,)]),
            (0, 1, 0),
        )
        part = JointPartition(Part((0, 2), (0, 2)), Part((1,), (1,)))
        override = {"mechanism_state": (1, 1, 0)}
        units = (0, 1, 2)
        for mechanism in (units, units[::-1]):
            ria = system.evaluate_partition(
                Direction.EFFECT,
                mechanism,
                units,
                part,
                partitioned_repertoire_kwargs=override,
            )
            assert ria.partitioned_repertoire[1, 0, 1] == 1
            assert ria.repertoire[0, 1, 0] == 1
            assert override == {"mechanism_state": (1, 1, 0)}


def test_wrong_pin_type_identifies_the_expected_specification():
    with IIT_4_CONFIG:
        system = System(examples.iit4_2023_fig1a_substrate(), (0, 1, 1))
        args = Direction.CAUSE, (0,), (2,)
        part = system.find_mip(*args).partition
        with pytest.raises(TypeError, match="StateSpecification"):
            system.evaluate_partition(*args, part, state=(0,))
        with pytest.raises(TypeError, match="StateSpecification"):
            system.find_mip(*args, state=(0,))
        with pytest.raises(TypeError, match="SystemStateSpecification"):
            system.sia(system_state=(0, 0, 0))


def test_all_given_states_are_checked_before_the_search(monkeypatch):
    monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
    monkeypatch.setattr(_upper_bound_mip, "MAX_EXACT_UNITS", 1)
    with IIT_4_CONFIG, config.override(mip_search="UPPER_BOUND", parallel=False):
        t = np.array([[0.875, 0.125], [0.125, 0.875]])
        system = System(Substrate.from_factors([t] * 3, [(2,), (0,), (1,)]), (1, 0, 1))
        result = system.sia()
        state = result.system_state
        cause = state.cause
        clone = replace(cause, state=tuple(map(np.bool_, cause.state)), _ties=())
        clone.set_ties((clone,))
        replay = system.sia(system_state=replace(state, cause=clone))
        assert replay.phi == result.phi
        assert replay.cause.selectivity == result.cause.selectivity

        def unexpected(*args, **kwargs):
            pytest.fail("the search began with a malformed state")

        monkeypatch.setattr(_upper_bound_mip, "find_system_mip", unexpected)
        for positions in [(-1, 1, 0), (2, 1, 0), (0, 1), (1, 1, 0, 0)]:
            other = replace(cause, state=positions, _ties=())
            tied = replace(cause, _ties=(cause, other))
            with pytest.raises(ValueError):
                system.sia(system_state=replace(state, cause=tied))


def test_transition_coerces_custom_state_labels():
    sub = Substrate(
        np.array([[0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9]]),
        state_space=("off", "on"),
        unit_labels=("A", "B"),
    )
    t = Transition(sub, ("on", "off"), ("off", "on"), ("A", "B"), ("A", "B"))
    assert t.before_state == (1, 0)
    assert t.after_state == (0, 1)
