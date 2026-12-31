"""Tests for pyphi.macro.units: MacroUnit value objects and mappings."""

import numpy as np
import pytest

from pyphi.convert import le_index2state
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.utils import all_states


class TestMacroUnitConstruction:
    def test_minimal_identity_unit(self):
        unit = MacroUnit(constituents=(0,), update_grain=1, mapping=(0, 1))
        assert unit.micro_constituents == (0,)
        assert unit.micro_grain == 1

    def test_micro_constituents_sorted_union(self):
        unit = MacroUnit(constituents=(3, 1), update_grain=1, mapping=(0, 0, 0, 1))
        assert unit.micro_constituents == (1, 3)

    def test_micro_grain_is_product_down_hierarchy(self):
        inner = MacroUnit(constituents=(0, 1), update_grain=2, mapping=(0,) * 15 + (1,))
        outer = MacroUnit(
            constituents=(inner,), update_grain=3, mapping=(0, 1, 1, 0, 0, 1, 1, 0)
        )
        assert inner.micro_grain == 2
        assert outer.micro_grain == 6
        assert outer.micro_constituents == (0, 1)

    def test_empty_constituents_rejected(self):
        with pytest.raises(ValueError, match="constituent"):
            MacroUnit(constituents=(), update_grain=1, mapping=(0, 1))

    def test_update_grain_below_one_rejected(self):
        with pytest.raises(ValueError, match="grain"):
            MacroUnit(constituents=(0,), update_grain=0, mapping=(0, 1))

    def test_wrong_mapping_length_rejected(self):
        with pytest.raises(ValueError, match="mapping"):
            MacroUnit(constituents=(0, 1), update_grain=1, mapping=(0, 1))

    def test_nonbinary_mapping_entry_rejected(self):
        with pytest.raises(ValueError, match="mapping"):
            MacroUnit(constituents=(0,), update_grain=1, mapping=(0, 2))

    def test_nonsurjective_mapping_rejected(self):
        with pytest.raises(ValueError, match="both"):
            MacroUnit(constituents=(0,), update_grain=1, mapping=(0, 0))

    def test_overlapping_constituents_rejected(self):
        inner = MacroUnit(constituents=(0,), update_grain=1, mapping=(0, 1))
        with pytest.raises(ValueError, match="overlap"):
            MacroUnit(constituents=(inner, 0), update_grain=1, mapping=(0, 0, 0, 1))

    def test_mismatched_constituent_grains_rejected(self):
        deep = MacroUnit(constituents=(0,), update_grain=2, mapping=(0, 0, 0, 1))
        with pytest.raises(ValueError, match="grain"):
            MacroUnit(constituents=(deep, 2), update_grain=1, mapping=(0, 0, 0, 1))

    def test_apportionment_overlapping_constituents_rejected(self):
        with pytest.raises(ValueError, match="apportionment"):
            MacroUnit(
                constituents=(0, 1),
                update_grain=1,
                mapping=(0, 0, 0, 1),
                background_apportionment=(1,),
            )

    @pytest.mark.parametrize("kind", [np.int64, np.uint8])
    def test_numpy_integers_and_booleans_become_python_integers(self, kind):
        states = np.array(list(all_states(2)))
        unit = MacroUnit(
            constituents=kind([0, 1]),
            update_grain=kind(1),
            mapping=states.sum(axis=1) > 0,
            background_apportionment=kind([2]),
        )
        assert unit == MacroUnit((0, 1), 1, (0, 1, 1, 1), (2,))
        values = (*unit.constituents, *unit.mapping, *unit.background_apportionment)
        assert {type(value) for value in (*values, unit.update_grain)} == {int}

    @pytest.mark.parametrize("constituent", [True, 0.0, "A"])
    def test_other_constituents_are_refused(self, constituent):
        with pytest.raises(TypeError, match=r"constituent.*must be an integer"):
            MacroUnit((constituent, 1), 1, (0, 1, 1, 1))

    def test_frozen(self):
        unit = MacroUnit(constituents=(0,), update_grain=1, mapping=(0, 1))
        with pytest.raises(AttributeError):
            unit.update_grain = 2


class TestStateFrom:
    def test_identity_unit(self):
        unit = MacroUnit(constituents=(0,), update_grain=1, mapping=(0, 1))
        assert unit.state_from(((0,),)) == 0
        assert unit.state_from(((1,),)) == 1

    def test_history_length_validated(self):
        unit = MacroUnit(constituents=(0,), update_grain=2, mapping=(0, 0, 0, 1))
        with pytest.raises(ValueError, match="history"):
            unit.state_from(((0,),))

    def test_entry_shape_validated(self):
        unit = MacroUnit(constituents=(0, 1), update_grain=1, mapping=(0, 0, 0, 1))
        with pytest.raises(ValueError, match="state"):
            unit.state_from(((0,),))

    def test_constituent_order_pins_truth_table_digits(self):
        # Mapping is over constituents in GIVEN order (3 first), while
        # state_from input columns follow sorted U^J = (1, 3).
        # mapping index = digits (state(3), state(1)) little-endian:
        # ON iff constituent 3 is ON and constituent 1 is OFF -> index 1.
        unit = MacroUnit(constituents=(3, 1), update_grain=1, mapping=(0, 1, 0, 0))
        # columns ordered by micro index: (state(1), state(3))
        assert unit.state_from(((0, 1),)) == 1
        assert unit.state_from(((1, 0),)) == 0
        assert unit.state_from(((1, 1),)) == 0

    def test_updates_oldest_first_newest_slowest(self):
        # tau = 2 over one constituent; digits = (oldest, newest).
        # mapping index 1 = (1, 0): ON in the OLD update only.
        unit = MacroUnit(constituents=(5,), update_grain=2, mapping=(0, 1, 0, 0))
        assert unit.state_from(((1,), (0,))) == 1
        assert unit.state_from(((0,), (1,))) == 0

    def test_meso_composition_hand_checked(self):
        # inner: over micro (0, 1), grain 1, ON iff both ON
        inner = MacroUnit(constituents=(0, 1), update_grain=1, mapping=(0, 0, 0, 1))
        # outer: over (inner,), grain 2, ON iff inner ON at the NEWER
        # of its two updates: digits (old, new) -> indices 2, 3 are ON
        outer = MacroUnit(constituents=(inner,), update_grain=2, mapping=(0, 0, 1, 1))
        # micro history: two updates of (u0, u1), oldest first
        assert outer.state_from(((0, 0), (1, 1))) == 1
        assert outer.state_from(((1, 1), (0, 1))) == 0
        assert outer.state_from(((1, 1), (1, 1))) == 1

    def test_numpy_digits_preserve_the_ninth_bit(self):
        # The final bit contributes 256, beyond an unsigned byte.
        gate = blackbox(1, 9, (0,))
        history = ((0,),) * 8 + ((1,),)
        child = MacroUnit((0,), 1, np.array([0, 1], dtype=np.uint8))
        assert MacroUnit((child,), 9, gate).state_from(history) == 1
        assert MacroUnit((0,), 9, gate).state_from(np.uint8(history)) == 1

    def test_micro_mapping_identity(self):
        unit = MacroUnit(constituents=(0,), update_grain=1, mapping=(0, 1))
        assert unit.micro_mapping == (0, 1)

    def test_micro_mapping_matches_state_from(self):
        inner = MacroUnit(constituents=(2, 0), update_grain=1, mapping=(0, 1, 1, 0))
        outer = MacroUnit(constituents=(inner,), update_grain=2, mapping=(0, 1, 1, 0))
        n = len(outer.micro_constituents)
        tau = outer.micro_grain
        for index in range(2 ** (n * tau)):
            digits = le_index2state(index, n * tau)
            history = tuple(digits[t * n : (t + 1) * n] for t in range(tau))
            assert outer.micro_mapping[index] == outer.state_from(history)


class TestMappingConstructors:
    def test_micro_unit_is_identity(self):
        unit = micro_unit(3)
        assert unit.micro_constituents == (3,)
        assert unit.micro_grain == 1
        assert unit.micro_mapping == (0, 1)

    def test_numpy_dimensions_preserve_table_sizes(self):
        # 2**8 cannot be represented by an unsigned byte.
        last = (0,) * 128 + (1,) * 128
        assert blackbox(1, np.uint8(8), (0,)) == last
        assert blackbox(np.uint8(8), 1, (7,)) == last
        assert coarse_grain(np.uint8(8), {8}) == (0,) * 255 + (1,)

    def test_coarse_grain_both_on(self):
        # Example 2's mapping: ON iff both constituents ON
        assert coarse_grain(2, on_counts={2}) == (0, 0, 0, 1)

    def test_coarse_grain_at_least_one(self):
        assert coarse_grain(2, on_counts={1, 2}) == (0, 1, 1, 1)

    def test_coarse_grain_invalid_counts_rejected(self):
        with pytest.raises(ValueError, match="count"):
            coarse_grain(2, on_counts={3})

    def test_coarse_grain_degenerate_rejected(self):
        with pytest.raises(ValueError, match="both"):
            MacroUnit(
                constituents=(0, 1),
                update_grain=1,
                mapping=coarse_grain(2, on_counts=set()),
            )

    def test_blackbox_single_output_final_update(self):
        # Example 3's mapping: 4 constituents, tau = 2, output = local
        # index 2 (C); state = C at the final update.
        table = blackbox(4, update_grain=2, output_constituents=(2,))
        assert len(table) == 2**8
        for index in (0, 5, 64, 127, 200, 255):
            digits = le_index2state(index, 8)
            final = digits[4:]
            assert table[index] == final[2]

    def test_blackbox_multiple_outputs_all_on(self):
        table = blackbox(2, update_grain=1, output_constituents=(0, 1))
        assert table == (0, 0, 0, 1)

    def test_blackbox_output_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="output"):
            blackbox(2, update_grain=1, output_constituents=(2,))

    def test_blackbox_no_outputs_rejected(self):
        with pytest.raises(ValueError, match="output"):
            blackbox(2, update_grain=1, output_constituents=())

    @pytest.mark.parametrize("bad_n", [-2, -1, 0, False, True, 1.5])
    def test_coarse_grain_nonpositive_or_bool_num_constituents_rejected(self, bad_n):
        with pytest.raises(ValueError, match="num_constituents"):
            coarse_grain(bad_n, on_counts=(0,))

    @pytest.mark.parametrize(
        "bad_counts", [(True,), (False,), (np.bool_(True),), (1.0,)]
    )
    def test_coarse_grain_bool_or_float_on_counts_rejected(self, bad_counts):
        with pytest.raises(ValueError, match="on_counts"):
            coarse_grain(2, on_counts=bad_counts)

    @pytest.mark.parametrize("bad_grain", [-2, -1, 0, False, True, 1.5])
    def test_blackbox_nonpositive_or_bool_update_grain_rejected(self, bad_grain):
        with pytest.raises(ValueError, match="update_grain"):
            blackbox(2, update_grain=bad_grain, output_constituents=(0,))

    @pytest.mark.parametrize("bad_n", [-1, 0, False, True, 1.5])
    def test_blackbox_nonpositive_or_bool_num_constituents_rejected(self, bad_n):
        with pytest.raises(ValueError, match="num_constituents"):
            blackbox(bad_n, update_grain=1, output_constituents=(0,))

    @pytest.mark.parametrize(
        "bad_outputs", [(False,), (True,), (0, True), (np.bool_(False),)]
    )
    def test_blackbox_bool_output_constituents_rejected(self, bad_outputs):
        with pytest.raises(ValueError, match="bool"):
            blackbox(2, update_grain=1, output_constituents=bad_outputs)

    @pytest.mark.parametrize("bad_outputs", [(0.0,), (1.0,)])
    def test_blackbox_float_output_constituents_rejected(self, bad_outputs):
        with pytest.raises(ValueError, match="integer"):
            blackbox(2, update_grain=1, output_constituents=bad_outputs)


def test_negative_background_apportionment_rejected():
    with pytest.raises(ValueError, match="negative"):
        MacroUnit(
            (0, 1),
            1,
            coarse_grain(2, (1, 2)),
            background_apportionment=(-1,),
        )
