"""A substrate's transition probabilities as one dense, read-only array.

:meth:`Substrate.joint_tpm <pyphi.substrate.Substrate.joint_tpm>` returns a
:class:`JointTPM`. It is meant for inspecting, displaying and exporting a TPM.
PyPhi itself computes with the :class:`~pyphi.core.tpm.factored.FactoredTPM`
that a substrate stores, whose size does not grow exponentially with the number
of units.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from pyphi.display import LOW
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.exceptions import InvalidTPM
from pyphi.models.pandas import ToPandasMixin
from pyphi.utils import all_states
from pyphi.utils import np_hash

from . import _display
from ._unit_ops import FixedStates
from ._unit_ops import condition as _condition
from ._unit_ops import resolve_fixed_map as _resolve_fixed_map


class JointTPM(Displayable, ToPandasMixin):
    """A substrate's transition probabilities as one dense, read-only array.

    Entry ``[*s, i, v]`` is the probability that unit ``i`` is in state ``v`` next
    when the current state of the substrate is ``s``. Index the object directly to
    read it, or take the whole array with ``np.asarray(joint)``.
    :meth:`Substrate.joint_tpm <pyphi.substrate.Substrate.joint_tpm>` returns one.

    Parameters
    ----------
    data : array_like
        The probabilities, with shape
        ``(*alphabet_sizes, n_units, max(alphabet_sizes))``. Entries past a
        unit's own number of states are 0. The data is copied, and its values
        are not checked. For other forms of a TPM, use
        ``pyphi.Substrate(tpm).joint_tpm()``.
    unit_labels : sequence of str, optional
        One display label per unit.
    alphabet_sizes : sequence of int, optional
        The number of states of each unit. ``None`` reads them from the sizes of
        the first ``n_units`` axes of ``data``. Give them when some of those
        axes have size 1 because a unit is held in one state.

    Raises
    ------
    pyphi.exceptions.InvalidTPM
        If ``data`` has another shape, or the number of labels is not the number of
        units.

    Notes
    -----
    The array gives the next state of each unit separately. For the probability
    of each next state of the whole substrate, use the state-by-state form
    (:func:`pyphi.convert.state_by_unit2state_by_state`).

    Two instances are equal when their arrays are equal, whatever their labels.

    Examples
    --------
    >>> import pyphi
    >>> substrate = pyphi.Substrate(
    ...     [[0, 0], [0, 1], [1, 0], [1, 1]], unit_labels=("A", "B")
    ... )
    >>> joint = substrate.joint_tpm()
    >>> joint.shape
    (2, 2, 2, 2)

    When A is in state 1 and B in state 0, B is in state 1 next:

    >>> joint[1, 0, 1].tolist()
    [0.0, 1.0]
    """

    __slots__ = ("_alphabet_sizes", "_array", "_unit_labels")

    def __init__(
        self,
        data: ArrayLike,
        unit_labels: Sequence[str] | None = None,
        alphabet_sizes: Sequence[int] | None = None,
    ) -> None:
        self._array = np.array(data, dtype=np.float64)  # copy = eager snapshot
        self._array.setflags(write=False)  # read-only value type
        self._unit_labels = tuple(unit_labels) if unit_labels is not None else None
        shape: tuple[int, ...] = self._array.shape
        n = shape[-2] if len(shape) > 1 else 0
        axes = shape[:n]
        sizes = axes if alphabet_sizes is None else tuple(map(int, alphabet_sizes))
        # An axis has size 1 if its unit is held in one state.
        if (
            shape[n:] != (n, max(sizes, default=0))
            or len(sizes) != n
            or any(axis not in (1, size) for axis, size in zip(axes, sizes, strict=True))
        ):
            given = "" if alphabet_sizes is None else f" and alphabet_sizes={sizes}"
            raise InvalidTPM(
                "a JointTPM needs an array of shape (*alphabet_sizes, n_units, "
                f"max(alphabet_sizes)); got shape {shape}{given}. For other forms of a "
                "TPM, use pyphi.Substrate(tpm).joint_tpm()."
            )
        if self._unit_labels is not None and len(self._unit_labels) != n:
            raise InvalidTPM(
                f"unit_labels has {len(self._unit_labels)} entries; n_units={n}"
            )
        self._alphabet_sizes = sizes

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the array, ``(*alphabet_sizes, n_units, max(alphabet_sizes))``.

        An axis has size 1 instead if :meth:`condition` holds its unit in one state.
        """
        return tuple(int(s) for s in self._array.shape)

    @property
    def n_units(self) -> int:
        """The number of units."""
        # Explicit-alphabet layout: the second-to-last axis is the unit axis.
        return int(self._array.shape[-2])

    def __len__(self) -> int:
        return self.n_units

    @property
    def unit_labels(self) -> tuple[str, ...] | None:
        """The units' display labels, or ``None`` if they were not given."""
        return self._unit_labels

    @property
    def alphabet_sizes(self) -> tuple[int, ...]:
        """The number of states of each unit, in unit order.

        :meth:`condition` does not change them.
        """
        return self._alphabet_sizes

    @property
    def _input_axis_sizes(self) -> tuple[int, ...]:
        """The sizes of the axes for the current state, which are 1 for held units."""
        return tuple(int(s) for s in self._array.shape[: self.n_units])

    def to_array(self) -> NDArray[np.float64]:
        """Return the read-only array of probabilities, without copying it."""
        return self._array

    def __array__(self, dtype: Any = None, copy: Any = None) -> NDArray[np.float64]:
        arr = self._array
        return arr.astype(dtype) if dtype is not None else arr

    def __getitem__(self, key: Any) -> Any:
        return self._array[key]

    def condition(self, fixed: FixedStates) -> JointTPM:
        """Return the TPM with some units held in given current states.

        Parameters
        ----------
        fixed : mapping of int or str to int
            The units to hold, as indices or labels, each with the index of the
            state it is held in.

        Returns
        -------
        JointTPM
            A TPM over the same units, whose array has an axis of size 1 for each
            fixed unit's current state.

        Raises
        ------
        IndexError
            If a unit or state index is out of range.
        ValueError
            If a unit label is unknown or the TPM has no ``unit_labels``.
        """
        checked = _resolve_fixed_map(fixed, self._alphabet_sizes, self._unit_labels)
        return JointTPM(
            _condition(self._array, checked),
            self._unit_labels,
            alphabet_sizes=self._alphabet_sizes,
        )

    def array_equal(self, other: object) -> bool:
        """Return whether an array has the same shape and values as this TPM's array.

        Parameters
        ----------
        other : array_like
            The array to compare with. ``==`` compares only with another
            ``JointTPM``.

        Returns
        -------
        bool
        """
        return np.array_equal(self._array, np.asarray(other))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, JointTPM):
            return NotImplemented
        return np.array_equal(self._array, other._array)

    def __hash__(self) -> int:
        # Adding 0.0 turns ``-0.0`` into ``0.0``, which ``__eq__`` treats as
        # the same value, so that tables that compare equal hash equal.
        return np_hash(self._array + 0.0)

    # ---- display ----

    def unit_labels_for_display(self) -> list[str]:
        """Return the units' labels, or their indices as strings if they have none."""
        return list(self._unit_labels or (str(i) for i in range(self.n_units)))

    def grid_section(self) -> Section:
        """Return the table of probabilities shown when the TPM is displayed.

        Binary TPMs have one column per unit, the probability that it is in state 1
        next. Others have one column for each state of each unit.

        Returns
        -------
        pyphi.display.Section
            The labeled table, with one row per current state.
        """
        n = self.n_units
        a = self.alphabet_sizes
        input_sizes = self._input_axis_sizes
        arr = self._array
        unit_labels = self.unit_labels_for_display()
        if all(size == 2 for size in a):
            grid = _display.state_by_unit_grid(
                unit_labels=unit_labels,
                state_axis_sizes=input_sizes,
                prob_on_for_state=lambda state: [arr[state][i][1] for i in range(n)],
            )
            label = "P(next unit on | current state)"
        else:
            grid = _display.distribution_grid(
                unit_labels=unit_labels,
                alphabet_sizes=a,
                state_axis_sizes=input_sizes,
                dist_for_state=lambda state: [arr[state][i][: a[i]] for i in range(n)],
            )
            label = "P(next unit = state | current state)"
        return Section(label=label, body=(grid,))

    def _describe(self, verbosity: int) -> Description:
        n = self.n_units
        a = self._input_axis_sizes
        total = int(np.prod(a)) if a else 1
        compact = f"JointTPM({n} units, {total} states)"
        if verbosity == LOW:  # skip building the grid for the one-liner form
            return Description(title="JointTPM", compact=compact)
        return Description(
            title="JointTPM",
            subtitle=f"{n} units · {total} states",
            sections=(
                Section(rows=(Row("Units", n), Row("States", total))),
                self.grid_section(),
            ),
            compact=compact,
        )

    def _to_pandas(self):
        import pandas as pd

        n = self.n_units
        a = self.alphabet_sizes
        labels = self.unit_labels_for_display()
        arr = self._array
        states = list(all_states(self._input_axis_sizes))
        if all(size == 2 for size in a):
            data = [[float(arr[s][i][1]) for i in range(n)] for s in states]
            index = (
                pd.MultiIndex.from_tuples(states, names=[f"in_{i}" for i in range(n)])
                if n > 1
                else pd.Index([s[0] for s in states], name="in_0")
            )
            return pd.DataFrame(data, index=index, columns=pd.Index(labels))
        rows = [
            {
                "state": s,
                "unit": labels[i],
                "next_state": next_state,
                "probability": float(p),
            }
            for s in states
            for i in range(n)
            for next_state, p in enumerate(arr[s][i][: a[i]])
        ]
        return pd.DataFrame(rows)

    def to_xarray(self) -> Any:
        """Return the TPM as a labeled :class:`xarray.DataArray`.

        This needs the optional ``xarray`` dependency.

        Returns
        -------
        xarray.DataArray
            The array with dimensions ``u0`` to ``u{N-1}`` for the units' current
            states, ``unit`` for the unit whose next state is described and ``out``
            for that next state. The coordinates are integer indices.

        Raises
        ------
        ImportError
            If ``xarray`` is not installed.
        """
        xr = _display.require_xarray()
        n = self.n_units
        in_dims = tuple(f"u{j}" for j in range(n))
        coords: dict[str, list[int]] = {
            in_dims[j]: list(range(self._input_axis_sizes[j])) for j in range(n)
        }
        coords["unit"] = list(range(n))
        coords["out"] = list(range(int(self._array.shape[-1])))
        return xr.DataArray(
            self._array,
            dims=(*in_dims, "unit", "out"),
            coords=coords,
        )
