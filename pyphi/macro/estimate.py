"""The number of candidate systems in a search across grains, counted beforehand.

:func:`estimate_search` counts the systems that :func:`pyphi.macro.complexes`
would consider, without computing any TPM or φₛ.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from math import comb
from typing import Any

from pyphi.conf import presets
from pyphi.cost import _partition_counts
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_count
from pyphi.macro.search import SearchBounds
from pyphi.macro.search import _num_sequences
from pyphi.macro.search import _require_macro_formalism
from pyphi.macro.search import _update_grains
from pyphi.models.pandas import ToPandasMixin


@dataclass(frozen=True)
class SearchEstimate(Displayable, ToPandasMixin):
    """How many candidate systems a search across grains would consider.

    :func:`estimate_search` returns one. A search only uses the macro units that
    :func:`~pyphi.macro.search.is_intrinsic_unit` would accept. Which ones those are is
    not known beforehand, so the counts are upper bounds that assume all of them. They
    include the systems that a search leaves out because no earlier state could have led
    to their current one. They also count a macro unit or a system again for every way
    of describing it (see :class:`~pyphi.macro.search.SearchBounds`).

    Attributes
    ----------
    n : int
        The number of micro units.
    bounds : SearchBounds
        The limits of the search.
    judgments_by_level : tuple[int, ...]
        For each level of macro units, how many candidates have to be checked. A
        candidate is a set of constituents with an update grain and a background
        apportionment.
    worst_case_pool_by_level : tuple[int, ...]
        For each level, how many units there are after it, including the micro units.
    distinct_systems_upper_bound : int
        How many systems can be formed from those units (Marshall et al. 2026, Eq. 19).
        Compare it with ``len(ComplexesResult.records)``. The systems that are needed to
        check macro units are among them.
    systems_by_unit_count : dict[int, int]
        These systems, by their number of units.
    partitions_by_unit_count : dict[int, int]
        The number of partitions of one system, by its number of units, in the
        configured partition scheme.
    partition_sweeps_upper_bound : int
        The total number of partitions of all those systems. This many have to be
        evaluated to compute φₛ of every one.
    construction_keys_upper_bound : int
        How many different combinations of micro constituents and micro grain the units
        have. Units with the same combination share part of the computation of their
        TPMs.
    is_exact : bool
        Whether the counts are exact rather than upper bounds. They are when
        ``bounds.max_depth`` is 0.
    partitions_capped : bool
        Whether ``partition_sweeps_upper_bound`` leaves out systems with many units.
        This happens only with a partition scheme that is not built in, whose partitions
        have to be listed to be counted.
    """

    n: int
    bounds: SearchBounds
    judgments_by_level: tuple[int, ...]
    worst_case_pool_by_level: tuple[int, ...]
    distinct_systems_upper_bound: int
    systems_by_unit_count: dict[int, int]
    partitions_by_unit_count: dict[int, int]
    partition_sweeps_upper_bound: int
    construction_keys_upper_bound: int
    is_exact: bool
    partitions_capped: bool

    def _pandas_record(self) -> dict:
        return {
            "n": self.n,
            "distinct_systems_upper_bound": self.distinct_systems_upper_bound,
            "partition_sweeps_upper_bound": self.partition_sweeps_upper_bound,
            "construction_keys_upper_bound": self.construction_keys_upper_bound,
            "is_exact": self.is_exact,
            "partitions_capped": self.partitions_capped,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        q = "=" if self.is_exact else "≤"
        sweeps_q = "≥" if self.partitions_capped else q
        systems = f"{q} {format_count(self.distinct_systems_upper_bound)}"
        sweeps = f"{sweeps_q} {format_count(self.partition_sweeps_upper_bound)}"
        rows = [
            Row("Candidate systems", systems),
            Row("Partition sweeps", sweeps),
            Row("Construction keys", f"{q} {self.construction_keys_upper_bound}"),
            Row("Judgments by level", str(self.judgments_by_level)),
            Row("Pool by level", str(self.worst_case_pool_by_level)),
            Row("Exact", self.is_exact),
        ]
        by_size = []
        for m, number in sorted(self.systems_by_unit_count.items()):
            partitions = self.partitions_by_unit_count.get(m)
            each = ">cap" if partitions is None else format_count(partitions)
            by_size.append(
                Row(f"m = {m}", f"{format_count(number)} systems × {each} partitions")
            )
        return Description(
            title="SearchEstimate",
            subtitle=f"{self.n} micro units",
            sections=(
                Section(rows=tuple(rows)),
                Section(label="Systems by unit count", rows=tuple(by_size)),
            ),
            compact=f"SearchEstimate(n={self.n}, systems {systems})",
        )


def _num_mappings(num_constituents: int, update_grain: int, bounds: SearchBounds) -> int:
    """Return the number of mappings that ``candidate_mappings`` lists.

    There is a black box for each set of output constituents. For an update grain of 1,
    there is also a coarse-graining for each set of counts and its complement. The unit
    that is 1 when all its constituents are is both.
    """
    if bounds.mappings == "EXHAUSTIVE":
        return 2 ** (_num_sequences(num_constituents, update_grain, bounds) - 1) - 1
    black_boxes = 2**num_constituents - 1
    return black_boxes if update_grain > 1 else 2 * black_boxes - 1


def _num_choices(n: int, size: int, background: int) -> int:
    """Return in how many ways micro constituents and background units can be chosen."""
    return comb(n, size) * comb(n - size, background)


def _count_sets(
    units: Mapping[tuple[int, int], int],
    n: int,
    max_size: int,
    max_background: int,
    *,
    spare: bool = False,
) -> Counter[tuple[int, int, int]]:
    """Count the sets of units of which no two have a micro unit in common.

    Parameters
    ----------
    units : Mapping[tuple[int, int], int]
        ``units[k, b]`` is the number of units with ``k`` given micro constituents and
        ``b`` given apportioned background units. It is the same whichever they are.
    n : int
        The number of micro units in the substrate.
    max_size, max_background : int
        The largest numbers of micro constituents and of apportioned background units in
        a set.
    spare : bool, optional
        Whether some of the background units can be left over.

    Returns
    -------
    Counter[tuple[int, int, int]]
        For ``(m, k, b)``, the number of sets of ``m`` units that together have ``k``
        given micro constituents and ``b`` given background units.
    """
    sets: Counter[tuple[int, int, int]] = Counter()
    last = {(0, b): 1 for b in range(max_background + 1 if spare else 1)}
    for m in range(1, max_size + 1):
        larger: Counter[tuple[int, int]] = Counter()
        for (old_size, old_background), number in last.items():
            for (k, b), choices in units.items():
                size = old_size + k
                background = old_background + b
                if (
                    size <= max_size
                    and background <= max_background
                    and size + background <= n
                ):
                    # The added unit has the first of the micro constituents, so that
                    # every set is counted once.
                    larger[size, background] += (
                        number * choices * comb(size - 1, k - 1) * comb(background, b)
                    )
        sets.update({(m, *shape): number for shape, number in larger.items()})
        last = larger
    return sets


def _count_units(
    n: int, bounds: SearchBounds
) -> tuple[Counter[tuple[int, int, int]], list[int], list[int]]:
    """Count the units within some bounds, as if every candidate were an intrinsic unit.

    Returns
    -------
    pool : Counter[tuple[int, int, int]]
        For ``(k, b, grain)``, the number of units with ``k`` given micro constituents,
        ``b`` given apportioned background units and a micro grain of ``grain``.
    judgments_by_level, pool_by_level : list[int]
        As in :class:`SearchEstimate`.
    """
    pool = Counter({(1, 0, 1): 1})
    judgments_by_level = []
    pool_by_level = []
    max_size = min(n, bounds.max_micro_units)
    # Over a single micro update, apportionment makes no difference, so none is tried.
    max_background = bounds.max_background if bounds.max_micro_grain > 1 else 0
    # The candidates by their numbers of constituents, micro constituents and
    # apportioned background units, and by the micro grain of the constituents.
    judged: Counter[tuple[int, int, int, int]] = Counter()
    for _ in range(bounds.max_depth):
        candidates: Counter[tuple[int, int, int, int]] = Counter()
        for grain in {grain for _, _, grain in pool}:
            units = {(k, b): pool[k, b, g] for k, b, g in pool if g == grain}
            # Background units that no constituent has are apportioned to the candidate.
            sets = _count_sets(units, n, max_size, max_background, spare=True)
            candidates.update({(*shape, grain): sets[shape] for shape in sets})
        judgments = 0
        # Candidates made only of units from lower levels have been judged.
        new = candidates - judged
        for (m, size, background, grain), number in new.items():
            for update_grain in _update_grains(m, bounds):
                judgments += number * _num_choices(n, size, background)
                pool[size, background, grain * update_grain] += number * _num_mappings(
                    m, update_grain, bounds
                )
        judged = candidates
        judgments_by_level.append(judgments)
        pool_by_level.append(
            sum(pool[k, b, grain] * _num_choices(n, k, b) for k, b, grain in pool)
        )
        if not judgments:
            break
    return pool, judgments_by_level, pool_by_level


def estimate_search(
    substrate: Any,
    *,
    bounds: SearchBounds | None = None,
    formalism: str | None = None,
) -> SearchEstimate:
    """Count the candidate systems in a search across grains, without running it.

    The number grows extremely fast with the size of the substrate, so check it before a
    search over more than a few units.
    :meth:`SearchBounds.estimate() <pyphi.macro.search.SearchBounds.estimate>` does the
    same.

    Parameters
    ----------
    substrate : Substrate
        The substrate to search. Only its number of units matters.
    bounds : SearchBounds, optional
        The limits of the search. By default, ``SearchBounds()``, as in
        :func:`pyphi.macro.complexes`.
    formalism : str, optional
        The version of IIT to count for, such as ``"IIT_4_0_2023"``. By default, the
        configuration decides.

    Returns
    -------
    SearchEstimate
        The counts.

    Raises
    ------
    ValueError
        If ``bounds.mappings`` is ``"EXHAUSTIVE"`` and a macro unit within the bounds
        has more than ``bounds.exhaustive_cap`` sequences of constituent states. (The
        search itself raises this error only if the constituents of such a unit meet the
        requirements.) Also if macro units are not defined for the configuration, as
        under IIT 3.0.

    Examples
    --------
    >>> import pyphi
    >>> from pyphi.macro import SearchBounds
    >>> substrate = pyphi.examples.basic_substrate()
    >>> estimate_search(substrate).distinct_systems_upper_bound
    50
    >>> bounds = SearchBounds(max_depth=2)
    >>> estimate_search(substrate, bounds=bounds).distinct_systems_upper_bound
    125
    """
    bounds = bounds or SearchBounds()
    n = substrate.size
    with presets.use(formalism):
        _require_macro_formalism()
        pool, judgments_by_level, pool_by_level = _count_units(n, bounds)
        partitions = _partition_counts(range(1, n + 1))
    units: Counter[tuple[int, int]] = Counter()
    for (k, b, _), number in pool.items():
        units[k, b] += number
    # The competitors of a macro unit, and the system of its constituents, consist of
    # these units too. So the search considers no other systems.
    systems: Counter[int] = Counter()
    for (m, k, b), number in _count_sets(units, n, n, bounds.max_background).items():
        systems[m] += number * _num_choices(n, k, b)
    return SearchEstimate(
        n=n,
        bounds=bounds,
        judgments_by_level=tuple(judgments_by_level),
        worst_case_pool_by_level=tuple(pool_by_level),
        distinct_systems_upper_bound=systems.total(),
        systems_by_unit_count=dict(systems),
        partitions_by_unit_count=partitions,
        partition_sweeps_upper_bound=sum(systems[m] * partitions[m] for m in partitions),
        construction_keys_upper_bound=sum(
            comb(n, k) for k, _ in {(k, grain) for k, _, grain in pool}
        ),
        is_exact=bounds.max_depth == 0,
        partitions_capped=partitions.keys() != systems.keys(),
    )
