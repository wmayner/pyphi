"""The number of candidate systems in a search across grains, counted beforehand.

:func:`estimate_search` counts the systems that :func:`pyphi.macro.complexes`
would consider, without computing any TPM or φₛ.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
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
from pyphi.macro.search import _search_subset
from pyphi.macro.search import _update_grains
from pyphi.macro.system import _require_macro_formalism
from pyphi.macro.tpm import _require_binary
from pyphi.models import fmt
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
        The number of micro units included in the search.
    bounds : SearchBounds
        The limits of the search.
    judgments_by_level : tuple[int, ...]
        For each level of macro units, how many candidates must be checked. A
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
        The total number of partitions of all those systems. This many must be
        evaluated to compute φₛ of every one.
    is_exact : bool
        Whether the counts are exact rather than upper bounds. They are when
        ``bounds.max_depth`` is 0.
    partitions_capped : bool
        Whether ``partition_sweeps_upper_bound`` leaves out systems with many units.
        This happens only with a partition scheme that is not built in, whose
        partitions must be enumerated to be counted.
    subset : tuple[int, ...] or None
        The indices of the micro units that candidate systems are restricted to, in
        ascending order, or ``None`` if all units of the substrate are included.
    """

    n: int
    bounds: SearchBounds
    judgments_by_level: tuple[int, ...]
    worst_case_pool_by_level: tuple[int, ...]
    distinct_systems_upper_bound: int
    systems_by_unit_count: dict[int, int]
    partitions_by_unit_count: dict[int, int]
    partition_sweeps_upper_bound: int
    is_exact: bool
    partitions_capped: bool
    subset: tuple[int, ...] | None = None

    def _pandas_record(self) -> dict:
        return {
            "n": self.n,
            "distinct_systems_upper_bound": self.distinct_systems_upper_bound,
            "partition_sweeps_upper_bound": self.partition_sweeps_upper_bound,
            "is_exact": self.is_exact,
            "partitions_capped": self.partitions_capped,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        q = "=" if self.is_exact else "≤"
        sweeps_q = "≥" if self.partitions_capped else q
        systems = f"{q} {format_count(self.distinct_systems_upper_bound)}"
        sweeps = f"{sweeps_q} {format_count(self.partition_sweeps_upper_bound)}"
        rows: list[Row] = []
        if self.subset is not None:
            rows.append(Row("Subset", fmt.fmt_units(self.subset)))
        rows.extend(
            (
                Row("Candidate systems", systems),
                Row("Partition sweeps", sweeps),
                Row("Judgments by level", str(self.judgments_by_level)),
                Row("Pool by level", str(self.worst_case_pool_by_level)),
                Row("Exact", self.is_exact),
            )
        )
        sections = [Section(rows=tuple(rows))]
        by_size = []
        for m, number in sorted(self.systems_by_unit_count.items()):
            partitions = self.partitions_by_unit_count.get(m)
            each = ">cap" if partitions is None else format_count(partitions)
            by_size.append(
                Row(f"m = {m}", f"{format_count(number)} systems × {each} partitions")
            )
        if by_size:
            sections.append(Section(label="Systems by unit count", rows=tuple(by_size)))
        parts = [f"n={self.n}", f"systems {systems}"]
        if self.subset is not None:
            parts.insert(0, f"subset={fmt.fmt_units(self.subset)}")
        return Description(
            title="SearchEstimate",
            subtitle=f"{self.n} micro units",
            sections=tuple(sections),
            compact=f"SearchEstimate({', '.join(parts)})",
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


def _num_choices(
    n_subset: int,
    n_external: int,
    size: int,
    internal_background: int,
    external_background: int,
) -> int:
    """Return the number of ways to choose micro constituents and background units."""
    return (
        comb(n_subset, size)
        * comb(n_subset - size, internal_background)
        * comb(n_external, external_background)
    )


def _count_sets(
    units: Mapping[tuple[int, int, int], int],
    n_subset: int,
    n_external: int,
    max_size: int,
    max_background: int,
    *,
    spare: bool = False,
) -> Counter[tuple[int, int, int, int]]:
    """Count the sets of units of which no two have a micro unit in common.

    Parameters
    ----------
    units : Mapping[tuple[int, int, int], int]
        ``units[k, b_in, b_out]`` is the number of units with ``k`` given micro
        constituents in the search subset, ``b_in`` given apportioned background units
        in the search subset, and ``b_out`` given apportioned background units outside
        the search subset.
    n_subset, n_external : int
        The number of micro units inside and outside the search subset.
    max_size, max_background : int
        The largest numbers of micro constituents and of apportioned background units in
        a set.
    spare : bool, optional
        Whether some of the background units can be left over.

    Returns
    -------
    Counter[tuple[int, int, int, int]]
        For ``(m, k, b_in, b_out)``, the number of sets of ``m`` units that together
        have ``k`` given micro constituents, ``b_in`` given internal background units,
        and ``b_out`` given external background units.
    """
    sets: Counter[tuple[int, int, int, int]] = Counter()
    last = (
        {
            (0, b_in, b_out): 1
            for b_in in range(max_background + 1)
            for b_out in range(max_background - b_in + 1)
        }
        if spare
        else {(0, 0, 0): 1}
    )
    for m in range(1, max_size + 1):
        larger: Counter[tuple[int, int, int]] = Counter()
        for (old_size, old_in, old_out), number in last.items():
            for (k, b_in, b_out), choices in units.items():
                size = old_size + k
                new_in = old_in + b_in
                new_out = old_out + b_out
                if (
                    size <= max_size
                    and size + new_in <= n_subset
                    and new_out <= n_external
                    and new_in + new_out <= max_background
                ):
                    # The added unit has the first of the micro constituents, so that
                    # every set is counted once.
                    larger[size, new_in, new_out] += (
                        number
                        * choices
                        * comb(size - 1, k - 1)
                        * comb(new_in, b_in)
                        * comb(new_out, b_out)
                    )
        sets.update({(m, *shape): number for shape, number in larger.items()})
        last = larger
    return sets


def _count_units(
    n_subset: int, n_external: int, bounds: SearchBounds
) -> tuple[Counter[tuple[int, int, int, int]], list[int], list[int]]:
    """Count the units within some bounds, as if every candidate were an intrinsic unit.

    Returns
    -------
    pool : Counter[tuple[int, int, int, int]]
        For ``(k, b_in, b_out, grain)``, the number of units with ``k`` given micro
        constituents, ``b_in`` given internal and ``b_out`` given external apportioned
        background units, and a micro grain of ``grain``.
    judgments_by_level, pool_by_level : list[int]
        As in :class:`SearchEstimate`.
    """
    pool: Counter[tuple[int, int, int, int]] = (
        Counter({(1, 0, 0, 1): 1}) if n_subset > 0 else Counter()
    )
    judgments_by_level = []
    pool_by_level = []
    max_size = min(n_subset, bounds.max_micro_units)
    # Over a single micro update, apportionment makes no difference, so none is tried.
    max_background = bounds.max_background if bounds.max_micro_grain > 1 else 0
    # The candidates by their numbers of constituents, micro constituents, internal
    # and external apportioned background units, and constituent micro grain.
    judged: Counter[tuple[int, int, int, int, int]] = Counter()
    for _ in range(bounds.max_depth):
        candidates: Counter[tuple[int, int, int, int, int]] = Counter()
        for grain in {grain for *_, grain in pool}:
            units = {
                (k, b_in, b_out): pool[k, b_in, b_out, g]
                for k, b_in, b_out, g in pool
                if g == grain
            }
            # Background units that no constituent has are apportioned to the candidate.
            sets = _count_sets(
                units, n_subset, n_external, max_size, max_background, spare=True
            )
            candidates.update({(*shape, grain): sets[shape] for shape in sets})
        judgments = 0
        # Candidates made only of units from lower levels have been judged.
        new = candidates - judged
        for (m, size, b_in, b_out, grain), number in new.items():
            for update_grain in _update_grains(m, bounds):
                judgments += number * _num_choices(
                    n_subset, n_external, size, b_in, b_out
                )
                pool[size, b_in, b_out, grain * update_grain] += number * _num_mappings(
                    m, update_grain, bounds
                )
        judged = candidates
        judgments_by_level.append(judgments)
        pool_by_level.append(
            sum(
                pool[k, b_in, b_out, grain]
                * _num_choices(n_subset, n_external, k, b_in, b_out)
                for k, b_in, b_out, grain in pool
            )
        )
        if not judgments:
            break
    return pool, judgments_by_level, pool_by_level


def estimate_search(
    substrate: Any,
    *,
    subset: Iterable[int | str] | None = None,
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
        The substrate to search. Only its number of units matters, and which of them are
        in ``subset``. All units must be binary.
    subset : Iterable[int or str], optional
        The micro units to form candidate systems from, as indices or labels. By
        default, all units of the substrate. Units outside ``subset`` remain available
        as apportioned background when ``bounds.apportionment == "ENUMERATE"``.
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
        search itself raises this error only if the constituents of such a unit meet
        the requirements.) Also raised if the substrate is not binary, ``subset`` names
        an unknown or repeated unit, or the active settings are those of IIT 3.0.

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
    _require_binary(substrate)
    within = _search_subset(substrate, subset)
    n_subset = substrate.size if within is None else len(within)
    n_external = substrate.size - n_subset
    with presets.use(formalism):
        _require_macro_formalism()
        pool, judgments_by_level, pool_by_level = _count_units(
            n_subset, n_external, bounds
        )
        partitions = _partition_counts(range(1, n_subset + 1))
    units: Counter[tuple[int, int, int]] = Counter()
    for (k, b_in, b_out, _), number in pool.items():
        units[k, b_in, b_out] += number
    # The competitors of a macro unit, and the system of its constituents, consist of
    # these units too. So the search considers no other systems.
    systems: Counter[int] = Counter()
    for (m, k, b_in, b_out), number in _count_sets(
        units, n_subset, n_external, n_subset, bounds.max_background
    ).items():
        systems[m] += number * _num_choices(n_subset, n_external, k, b_in, b_out)
    return SearchEstimate(
        n=n_subset,
        bounds=bounds,
        judgments_by_level=tuple(judgments_by_level),
        worst_case_pool_by_level=tuple(pool_by_level),
        distinct_systems_upper_bound=systems.total(),
        systems_by_unit_count=dict(systems),
        partitions_by_unit_count=partitions,
        partition_sweeps_upper_bound=sum(systems[m] * partitions[m] for m in partitions),
        is_exact=bounds.max_depth == 0,
        partitions_capped=partitions.keys() != systems.keys(),
        subset=within,
    )
