"""The number of candidate systems in a search across grains, counted beforehand.

:func:`estimate_search` counts the systems that :func:`pyphi.macro.complexes`
would consider, without computing any TPM or φₛ.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

from pyphi.conf import presets
from pyphi.cost import _Counter
from pyphi.cost import _LimitReached
from pyphi.cost import _partition_counts
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.macro.search import SearchBounds
from pyphi.macro.search import _apportionments
from pyphi.macro.search import _assemble_systems
from pyphi.macro.search import _competitor_members
from pyphi.macro.search import _decompositions
from pyphi.macro.search import _max_tau
from pyphi.macro.search import _require_macro_formalism
from pyphi.macro.search import _update_grains
from pyphi.macro.search import candidate_mappings
from pyphi.models.pandas import ToPandasMixin


@dataclass(frozen=True)
class _StandIn:
    """One unit shape standing for every mapped variant that shares it.

    Carries exactly the attributes the search's enumeration functions
    read, plus the number of concrete units it represents.
    """

    micro_constituents: tuple[int, ...]
    micro_grain: int
    background_apportionment: tuple[int, ...]
    multiplicity: int = 1


def _shape_key(unit):
    return (
        unit.micro_constituents,
        unit.micro_grain,
        unit.background_apportionment,
    )


def _combo_count(combo) -> int:
    total = 1
    for unit in combo:
        total *= unit.multiplicity
    return total


def _merged(units) -> list[_StandIn]:
    """Merge stand-ins sharing a shape key, summing multiplicities."""
    acc: dict[tuple, _StandIn] = {}
    for unit in units:
        key = _shape_key(unit)
        prior = acc.get(key)
        if prior is None:
            acc[key] = unit
        else:
            acc[key] = _StandIn(
                unit.micro_constituents,
                unit.micro_grain,
                unit.background_apportionment,
                prior.multiplicity + unit.multiplicity,
            )
    return list(acc.values())


def _variant_standins(V, W, bounds: SearchBounds, base: int) -> list[_StandIn]:
    """Stand-ins for the mapped and grained variants ``base`` concrete
    decompositions of shape ``V`` would spawn, mirroring the search's
    variant construction (a single-constituent decomposition is pure
    grain raising, so its variants start at update grain 2)."""
    size = len(V)
    grain = V[0].micro_grain
    footprint = tuple(sorted(set().union(*(set(u.micro_constituents) for u in V))))
    min_grain = 2 if size == 1 else 1
    out = []
    for update_grain in range(min_grain, bounds.max_update_grain + 1):
        num_mappings = len(candidate_mappings(size, update_grain, bounds))
        if num_mappings:
            out.append(_StandIn(footprint, update_grain * grain, W, base * num_mappings))
    return out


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
    assemblies_upper_bound : int
        How many systems can be formed from those units (Marshall et al. 2026, Eq. 19).
    distinct_systems_upper_bound : int
        How many different systems the whole search considers, including those that are
        needed only to check macro units. Compare this one with
        ``len(ComplexesResult.records)``.
    systems_by_unit_count : dict[int, int]
        The systems of ``assemblies_upper_bound``, by their number of units.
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
        ``bounds.max_depth`` is 0 and ``truncated`` is false.
    truncated : bool
        Whether counting stopped at the limit, so that the counts are too low.
    partitions_capped : bool
        Whether ``partition_sweeps_upper_bound`` leaves out systems with many units.
        This happens only with a partition scheme that is not built in, whose partitions
        have to be listed to be counted.
    """

    n: int
    bounds: SearchBounds
    judgments_by_level: tuple[int, ...]
    worst_case_pool_by_level: tuple[int, ...]
    assemblies_upper_bound: int
    distinct_systems_upper_bound: int
    systems_by_unit_count: dict[int, int]
    partitions_by_unit_count: dict[int, int]
    partition_sweeps_upper_bound: int
    construction_keys_upper_bound: int
    is_exact: bool
    truncated: bool
    partitions_capped: bool

    def _qualifier(self) -> str:
        if self.truncated:
            return "≥"
        return "=" if self.is_exact else "≤"

    def _pandas_record(self) -> dict:
        return {
            "n": self.n,
            "distinct_systems_upper_bound": self.distinct_systems_upper_bound,
            "assemblies_upper_bound": self.assemblies_upper_bound,
            "partition_sweeps_upper_bound": self.partition_sweeps_upper_bound,
            "construction_keys_upper_bound": self.construction_keys_upper_bound,
            "is_exact": self.is_exact,
            "truncated": self.truncated,
            "partitions_capped": self.partitions_capped,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        q = self._qualifier()
        sweeps_q = "≥" if self.partitions_capped else q
        rows = [
            Row("Candidate systems", f"{q} {self.distinct_systems_upper_bound}"),
            Row("Assembly sweep", f"{q} {self.assemblies_upper_bound}"),
            Row("Partition sweeps", f"{sweeps_q} {self.partition_sweeps_upper_bound}"),
            Row("Construction keys", f"{q} {self.construction_keys_upper_bound}"),
            Row("Judgments by level", str(self.judgments_by_level)),
            Row("Pool by level", str(self.worst_case_pool_by_level)),
            Row("Exact", self.is_exact),
            Row("Truncated", self.truncated),
        ]
        bucket_rows = tuple(
            Row(
                f"m = {m}",
                f"{self.systems_by_unit_count[m]} systems × "
                f"{self.partitions_by_unit_count.get(m, '>cap')} partitions",
            )
            for m in sorted(self.systems_by_unit_count)
        )
        sections = [Section(rows=tuple(rows))]
        if bucket_rows:
            sections.append(Section(label="Systems by unit count", rows=bucket_rows))
        return Description(
            title="SearchEstimate",
            subtitle=f"{self.n} micro units",
            sections=tuple(sections),
            compact=(
                f"SearchEstimate(n={self.n}, systems "
                f"{q} {self.distinct_systems_upper_bound})"
            ),
        )


def estimate_search(
    substrate: Any,
    *,
    bounds: SearchBounds | None = None,
    formalism: str | None = None,
    limit: int = 1_000_000,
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
    limit : int, optional
        Stop counting soon after this many candidates. The default is 1,000,000.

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
    with presets.use(formalism):
        return _estimate_search(substrate, bounds=bounds, limit=limit)


def _estimate_search(
    substrate: Any,
    *,
    bounds: SearchBounds | None = None,
    limit: int = 1_000_000,
) -> SearchEstimate:
    _require_macro_formalism()
    if bounds is None:
        bounds = SearchBounds()
    n = substrate.size
    counter = _Counter(limit)
    truncated = False

    # Global registry of distinct unit-combos (the memo's worst case).
    # A key re-recorded with a larger count supersedes: concrete variants
    # only accumulate, so the later set contains the earlier one.
    combos: dict[tuple, int] = {}

    def record_combo(combo) -> None:
        key = tuple(sorted(_shape_key(u) for u in combo))
        count = _combo_count(combo)
        prior = combos.get(key, 0)
        if count > prior:
            counter.charge(count - prior)
            combos[key] = count

    indices = tuple(range(n))
    pool: list[_StandIn] = [_StandIn((i,), 1, ()) for i in indices]

    judgments_by_level: list[int] = []
    pool_by_level: list[int] = []
    # Shape-level judgment ledger: concrete decompositions already judged
    # per (decomposition shape, W). A shape re-encountered after its
    # members gained variants is re-judged for the new concretes only.
    judged: dict[tuple, int] = {}
    min_size = 1 if bounds.max_update_grain > 1 else 2
    max_size = min(n, bounds.max_constituents)
    assemblies = 0
    sweep_buckets: dict[int, int] = {}

    judged_this_level = 0
    level_open = False
    try:
        for unit in pool:
            record_combo((unit,))
        for _level in range(bounds.max_depth):
            pool_prev = tuple(pool)
            judged_this_level = 0
            level_open = True
            emitted_any = False
            for size in range(min_size, max_size + 1):
                pool_at_class_start = tuple(pool)
                new_units: list[_StandIn] = []
                for footprint in itertools.combinations(indices, size):
                    for V in _decompositions(
                        footprint,
                        pool_prev,
                        allow_singleton=bounds.max_update_grain > 1,
                    ):
                        inherited = set().union(
                            *(set(u.background_apportionment) for u in V)
                        )
                        for W in _apportionments(n, footprint, inherited, bounds):
                            key = (
                                tuple(sorted(_shape_key(u) for u in V)),
                                W,
                            )
                            base = _combo_count(V)
                            delta = base - judged.get(key, 0)
                            if delta <= 0:
                                continue
                            judged[key] = base
                            # The search judges a decomposition once per
                            # update grain its variants take.
                            judgments = delta * len(_update_grains(V, bounds))
                            counter.charge(judgments)
                            judged_this_level += judgments
                            record_combo(V)
                            members = _competitor_members(
                                pool_at_class_start, footprint, W, _max_tau(V, bounds)
                            )
                            for combo in _assemble_systems(
                                members, bounds.max_background
                            ):
                                record_combo(combo)
                            new_units.extend(_variant_standins(V, W, bounds, delta))
                pool = _merged([*pool, *new_units])
                emitted_any = emitted_any or bool(new_units)
            judgments_by_level.append(judged_this_level)
            pool_by_level.append(sum(u.multiplicity for u in pool))
            level_open = False
            if not emitted_any:
                break
        for combo in _assemble_systems(pool, bounds.max_background):
            record_combo(combo)
            count = _combo_count(combo)
            counter.charge(count)
            assemblies += count
            m = len(combo)
            sweep_buckets[m] = sweep_buckets.get(m, 0) + count
    except _LimitReached:
        truncated = True
        # Flush the partial level's tallies so a mid-level cutoff still
        # reports the judgments and pool it charged before stopping.
        if level_open:
            judgments_by_level.append(judged_this_level)
            pool_by_level.append(sum(u.multiplicity for u in pool))

    partitions = _partition_counts(sorted(sweep_buckets))
    partitions_capped = any(m not in partitions for m in sweep_buckets)
    partition_sweeps = sum(
        count * partitions[m] for m, count in sweep_buckets.items() if m in partitions
    )
    construction_keys = len({(u.micro_constituents, u.micro_grain) for u in pool})
    return SearchEstimate(
        n=n,
        bounds=bounds,
        judgments_by_level=tuple(judgments_by_level),
        worst_case_pool_by_level=tuple(pool_by_level),
        assemblies_upper_bound=assemblies,
        distinct_systems_upper_bound=sum(combos.values()),
        systems_by_unit_count=sweep_buckets,
        partitions_by_unit_count=partitions,
        partition_sweeps_upper_bound=partition_sweeps,
        construction_keys_upper_bound=construction_keys,
        is_exact=bounds.max_depth == 0 and not truncated,
        truncated=truncated,
        partitions_capped=partitions_capped,
    )
