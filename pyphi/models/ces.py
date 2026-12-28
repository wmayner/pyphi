# models/ces.py
"""Cause-effect structure: distinctions + relations (Albantakis et al. 2023).

Albantakis et al. (2023) distinguish two terms:

- *Cause-effect structure* — the distinctions plus relations specified by
  *any* candidate system (reducible or not).
- *Φ-structure* — the cause-effect structure of a *complex* (a maximally
  irreducible substrate). The paper (p. 11) reserves the Greek-Φ
  spelling for that complex-specific reading.

PyPhi exposes only :class:`CauseEffectStructure` as a runtime type;
the "this is a Φ-structure" reading is communicated by context (the
substrate that specified the CES is a maximal substrate, i.e. a
complex). The bag-of-distinctions side (without relations) is
:class:`pyphi.models.distinctions.Distinctions` — see that module's
docstring.

The algorithm that computes cause-effect structures is ``ces()`` in
:mod:`pyphi.formalism.iit4`.

Notes
-----
For results computed under an earlier version of IIT (see
:doc:`/howto/earlier-versions`): IIT 3.0 has no relations, so
``ces()`` in :mod:`pyphi.formalism.iit3` returns a
:class:`CauseEffectStructure` whose relations are an empty
:class:`~pyphi.relations.NullRelations`.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from pyphi import numerics
from pyphi.conf import config as _config
from pyphi.display import FULL
from pyphi.display import PROVENANCE
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import system_phi_label
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.provenance import _use_recorded_precision
from pyphi.serializable import Serializable

from . import cmp
from .diff import Change
from .diff import ResultDiff
from .diff import _diff_common
from .distinctions import DISTINCTION_HEADER_TONES
from .distinctions import DISTINCTION_HEADERS
from .distinctions import ResolvedDistinctions
from .distinctions import distinction_table_row
from .pandas import ToPandasMixin

if TYPE_CHECKING:
    from pyphi.relations import Relations

    from .distinction import Distinction


def _same_relations(a: Relations, b: Relations, seeds: Iterable | None = None) -> bool:
    """Return whether two relation collections hold the same relations.

    The form in which the relations are stored does not matter: a closed-form
    :class:`~pyphi.relations.AnalyticalRelations` equals the enumerated
    :class:`~pyphi.relations.ConcreteRelations` over the same distinctions.

    Parameters
    ----------
    a, b : Relations
        The collections to compare.
    seeds : Iterable, optional
        For the relations of a Φ-fold, its seed distinctions: every relation
        must then bind at least one of them.

    Notes
    -----
    A closed-form collection is the complete set of relations among its
    distinctions (or, for a fold, of those incident to the seeds). An
    enumerated collection equals it exactly when its relations are drawn
    from that set and there are as many of them, which is decided here
    without enumerating the closed-form side: the relata of each enumerated
    relation belong to the distinctions (and bind a seed), the counts agree,
    and so do the summed φ, which rules out a member that is not a relation.
    """
    from pyphi.relations import AnalyticalRelations
    from pyphi.relations import ConcreteRelations

    analytical, concrete = (a, b) if isinstance(a, AnalyticalRelations) else (b, a)
    if (
        type(a) is type(b)
        or not isinstance(analytical, AnalyticalRelations)
        or not isinstance(concrete, ConcreteRelations)
    ):
        return a == b
    if analytical.num_relations() != concrete.num_relations() or not numerics.eq(
        float(analytical.sum_phi()), float(concrete.sum_phi())
    ):
        return False
    universe = set(analytical.distinctions)
    seed_set = None if seeds is None else set(seeds)
    return all(
        universe.issuperset(relation)
        and (seed_set is None or not seed_set.isdisjoint(relation))
        for relation in concrete
    )


@dataclass(frozen=True, eq=False, repr=False)
class CauseEffectStructure(
    HasProvenance, Displayable, cmp.Orderable, ToPandasMixin, Serializable
):
    """A Φ-structure: SIA + distinctions + relations.

    System-level quantities are reached through the wrapped
    :attr:`sia`: the system integrated information value via ``ps.sia.phi``,
    the system partition via ``ps.sia.partition``, and the specified system
    state via ``ps.sia.system_state``.

    A structure is also a container of its distinctions. ``len(ces)`` is
    their number and iterating yields them. Indexing with an integer or a
    slice is positional (``ces[0]``, ``ces[:2]``); indexing with a mechanism,
    given as unit labels or unit indices, returns the distinction that
    mechanism specifies (``ces["A"]``, ``ces["A", "B"]``, ``ces[(0, 1)]``)
    and raises :class:`KeyError` when it specifies none. A single unit given
    by index is written as a one-element tuple, ``ces[(0,)]``, since a bare
    integer is a position. :meth:`get` and ``in`` take a mechanism the same
    way.

    Notes
    -----
    A structure is truthy when it has at least one distinction, whatever its
    system integrated information: a reducible system (φₛ = 0) still
    specifies a cause-effect structure. Test ``ces.sia`` for irreducibility.

    Structures are ordered by the system integrated information of
    :attr:`sia` (φₛ; Φ for a structure computed under IIT 3.0), the quantity
    by which complexes are selected, and not by the structure integrated
    information :attr:`big_phi`.

    Two structures are equal when their system analyses, distinctions and
    relations are equal. The form in which the relations are stored is not
    part of the value: a structure computed with
    ``relation_computation="ANALYTICAL"`` equals the same structure computed
    with ``"CONCRETE"``.
    """

    sia: Any  # SystemIrreducibilityAnalysis of the formalism that computed it
    distinctions: ResolvedDistinctions
    relations: Relations
    # Only new computations capture metadata. An explicit None means unknown.
    config: Any = field(default_factory=_config.snapshot)
    provenance: Provenance | None = field(default_factory=Provenance.capture)
    scope: Any = None  # CESScope or None when no restrictions are recorded
    _scope_inherited: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.scope is not None and getattr(self.scope, "is_unconstrained", False):
            object.__setattr__(self, "scope", None)
        source_scope = getattr(self.distinctions, "scope", None)
        if self.scope is None and source_scope is not None:
            # Reuse cannot establish identical dynamics, background state
            # or search strategy, even when recorded settings agree.
            object.__setattr__(self, "scope", source_scope)
            object.__setattr__(self, "_scope_inherited", True)
        elif source_scope is not None and source_scope != self.scope:
            raise ValueError(
                "the structure and its distinctions have conflicting scopes"
            )

    @property
    def components(self) -> Iterator[Any]:
        """Every component of the structure: each distinction, then each
        relation.

        Notes
        -----
        Relations held in closed form
        (``relation_computation="ANALYTICAL"``, the default) are enumerated
        for this, with
        :meth:`~pyphi.relations.AnalyticalRelations.materialize`. Their
        number grows exponentially with the number of distinctions, so
        check ``relations.num_relations()`` before iterating a large
        structure.
        """
        from pyphi.relations import AnalyticalRelations

        yield from self.distinctions
        relations: Any = self.relations
        if isinstance(relations, AnalyticalRelations):
            relations = relations.materialize()
        yield from relations

    def _unit_labels(self) -> Any:
        """The node labels of the structure's units, or ``None``."""
        labels = getattr(self.sia, "unit_labels", None)
        if labels is None:
            labels = self.distinctions._unit_labels()
        return labels

    def _mechanism_indices(self, mechanism: Any) -> tuple[int, ...]:
        """Return a mechanism, given as unit labels or indices, as its sorted
        index tuple.

        A string is a single unit label. Labels and indices are converted by
        :meth:`pyphi.labels.UnitLabels.coerce_to_indices`, the conversion
        every unit argument in the library goes through.

        Raises
        ------
        TypeError
            If ``mechanism`` is not a label or a sequence of units.
        ValueError
            If it names an unknown unit, or names a unit by label when the
            structure has no node labels.
        """
        return self.distinctions._mechanism_indices(
            mechanism,
            unit_labels=self._unit_labels(),
            container_name="cause-effect structure",
        )

    def _by_mechanism(self) -> dict[tuple[int, ...], Distinction]:
        return self.distinctions._by_mechanism()

    def __len__(self) -> int:
        return len(self.distinctions)

    def __iter__(self) -> Iterator[Distinction]:
        return iter(self.distinctions)

    def __getitem__(self, key: Any) -> Any:
        return self.distinctions._lookup(
            key,
            unit_labels=self._unit_labels(),
            container_name="cause-effect structure",
        )

    def get(self, mechanism: Any, default: Any = None) -> Any:
        """Return the distinction specified by ``mechanism``, or ``default``.

        Parameters
        ----------
        mechanism : str or Sequence[str or int]
            The mechanism, as unit labels or unit indices.
        default : Any, optional
            Returned when the mechanism specifies no distinction in this
            structure, including when it names no unit of the structure.

        Returns
        -------
        Distinction or Any
            The distinction, or ``default``.
        """
        return self.distinctions._get_mechanism(
            mechanism,
            default,
            unit_labels=self._unit_labels(),
            container_name="cause-effect structure",
        )

    def __contains__(self, item: object) -> bool:
        return self.distinctions._contains_item(
            item,
            unit_labels=self._unit_labels(),
            container_name="cause-effect structure",
        )

    def _not_a_member(self, mechanism: Any, error: ValueError | None = None) -> str:
        """The message for a mechanism that has no distinction here.

        ``mechanism`` is a sorted index tuple, or, with ``error``, the
        argument whose units could not be resolved.
        """
        return self.distinctions._not_a_member(
            mechanism,
            error,
            unit_labels=self._unit_labels(),
            container_name="cause-effect structure",
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot this structure with :func:`pyphi.visualize.plot_ces`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_ces`.

        Returns
        -------
        Any
            The figure that :func:`pyphi.visualize.plot_ces` returns.
        """
        from pyphi.visualize import plot_ces

        return plot_ces(self, **kwargs)

    @property
    def relation_closed(self) -> bool:
        """Whether every relation's relata are members of ``distinctions``.

        True for complete structures and induced substructures; False for
        folds, whose incident relations may reference distinctions outside
        the seed set.
        """
        return True

    def order_by(self) -> float:
        return self.sia.phi

    def __hash__(self) -> int:
        # The relations are a function of the distinctions, and equality does
        # not depend on the form in which they are stored, so they are left
        # out of the hash.
        return hash((self.sia, self.distinctions, self.scope))

    def __bool__(self) -> bool:
        """Whether the structure has at least one distinction."""
        return len(self.distinctions) > 0

    def __eq__(self, other: object) -> bool:
        # Exact-type equality: a view (InducedSubstructure, PhiFold) is not
        # interchangeable with the structure it views — views cannot be
        # saved, and a fold's relations are incident rather than closed —
        # so views never compare equal to full structures (or to views of
        # another kind), even when their contents coincide.
        if type(other) is not type(self):
            return NotImplemented
        if self.scope != other.scope:
            return False
        if self.sia != other.sia:
            return False
        if self.distinctions != other.distinctions:
            return False
        return _same_relations(
            self.relations,
            other.relations,
            seeds=None if self.relation_closed else self.distinctions,
        )

    @property
    def reading_status(self) -> str | None:
        """Certainty of the mechanism readings after the Composition appeal."""
        from .quality import reading_quality

        return reading_quality(self.distinctions)["reading_status"]

    @property
    def big_phi_is_lower_bound(self) -> bool:
        """Whether scoped Φ bounds full Φ for the same system and specified state.

        False for a full structure and when the recorded scope or resolution
        method is insufficient to certify a bound. The bound requires exact
        mechanism partitions, all purviews, and readings whose contributions
        cannot change when additional mechanisms are included.
        Even if this subset was searched exhaustively, joint resolution on
        the full set can change a reading or fall back to a greedy pass.
        A scope inherited from precomputed distinctions describes their
        selection. It cannot establish a bound for the receiving system.
        """
        from pyphi.relations import AnalyticalRelations
        from pyphi.relations import ConcreteRelations

        if not isinstance(self.relations, (AnalyticalRelations, ConcreteRelations)):
            return False
        if self._scope_inherited:
            return False
        if self.distinctions.resolution_method not in ("unique", "equivalent"):
            return False
        if self.scope is None or not getattr(
            self.scope, "purviews_unconstrained", False
        ):
            return False
        mip_search = getattr(
            getattr(getattr(self.config, "formalism", None), "iit", None),
            "mip_search",
            None,
        )
        sia_snapshot = getattr(self.sia, "config", None)
        mechanism_snapshot = self.distinctions.config
        return (
            mip_search == "EXACT"
            and (
                sia_snapshot is None or sia_snapshot.formalism.iit.mip_search == "EXACT"
            )
            and (
                mechanism_snapshot is None
                or mechanism_snapshot.formalism.iit.mip_search == "EXACT"
            )
            and getattr(self.sia, "search_domain", None) == "configured"
        )

    def _to_pandas(self):
        return self.distinctions.to_pandas()

    def _describe(self, verbosity: int) -> Description:
        from pyphi.relations import NullRelations

        cls = type(self).__name__
        num_d = len(self.distinctions)
        sum_phi_d = self.sum_phi_distinctions
        sia_phi = getattr(self.sia, "phi", None)
        phi_label = system_phi_label(self.config, self.sia)

        summary_rows = [
            Row(phi_label, sia_phi),
            Row("Distinctions", num_d),
            Row("Σφ_d", sum_phi_d),
        ]
        # IIT 3.0 defines no relations, so its card has no relation rows.
        num_r = None
        if not isinstance(self.relations, NullRelations):
            num_r = self.relations.num_relations()
            sum_phi_r = self.relations.sum_phi()
            summary_rows += [Row("Relations", num_r), Row("Σφ_r", sum_phi_r)]
            if phi_label != "Φ":
                # Under IIT 4.0, Φ is the structure integrated information —
                # the sum of the two rows above it — and is distinct from φₛ.
                if self.scope is None:
                    big_phi_label = "Φ"
                elif self.big_phi_is_lower_bound:
                    big_phi_label = "Φ (scoped LB)"
                else:
                    big_phi_label = "Φ (scoped)"
                summary_rows.insert(0, Row(big_phi_label, sum_phi_d + sum_phi_r))
        if self.reading_status in ("tied", "indeterminate", "unknown"):
            summary_rows.append(
                Row(
                    "Mechanism readings", f"{self.reading_status} (representative shown)"
                )
            )
        state_tie = getattr(self.sia, "state_tie", None)
        if (
            not isinstance(self.relations, NullRelations)
            and state_tie is not None
            and state_tie.status == "inapplicable"
        ):
            n_tied = len(state_tie.alternatives)
            summary_rows.append(
                Row(
                    "System state",
                    f"tied at φ_s = 0 ({n_tied} states; diagnostic Φ)",
                )
            )
        if self.distinctions.resolution_method == "greedy":
            summary_rows.append(Row("Reading selection", "Greedy (Φ may be suboptimal)"))
        elif self.distinctions.resolution_method == "exact":
            summary_rows.append(Row("Reading selection", "Exact joint search"))
        if self.scope is not None:
            summary_rows.append(Row("Scope", self.scope.summary()))

        distinctions_body = (
            capped_table(
                DISTINCTION_HEADERS,
                self.distinctions,
                distinction_table_row,
                total=num_d,
                header_tones=DISTINCTION_HEADER_TONES,
            ),
        )

        sections = [
            Section(rows=tuple(summary_rows)),
            Section(label="Distinctions", body=distinctions_body),
        ]
        if num_r:
            from pyphi.relations import relations_table

            table = relations_table(self.relations)
            if table is not None:
                sections.append(Section(label="Relations", body=(table,)))

        if verbosity >= FULL and self.sia is not None:
            # Embed the SIA's sections flat (the unlabeled summary becomes a
            # "System irreducibility" section), matching how every other card
            # embeds a sub-object — no nested boxes. Cap the embedded SIA at
            # FULL so the CES card carries a single Provenance section (its
            # own) rather than also surfacing the embedded SIA's.
            sections.extend(
                Section(
                    label=sec.label or "System irreducibility",
                    rows=sec.rows,
                    body=sec.body,
                    tone=sec.tone,
                )
                for sec in self.sia._describe(min(verbosity, FULL)).sections
            )

        if verbosity >= PROVENANCE and self.provenance is not None:
            from pyphi.display.provenance import provenance_section

            sections.append(provenance_section(self.provenance))

        return Description(
            title=cls,
            sections=tuple(sections),
            compact=f"{cls}({phi_label}={format_value(sia_phi)})",
        )

    @property
    def sum_phi_relations(self):
        return self.relations.sum_phi()

    @property
    def sum_phi_distinctions(self):
        return self.distinctions.sum_phi()

    @property
    def big_phi(self):
        """float: Φ, the structure integrated information — the sum of
        distinction and relation φ.

        Raises
        ------
        AttributeError
            For a structure computed under IIT 3.0, which has no relations and
            so no structure integrated information. That version's Φ is the
            system-level value ``sia.phi``.
        """
        if system_phi_label(self.config, self.sia) == "Φ":
            raise AttributeError(
                "IIT 3.0 has no structure integrated information; its Φ is the "
                "system-level value on `.phi`."
            )
        return self.sum_phi_distinctions + self.sum_phi_relations

    def _resolve_members(self, items) -> ResolvedDistinctions:
        """Resolve an iterable of distinctions or mechanisms to this
        structure's own distinction objects.

        A mechanism is given as unit labels or unit indices (see
        :meth:`_mechanism_indices`). Raises ``ValueError`` for a mechanism
        that specifies no distinction in the structure, and for one that
        names an unknown unit.
        """
        from .distinction import Distinction

        by_mechanism = self._by_mechanism()
        members = {}
        for item in items:
            if isinstance(item, Distinction):
                mechanism = tuple(item.mechanism)
            else:
                try:
                    mechanism = self._mechanism_indices(item)
                except ValueError as error:
                    raise ValueError(self._not_a_member(item, error)) from None
            if mechanism not in by_mechanism:
                raise ValueError(self._not_a_member(mechanism))
            # A label, an index tuple and a distinction can all name the
            # same member. A view includes it once.
            members[mechanism] = by_mechanism[mechanism]
        return self.distinctions._selection(tuple(members.values()))

    def fold(self, distinctions) -> PhiFold:
        """Return the Φ-fold seeded by the given distinctions.

        ``distinctions`` is an iterable of :class:`Distinction` objects or
        mechanisms drawn from this structure, each mechanism given as unit
        labels or unit indices (``("A", "B")``, ``"A"`` or ``(0, 1)``). The
        fold contains those distinctions and every relation incident to at
        least one of them. Each mechanism counts once.
        """
        from pyphi.relations import AnalyticalRelations
        from pyphi.relations import ConcreteRelations
        from pyphi.relations import NullRelations

        seeds = self._resolve_members(distinctions)

        if isinstance(self.relations, NullRelations):
            raise ValueError(
                "folding requires relations; this cause-effect structure has "
                "none (e.g. IIT 3.0)"
            )
        if isinstance(self.relations, ConcreteRelations):
            seed_set = set(seeds)
            incident = ConcreteRelations(
                r for r in self.relations if not seed_set.isdisjoint(r)
            )
        elif isinstance(self.relations, AnalyticalRelations):
            from pyphi.relations import AnalyticalFoldRelations

            # A fold stores only its seeds in self.distinctions. Its
            # relations still refer to the entire source structure.
            incident = AnalyticalFoldRelations(self.relations.distinctions, seeds)
        else:
            raise TypeError(
                f"cannot fold a structure with {type(self.relations).__name__} relations"
            )
        return PhiFold(
            sia=self.sia,
            distinctions=seeds,
            relations=incident,
            config=self.config,
            parent=self,
        )

    def distinction_folds(self):
        """Yield the single-distinction Φ-fold of each distinction, in order."""
        for distinction in self.distinctions:
            yield self.fold([distinction])

    def distinction_importance(self):
        """Rank the distinctions by their additive contribution to Φ.

        Each distinction's importance is its single-distinction Φ-fold
        contribution: its own φ plus its share of each incident relation's
        φ (``φ_r / |r|`` per bound seed). These contributions sum to
        ``big_phi`` up to floating-point rounding. The analytical backend
        sorts each overlap group once and accumulates the shares for all
        distinctions in the group together. The concrete backend visits
        each stored relation to apportion its strength to all its members.

        Returns
        -------
        list[tuple[Distinction, float]]
            ``(distinction, contribution)`` pairs, sorted by descending
            contribution; ties are broken by mechanism for determinism. The
            removal cost of a distinction (everything its relations carry,
            not just its share) is the ``big_phi`` of its fold:
            ``self.fold([distinction]).big_phi``.
        """
        from pyphi.relations import AnalyticalRelations
        from pyphi.relations import ConcreteRelations

        if isinstance(self.relations, (AnalyticalRelations, ConcreteRelations)):
            shares = self.relations._shares_by_distinction(self.distinctions.mechanisms)
            pairs = [(d, d.phi + shares[d.mechanism]) for d in self.distinctions]
        else:
            pairs = [
                (fold.distinctions[0], fold.big_phi_contribution)
                for fold in self.distinction_folds()
            ]
        # numerics: exact — deterministic total order for a ranking display;
        # selection among near-ties is the caller's concern.
        return sorted(pairs, key=lambda pair: (-pair[1], tuple(pair[0].mechanism)))

    def induce(self, distinctions) -> InducedSubstructure:
        """Return the induced substructure on the given distinctions: those
        distinctions plus exactly the relations whose relata are all among
        them.

        ``distinctions`` is an iterable of :class:`Distinction` objects or
        mechanisms drawn from this structure, each mechanism given as unit
        labels or unit indices (``("A", "B")``, ``"A"`` or ``(0, 1)``).
        Each mechanism counts once. Because a relation's φ depends only on
        its relata, the induced relation set equals what computing relations
        over the subset from scratch would produce. The result is
        relation-closed (no dangling relata), so it
        can be displayed, aggregated, and projected as a self-contained
        object — but it is a view of this structure, not the cause-effect
        structure of any system.
        """
        from pyphi.relations import AnalyticalRelations
        from pyphi.relations import ConcreteRelations
        from pyphi.relations import NullRelations

        bag = self._resolve_members(distinctions)
        if isinstance(self.relations, NullRelations):
            relations = self.relations
        elif isinstance(self.relations, ConcreteRelations):
            member_set = set(bag)
            relations = ConcreteRelations(
                r for r in self.relations if member_set.issuperset(r)
            )
        elif isinstance(self.relations, AnalyticalRelations):
            relations = AnalyticalRelations(bag)
        else:
            raise TypeError(
                f"cannot induce a substructure of a structure with "
                f"{type(self.relations).__name__} relations"
            )
        return InducedSubstructure(
            sia=self.sia,
            distinctions=bag,
            relations=relations,
            config=self.config,
            parent=self,
        )

    def _check_same_frame(self, other: CauseEffectStructure) -> None:
        """Raise unless ``other`` has the same candidate-system node indices
        and current state.

        Value-based distinction identity is only meaningful within one
        frame; combining structures across frames would silently produce
        empty results instead of raising. A structure does not record its
        substrate, so two structures from *different substrates* with
        identical node indices and state cannot be detected here; for such
        pairs the combination degrades safely to an empty intersection,
        because distinction equality also compares purviews, φ, and
        repertoires. The config snapshots are not compared.
        """
        from pyphi.condensation import _sia_unit_indices

        mine = (
            _sia_unit_indices(self.sia),
            getattr(self.sia, "current_state", None),
        )
        theirs = (
            _sia_unit_indices(other.sia),
            getattr(other.sia, "current_state", None),
        )
        if mine != theirs:
            raise ValueError(
                "structures are not in the same frame: "
                f"(unit_indices, state) {mine} != {theirs}"
            )

    def meet(self, other: CauseEffectStructure) -> InducedSubstructure:
        """The induced substructure on the distinctions common to both
        structures (value equality).

        Because a relation's φ depends only on its relata, the result's
        relation set equals the intersection of the two structures'
        relation sets. Requires both structures to be in the same frame;
        raises ``ValueError`` otherwise. The result is a view of ``self``.
        """
        self._check_same_frame(other)
        common = set(self.distinctions) & set(other.distinctions)
        return self.induce(d.mechanism for d in common)

    def relabel(self, mapping, unit_labels=None) -> CauseEffectStructure:
        """Return this structure rewritten through the node-index bijection
        ``mapping``. See :func:`pyphi.relabel.relabel_ces`."""
        from pyphi.relabel import relabel_ces

        return relabel_ces(self, mapping, unit_labels=unit_labels)

    def explain(self) -> Any:
        """Explain the underlying SIA together with this structure's φ totals."""
        from dataclasses import replace

        from pyphi.relations import NullRelations

        from .explanation import Finding

        system = self.sia.explain()
        findings = [
            Finding("sum_phi_d", "Sum of distinction φ", self.distinctions.sum_phi())
        ]
        if not isinstance(self.relations, NullRelations):
            findings.append(
                Finding("sum_phi_r", "Sum of relation φ", self.relations.sum_phi())
            )
            big_phi_label = (
                "Structure Φ"
                if self.scope is None
                else (
                    "Structure Φ (certified lower bound)"
                    if self.big_phi_is_lower_bound
                    else "Structure Φ (scoped)"
                )
            )
            findings.append(Finding("big_phi", big_phi_label, self.big_phi))
            state_tie = getattr(self.sia, "state_tie", None)
            if state_tie is not None and state_tie.status == "inapplicable":
                n_tied = len(state_tie.alternatives)
                findings.append(
                    Finding(
                        "diagnostic_big_phi",
                        "Diagnostic Φ",
                        (
                            "conditional on canonical tie-break among "
                            f"{n_tied} tied states at φ_s = 0"
                        ),
                        detail=(
                            ("n_tied_states", n_tied),
                            ("state_tie_status", state_tie.status),
                        ),
                    )
                )
        if self.distinctions.resolution_method == "greedy":
            findings.append(
                Finding(
                    "reading_selection",
                    "Reading selection",
                    "Greedy (Φ may be suboptimal)",
                )
            )
        elif self.distinctions.resolution_method == "exact":
            findings.append(
                Finding("reading_selection", "Reading selection", "Exact joint search")
            )
        if self.scope is not None:
            findings.append(
                Finding(
                    "scope",
                    "Scope",
                    self.scope.summary(),
                    detail=(
                        ("certified_lower_bound", self.big_phi_is_lower_bound),
                        ("reading_selection", self.distinctions.resolution_method),
                    ),
                )
            )
        return replace(system, findings=(*system.findings, *findings))

    def _changes(self, other) -> tuple[Change, ...]:
        from pyphi import numerics

        changes: list[Change] = []
        a_by_mech = {d.mechanism: d for d in self.distinctions}
        b_by_mech = {d.mechanism: d for d in other.distinctions}
        changes.extend(
            Change("distinction_lost", mech, a_value=a_by_mech[mech].phi)
            for mech in a_by_mech.keys() - b_by_mech.keys()
        )
        changes.extend(
            Change("distinction_gained", mech, b_value=b_by_mech[mech].phi)
            for mech in b_by_mech.keys() - a_by_mech.keys()
        )
        for mech in a_by_mech.keys() & b_by_mech.keys():
            da, db = a_by_mech[mech], b_by_mech[mech]
            changed = (
                not numerics.eq(float(da.phi), float(db.phi))
                or da.cause.purview != db.cause.purview
                or da.effect.purview != db.effect.purview
            )
            if changed:
                changes.append(
                    Change("distinction_changed", mech, a_value=da.phi, b_value=db.phi)
                )
        a_rels, b_rels = self.relations, other.relations
        if not numerics.eq(float(a_rels.sum_phi()), float(b_rels.sum_phi())):
            changes.append(
                Change(
                    "relation_sum_phi",
                    None,
                    a_value=a_rels.sum_phi(),
                    b_value=b_rels.sum_phi(),
                )
            )
        if a_rels.num_relations() != b_rels.num_relations():
            changes.append(
                Change(
                    "relation_count",
                    None,
                    a_value=a_rels.num_relations(),
                    b_value=b_rels.num_relations(),
                )
            )
        a_spec, b_spec = a_rels.degree_spectrum(), b_rels.degree_spectrum()
        for degree in sorted(a_spec.keys() | b_spec.keys()):
            av, bv = a_spec.get(degree), b_spec.get(degree)
            same = (
                av is not None
                and bv is not None
                and av[0] == bv[0]
                and numerics.eq(av[1], bv[1])
            )
            if not same:
                changes.append(Change("relation_degree", degree, a_value=av, b_value=bv))
        from pyphi.relations import AnalyticalRelations

        if not isinstance(a_rels, AnalyticalRelations) and not isinstance(
            b_rels, AnalyticalRelations
        ):
            a_set = set(a_rels)  # pyright: ignore[reportArgumentType]  # non-analytical relations are iterable
            b_set = set(b_rels)
            changes.extend(
                Change("relation_lost", tuple(sorted(r.mechanisms)), a_value=r.phi)
                for r in a_set - b_set
            )
            changes.extend(
                Change("relation_gained", tuple(sorted(r.mechanisms)), b_value=r.phi)
                for r in b_set - a_set
            )
        return tuple(changes)

    def diff(self, other) -> ResultDiff:
        """Structured delta from this cause-effect structure to ``other``.

        Under IIT 4.0 a structure has two integrated-information values and
        the delta reports both under their own names: ``delta_big_phi`` is
        the change in structure integrated information Φ, which the subject
        line states, and ``delta_phi`` is the change in system integrated
        information φₛ. Under IIT 3.0, which has a single system-level Φ,
        ``delta_phi`` is the change in that Φ and ``delta_big_phi`` is
        ``None``.

        The structural changes include differences visible at the finer
        of the two recorded precisions. If either record is missing, the
        comparison uses the active precision.

        Raises
        ------
        TypeError
            If ``other`` is not a cause-effect structure, or if one
            structure was computed under IIT 3.0 and the other under
            IIT 4.0, whose Φ are different quantities.
        """
        if not isinstance(other, CauseEffectStructure):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        mine = system_phi_label(self.config, self.sia)
        theirs = system_phi_label(other.config, other.sia)
        if mine != theirs:
            raise TypeError(
                "cannot diff a cause-effect structure computed under IIT 3.0 "
                "against one computed under IIT 4.0: their Φ are different "
                "quantities"
            )
        common = _diff_common(self.sia, other.sia)
        if mine == "Φ":
            # IIT 3.0: Φ is the system-level value on the SIA.
            delta_big_phi = None
            headline = common["delta_phi"]
        else:
            delta_big_phi = float(other.big_phi) - float(self.big_phi)
            headline = delta_big_phi
        with _use_recorded_precision(self, other):
            changes = self._changes(other)
        return ResultDiff(
            subject=f"ΔΦ = {format_value(headline)}",
            level="system",
            delta_phi=common["delta_phi"],
            mip_changed=common["mip_changed"],
            changes=changes,
            config_diff=(
                self.config.diff(other.config) if self.config and other.config else {}
            ),
            substrate_note=common["substrate_note"],
            delta_big_phi=delta_big_phi,
            delta_phi_label=f"Δ{mine}",
        )


@dataclass(frozen=True, eq=False, repr=False)
class StructureView(CauseEffectStructure):
    """A part of a cause-effect structure, carrying the structure it was
    taken from as ``parent``. Concrete views are :class:`PhiFold`
    (seeds + incident relations) and :class:`InducedSubstructure`
    (distinction subset + the relations contained in it)."""

    parent: CauseEffectStructure = field(kw_only=True)

    def _not_serializable_message(self) -> str:
        return (
            f"{type(self).__name__} is a view into its parent structure and "
            f"has no serialized form; save the parent CauseEffectStructure "
            f"instead"
        )

    def save(self, target: Any, **kwargs: Any) -> None:
        """Views have no serialized form; save the parent structure."""
        raise NotImplementedError(self._not_serializable_message())


@dataclass(frozen=True, eq=False, repr=False)
class InducedSubstructure(StructureView):
    """A relation-closed slice of a cause-effect structure: a subset of its
    distinctions together with exactly the relations whose relata all
    belong to the subset.

    Every relation endpoint is present (``relation_closed`` is True), so
    aggregation and projection treat it as self-contained. It is not the
    cause-effect structure of any system: its distinctions were computed
    and congruence-resolved in the parent structure's frame.
    """


@dataclass(frozen=True, eq=False, repr=False)
class PhiFold(StructureView):
    """A slice of a cause-effect structure: a set of seed distinctions and
    the relations incident to them.

    ``distinctions`` holds the seeds; ``relations`` holds every relation that
    binds at least one seed; ``sia`` and ``config`` come from the structure the
    fold was taken from, available as ``parent``. A fold is not a self-contained
    cause-effect structure — its relations may reference distinctions outside
    ``distinctions`` — so it is not accepted by ``plot_ces``/``project_ces``;
    use :meth:`plot` or :func:`~pyphi.visualize.highlight_phi_fold` to
    visualize it against its parent structure.
    """

    @property
    def relation_closed(self) -> bool:
        """False: incident relations may reference non-seed distinctions."""
        return False

    def plot(self, **kwargs: Any) -> Any:
        """Plot this Φ-fold against its parent structure with
        :func:`pyphi.visualize.highlight_phi_fold`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.highlight_phi_fold`.

        Returns
        -------
        Any
            The figure that :func:`pyphi.visualize.highlight_phi_fold` returns.
        """
        from pyphi.visualize import highlight_phi_fold

        return highlight_phi_fold(self, **kwargs)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        num_d = len(self.distinctions)
        sum_phi_d = self.sum_phi_distinctions
        num_r = (
            self.relations.num_relations()
            if hasattr(self.relations, "num_relations")
            else None
        )
        sum_phi_r_contrib = self.sum_phi_relations_contribution
        big_phi_contrib = self.big_phi_contribution
        sia_phi = getattr(self.sia, "phi", None)

        summary_rows = [
            Row(system_phi_label(self.config, self.sia), sia_phi),
            Row("Seed distinctions", num_d),
            Row("Σφ_d", sum_phi_d),
            Row("Incident relations", num_r),
            Row("Σφ_r (apportioned)", sum_phi_r_contrib),
            Row("Φ_d (contribution)", big_phi_contrib),
        ]

        distinctions_body = (
            capped_table(
                DISTINCTION_HEADERS,
                self.distinctions,
                distinction_table_row,
                total=num_d,
                header_tones=DISTINCTION_HEADER_TONES,
            ),
        )

        sections = [
            Section(rows=tuple(summary_rows)),
            Section(label="Seed distinctions", body=distinctions_body),
        ]
        if num_r:
            from pyphi.relations import relations_table

            table = relations_table(self.relations)
            if table is not None:
                sections.append(Section(label="Incident relations", body=(table,)))

        return Description(
            title=cls,
            sections=tuple(sections),
            compact=f"{cls}(Φ_d={format_value(big_phi_contrib)})",
        )

    @property
    def sum_phi_relations_contribution(self):
        """Σ over incident relations of ``φ_r · |r ∩ F| / |r|``, where ``F``
        is the set of seed distinctions — the seeds' share of each incident
        relation's φ.
        """
        from pyphi.relations import AnalyticalFoldRelations

        if isinstance(self.relations, AnalyticalFoldRelations):
            return self.relations.share_weighted_sum_phi()
        return self.relations._sum_shares(self.distinctions.mechanisms)

    @property
    def big_phi_contribution(self):
        """The fold's additive contribution to the structure's Φ: the seed
        distinctions' full φ plus the seeds' share of each incident
        relation's φ (``φ_r · |r ∩ F| / |r|``). Summing this over the folds
        of any partition of the structure's distinctions recovers
        ``big_phi``.
        """
        return self.sum_phi_distinctions + self.sum_phi_relations_contribution
