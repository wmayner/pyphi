# models/ces.py
"""The cause-effect structure that a system specifies.

:class:`CauseEffectStructure` holds a system's distinctions and the relations
among them. A *Φ-structure* is the cause-effect structure of a complex
(Albantakis et al. 2023, p. 11). PyPhi uses the same class for both: a
structure is a Φ-structure when the system that specifies it is a complex.

:class:`PhiFold` and :class:`InducedSubstructure` are parts of a structure,
returned by its :meth:`~CauseEffectStructure.fold` and
:meth:`~CauseEffectStructure.induce` methods.

Notes
-----
IIT 3.0 has no relations (see :doc:`/howto/earlier-versions`). A structure
computed under it holds an empty :class:`~pyphi.relations.NullRelations`, and
its Φ is the system-level value ``ces.sia.phi``.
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
    """The cause-effect structure of a system: its distinctions and relations.

    ``pyphi.analyze(substrate, state).ces`` and
    :meth:`System.ces() <pyphi.system.System.ces>` return one. Iterating over it
    gives its distinctions, and ``relations`` holds its relations. Its Φ is
    :attr:`big_phi`; φₛ and the rest of the system's analysis are in ``sia``.

    Use ``to_pandas()`` for a table with one row per distinction,
    :meth:`explain` for what determined φₛ, :meth:`diff` to compare two
    structures, :meth:`plot` to draw one, and ``save()`` to write it to a file.
    :meth:`fold` and :meth:`induce` select a part of it.

    Attributes
    ----------
    sia : SystemIrreducibilityAnalysis
        The analysis of the system that specifies this structure, with φₛ
        (``sia.phi``), the minimum partition (``sia.partition``) and the
        specified cause-effect state (``sia.system_state``).
    distinctions : ResolvedDistinctions
        The distinctions whose cause and effect are congruent with the system's
        specified state.
    relations : Relations
        The relations among those distinctions. By default they are counted and
        summed in closed form without being listed; see
        :class:`~pyphi.relations.AnalyticalRelations`.
    config : ConfigSnapshot or None
        The settings used for the computation, or ``None`` if unknown.
    provenance : Provenance or None
        The versions, time and duration of the computation, or ``None`` if they
        were not recorded.
    scope : CESScope or None
        The limits placed on the mechanisms and purviews considered, or ``None``
        if there were none.

    Notes
    -----
    ``len(ces)`` is the number of distinctions. An integer or a slice selects by
    position (``ces[0]``, ``ces[:2]``). Unit labels, or a tuple of unit indices,
    name a mechanism and select the distinction it specifies (``ces["A"]``,
    ``ces["A", "B"]``, ``ces[(0, 1)]``, and ``ces[(0,)]`` for a single unit); a
    mechanism that specifies none raises :class:`KeyError`. :meth:`get` and
    ``in`` take a mechanism in the same form.

    A structure is true in a boolean test when it has at least one distinction.
    A system with φₛ = 0 still specifies a cause-effect structure, so test
    ``ces.sia`` to ask whether φₛ is positive.

    ``<``, ``>`` and ``max()`` compare structures by φₛ, the quantity that
    selects complexes, and not by Φ. Two structures are equal when their system
    analyses, distinctions, relations and scopes are equal. Relations in closed
    form equal the same relations listed one by one.

    Examples
    --------
    >>> import pyphi
    >>> ces = pyphi.examples.basic_system().ces()
    >>> [distinction.mechanism_label for distinction in ces]
    ['b', 'c']
    >>> ces["C"].effect_purview
    (0, 1)
    >>> ces.big_phi
    1.125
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
        """Every distinction in the structure, followed by every relation.

        Notes
        -----
        Iterating lists the relations one by one, even when the structure holds
        them in closed form (the default). Their number can grow exponentially
        with the number of distinctions, so check ``relations.num_relations()``
        first.
        """
        from pyphi.relations import AnalyticalRelations

        yield from self.distinctions
        relations: Any = self.relations
        if isinstance(relations, AnalyticalRelations):
            relations = relations.materialize()
        yield from relations

    def _unit_labels(self) -> Any:
        """The labels of the structure's units, or ``None``."""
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
            structure has no unit labels.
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
        """Return the distinction specified by a mechanism, or a default.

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
        """Whether every relation is among this object's own distinctions.

        True for a whole structure and for an :class:`.InducedSubstructure`.
        False for a :class:`.PhiFold`, whose relations can include distinctions
        outside the fold.
        """
        return True

    def order_by(self) -> float:
        """Return φₛ, the value that comparison operators use.

        Under IIT 3.0 it is that version's system-level Φ.
        """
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
        """How settled the choice among tied causes and effects is.

        A mechanism can have several causes, or several effects, that tie: more
        than one purview with the same maximal φ, or more than one state that it
        specifies equally strongly. Each possible answer is called a *reading*
        of the mechanism. PyPhi keeps the combination of readings, one per
        distinction, that gives the largest Φ. This property says how certain
        that choice is:

        - ``"unique"``: only one combination is possible, or only one gives the
          largest Φ.
        - ``"tied"``: several combinations give the largest Φ. The structure
          shows the first of them in a fixed order.
        - ``"indeterminate"``: several do, and at least two of the resulting
          structures differ by more than the names of their units.
        - ``"unknown"``: the combination shown gives the largest Φ, but PyPhi did
          not establish whether others do too.
        - ``"uncertified"``: the readings were chosen one distinction at a time,
          so another combination may give a larger Φ.
        - ``None``: not recorded.

        See :doc:`/howto/tie-breaking`.
        """
        from .quality import reading_quality

        return reading_quality(self.distinctions)["reading_status"]

    @property
    def big_phi_is_lower_bound(self) -> bool:
        """Whether Φ here is a certified lower bound on the full structure's Φ.

        This matters for a structure computed with a ``scope``, which leaves out
        some mechanisms or purviews. When True, the Φ of the same system in the
        same specified state, computed without a scope, is at least
        :attr:`big_phi`. It is always False for a structure without a scope,
        whose Φ is already the full value.

        Notes
        -----
        The bound holds only when the scope limits mechanisms and not purviews,
        every partition search was exact and covered the configured partitions,
        and no choice among tied causes and effects could change as mechanisms
        are added (``distinctions.resolution_method`` is ``"unique"`` or
        ``"equivalent"``). A scope that came with precomputed distinctions does
        not qualify, because it cannot be checked against this system.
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
        """Σφ_r, the sum of φ over the relations."""
        return self.relations.sum_phi()

    @property
    def sum_phi_distinctions(self):
        """Σφ_d, the sum of φ over the distinctions."""
        return self.distinctions.sum_phi()

    @property
    def big_phi(self):
        """Φ, the structure integrated information.

        The sum of φ over the distinctions and relations. It is a different
        quantity from φₛ, which is ``sia.phi``.

        Raises
        ------
        AttributeError
            If the structure was computed under IIT 3.0, which has no relations
            and so no structure integrated information. That version's Φ is the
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
        """Return the Φ-fold of one or more distinctions.

        A Φ-fold is a set of distinctions together with every relation that
        includes at least one of them. Use it to ask which part of the structure
        a mechanism is responsible for.

        Parameters
        ----------
        distinctions : Iterable
            Distinctions of this structure, or their mechanisms as unit labels
            or unit indices. Give a list even for one mechanism, as in
            ``ces.fold([("A", "B")])``. A repeated mechanism counts once.

        Returns
        -------
        PhiFold
            The distinctions and their relations, with this structure as its
            ``parent``.

        Raises
        ------
        ValueError
            If a mechanism specifies no distinction in this structure, or if the
            structure was computed under IIT 3.0, which has no relations.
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
        """Yield the Φ-fold of each distinction by itself, in order."""
        for distinction in self.distinctions:
            yield self.fold([distinction])

    def distinction_importance(self):
        """Return each distinction's contribution to Φ, largest first.

        A distinction contributes its own φ_d and an equal share of the φ_r of
        each relation it belongs to: φ_r divided by the number of distinctions in
        the relation. The contributions sum to :attr:`big_phi`, up to rounding.

        Returns
        -------
        list[tuple[Distinction, float]]
            Pairs of a distinction and its contribution. Equal contributions are
            ordered by mechanism.

        Notes
        -----
        The Φ that would be lost along with a distinction is at least as large,
        because its relations are lost entirely and not only its share of them.
        That value is ``ces.fold([distinction]).big_phi``.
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
        """Return the part of the structure made up of the given distinctions.

        It contains those distinctions and every relation whose members are all
        among them. Because a relation's φ depends only on its members, these
        are the relations that the distinctions would have on their own.

        Parameters
        ----------
        distinctions : Iterable
            Distinctions of this structure, or their mechanisms as unit labels
            or unit indices. Give a list even for one mechanism, as in
            ``ces.induce([("A", "B")])``. A repeated mechanism counts once.

        Returns
        -------
        InducedSubstructure
            The selected distinctions and relations, with this structure as its
            ``parent``. It is a part of this structure, not the cause-effect
            structure of a smaller system.

        Raises
        ------
        ValueError
            If a mechanism specifies no distinction in this structure.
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
        """Raise unless ``other`` has the same system units and current state.

        Distinctions of different systems or states can be equal, so combining
        their structures would give a result instead of an error. A structure
        does not record its substrate, so two structures from *different
        substrates* with the same unit indices and state are not detected here.
        Their combination contains only the distinctions that agree in purviews,
        φ and repertoires. The configurations are not compared.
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
        """Return the distinctions that two structures share, with their relations.

        Distinctions are shared when they have the same mechanism, cause, effect
        and φ. The relations are those common to both structures.

        Parameters
        ----------
        other : CauseEffectStructure
            A structure of the same units in the same state, for example one
            computed with another setting.

        Returns
        -------
        InducedSubstructure
            The shared part, taken from this structure.

        Raises
        ------
        ValueError
            If the two structures have different units or a different state.
        """
        self._check_same_frame(other)
        common = set(self.distinctions) & set(other.distinctions)
        return self.induce(d.mechanism for d in common)

    def relabel(self, mapping, unit_labels=None) -> CauseEffectStructure:
        """Return this structure with its units renumbered.

        No φ value changes. See ``pyphi.relabel.relabel_ces()``.

        Parameters
        ----------
        mapping : Mapping[int, int] or Sequence[int]
            The new index of each unit, keyed by its current index, or a
            permutation whose entry ``i`` is the new index of unit ``i``.
        unit_labels : UnitLabels, optional
            The labels to use with the new indices. By default the current
            labels are kept, so that a unit takes the label of its new index.

        Returns
        -------
        CauseEffectStructure
            The renumbered structure.
        """
        from pyphi.relabel import relabel_ces

        return relabel_ces(self, mapping, unit_labels=unit_labels)

    def explain(self) -> Any:
        """Explain what determined φₛ, and add the structure's φ totals.

        Returns
        -------
        Explanation
            The explanation of ``sia``, followed by Σφ_d, Σφ_r and Φ, and by
            how tied causes and effects were chosen if there was a choice.
        """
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
        """Compare this structure with another and return what changed.

        Changes are from this structure to ``other``: the change in Φ
        (``delta_big_phi``) and in φₛ (``delta_phi``), the distinctions gained,
        lost or changed, and how the relations differ. A distinction counts as
        changed if its φ_d or one of its purviews differs.

        Relations are compared by their number and Σφ_r, in total and for each
        degree (the number of distinctions that a relation joins). By default,
        structures hold their relations in closed form. The individual relations
        gained and lost are listed only if neither structure does.

        Parameters
        ----------
        other : CauseEffectStructure
            The structure to compare with.

        Returns
        -------
        ResultDiff
            The differences.

        Raises
        ------
        TypeError
            If ``other`` is not a cause-effect structure, or if only one of the
            two was computed under IIT 3.0. Their Φ are different quantities.

        Notes
        -----
        Values are compared at the finer of the two recorded precisions, or at
        the current precision if either is unknown. For two structures computed
        under IIT 3.0, ``delta_phi`` is the change in that version's Φ and
        ``delta_big_phi`` is ``None``.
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
    """A part of a cause-effect structure.

    This is the base class of :class:`PhiFold` and :class:`InducedSubstructure`,
    which :meth:`CauseEffectStructure.fold` and
    :meth:`CauseEffectStructure.induce` return. A part cannot be saved; save its
    ``parent`` and select the part again after loading.

    Attributes
    ----------
    parent : CauseEffectStructure
        The structure that this part was taken from.
    """

    parent: CauseEffectStructure = field(kw_only=True)

    def _not_serializable_message(self) -> str:
        return (
            f"{type(self).__name__} is a view into its parent structure and "
            f"has no serialized form; save the parent CauseEffectStructure "
            f"instead"
        )

    def save(self, target: Any, **kwargs: Any) -> None:
        """Not available for a part of a structure. Save ``parent`` instead.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(self._not_serializable_message())


@dataclass(frozen=True, eq=False, repr=False)
class InducedSubstructure(StructureView):
    """Some of a structure's distinctions, with the relations among them.

    :meth:`CauseEffectStructure.induce` and :meth:`CauseEffectStructure.meet`
    return one. It has the attributes and methods of a
    :class:`CauseEffectStructure`, but it is not the cause-effect structure of
    any system: whether its causes and effects are congruent, and how ties among
    them were resolved, was decided in the whole structure (``parent``).
    """


@dataclass(frozen=True, eq=False, repr=False)
class PhiFold(StructureView):
    """A Φ-fold: some of a structure's distinctions and all of their relations.

    :meth:`CauseEffectStructure.fold` returns one. A Φ-fold is a part of the
    cause-effect structure (Albantakis et al. 2023). The fold of one distinction
    consists of that distinction and every relation it belongs to; the fold of
    several is the union of theirs.

    ``distinctions`` holds the chosen distinctions, ``relations`` every relation
    that includes at least one of them, and ``parent`` the whole structure. The
    relations can include distinctions outside the fold, so draw a fold with
    :meth:`plot`, which shows it within its parent, rather than with
    :func:`~pyphi.visualize.plot_ces`.
    """

    @property
    def relation_closed(self) -> bool:
        """False, because relations can include distinctions outside the fold."""
        return False

    def plot(self, **kwargs: Any) -> Any:
        """Draw this Φ-fold highlighted within its parent structure.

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
        """The fold's share of Σφ_r.

        Each relation counts in proportion to its members inside the fold: φ_r
        times the number of its distinctions in the fold, divided by the number
        of its distinctions.
        """
        from pyphi.relations import AnalyticalFoldRelations

        if isinstance(self.relations, AnalyticalFoldRelations):
            return self.relations.share_weighted_sum_phi()
        return self.relations._sum_shares(self.distinctions.mechanisms)

    @property
    def big_phi_contribution(self):
        """The fold's share of the parent structure's Φ.

        The φ_d of its distinctions plus :attr:`sum_phi_relations_contribution`.
        If the parent's distinctions are divided among several folds, their
        contributions sum to its Φ. ``big_phi`` is larger than this share when a
        relation includes distinctions outside the fold, because it counts the
        whole φ of every relation.
        """
        return self.sum_phi_distinctions + self.sum_phi_relations_contribution
