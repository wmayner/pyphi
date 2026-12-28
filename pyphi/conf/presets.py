"""The settings of each version of IIT, to apply with ``pyphi.config.override``.

- :data:`iit3`: IIT 3.0 (Oizumi et al. 2014).
- :data:`iit4_2023`: IIT 4.0 (Albantakis et al. 2023).
- :data:`iit4_2026`: IIT 4.0 with the intrinsic-information requirement (Mayner
  et al. 2026). These are PyPhi's default settings.

They are also available as ``pyphi.iit3`` and so on::

    with pyphi.config.override(**pyphi.iit3):
        analysis = pyphi.analyze(substrate, state)

A preset sets every option of ``pyphi.config.formalism`` except
``relation_computation``, which does not affect results. :data:`iit3` also sets
``precision``. ``print(pyphi.iit3["iit"])`` shows the values.

A preset cannot be changed. To compute with one option of a version changed,
write the option after the preset::

    pyphi.config.override(**pyphi.iit4_2023, shortcircuit_sia=False)

An option that the preset already has as a key of its own is replaced in a
copy::

    pyphi.config.override(**{**pyphi.iit3, "precision": 8})
"""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import AbstractContextManager
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

from pyphi.conf.formalism import ActualCausationConfig
from pyphi.conf.formalism import IITConfig


class _ReadOnlyMapping(Mapping[str, Any]):
    """A mapping that cannot be changed.

    Unlike :class:`types.MappingProxyType`, it can be copied and pickled.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return repr(self._data)

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self._data,))


# IIT 3.0 — Oizumi/Albantakis/Tononi 2014. Distribution-distance based.
#
# Tie-resolution paths consulted by the IIT 3.0 code path:
#
#   1. ``mip_tie_resolution`` — mechanism MIP selection
#      (``formalism.queries._find_mip_single_state`` →
#      ``resolve_ties.partitions``). Raw φ argmin per Oizumi 2014.
#   2. ``purview_tie_resolution`` — purview at MICE selection
#      (``resolve_ties.purviews``). ``["PHI", "PURVIEW_SIZE"]``
#      matches the canonical PyPhi 1.x ``pyphi_config_3.0.yml``.
#   3. ``sia_tie_resolution`` — system MIP within a subsystem
#      (``formalism.iit3._sia_map_reduce`` → ``resolve_ties.iit3_sias``).
#      The system MIP minimizes |Φ|, which differs from the signed
#      minimum only for a system-level measure that can be negative
#      (``ces_measure="SUM_SMALL_PHI"``). The strategy listed here then
#      breaks ties among the partitions of minimal |Φ|: raw φ argmin
#      with lex tie-break.
#   4. Cross-subsystem complex selection — hard-coded via
#      ``condensation.iit3_exclusion_cascade`` (no config knob).
#      Multi-candidate cliques are exclusion-postulate failures;
#      IIT 3.0 has no further postulate for escalation.
#
# Knobs that have no effect on the IIT 3.0 code path:
# ``system_phi_measure``, ``specification_measure``,
# ``system_partition_include_total``, ``relation_computation``,
# ``state_tie_resolution`` — guarded out at the call boundary or
# only consumed by 4.0-exclusive code.
# ``distinction_phi_normalization`` is ``"NONE"``: the 3.0 path never reads
# ``RIA.normalized_phi`` for any decision, so this skips the per-RIA division.
# ``shortcircuit_sia`` does NOT gate IIT 3.0's short-circuit logic;
# 3.0's early-exit conditions live in ``iit3._sia`` independent of
# the flag.
iit3: Mapping[str, Any] = _ReadOnlyMapping(
    {
        "iit": IITConfig(
            version="IIT_3_0",
            # Distribution-distance measures used at the mechanism and CES
            # levels. The 2015 EMD-fix in ``_emd`` enforces inter-constellation-
            # only mass flow; see ``pyphi/measures/ces.py:194-213``.
            mechanism_phi_measure="EMD",
            ces_measure="EMD",
            # IIT 3.0's system Φ is the CES-distance, not a 4.0 system
            # measure; pin GID explicitly so the default's
            # ``INTRINSIC_INFORMATION`` requirement is never inherited here.
            system_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            # IIT 3.0 partition schemes.
            mechanism_partition_scheme="JOINT_BIPARTITION",
            system_partition_scheme="DIRECTED_BIPARTITION",
            # Paper-faithful: a single node with a self-loop does not generate
            # phi by itself.
            single_micro_units_with_selfloops_have_phi=False,
            # Two-step purview tie resolution: prefer larger phi, break
            # remaining ties by larger purview. Matches PyPhi 1.x's
            # ``pyphi_config_3.0.yml`` default.
            purview_tie_resolution=["PHI", "PURVIEW_SIZE"],
            mip_tie_resolution=["PHI", "PARTITION_LEX"],
            sia_tie_resolution=["PHI", "PARTITION_LEX"],
            # Paper-faithful: a cut can introduce a new concept; PyPhi does
            # not optimize this away.
            assume_partitions_cannot_create_new_concepts=False,
            distinction_phi_normalization="NONE",
            # Background units are fixed at their observed current state on the
            # cause side (the PyPhi 1.x / post-2014-literature convention), so
            # proper-subset analyses reproduce PyPhi 1.x results. Oizumi et al.
            # (2014) itself fixed them at their actual past state for causes
            # (IIT 4.0, S2 Text). The global default is IIT 4.0 Eq. 4 causal
            # marginalization.
            background_conditioning="CONDITION_CURRENT_STATE",
        ),
        "actual_causation": ActualCausationConfig(
            # PMI is the paper-canonical alpha measure for IIT 3.0 actual
            # causation (Albantakis et al. 2019).
            alpha_measure="PMI",
        ),
        # IIT 3.0 uses precision 6, the tolerance at which its published values
        # were computed.
        "precision": 6,
    }
)
"""The settings of IIT 3.0 (Oizumi et al. 2014).

Its measure is the earth mover's distance, which needs the ``emd`` extra.
``precision`` is set to 6, the default of PyPhi 1.x.

:meta hide-value:"""

# The measure fields are set explicitly, not left to the ``IITConfig`` dataclass
# defaults: those defaults encode the *default* formalism (IIT 4.0 2026, whose
# ``system_phi_measure`` is ``INTRINSIC_INFORMATION``), so a non-default
# preset that omitted a measure would silently inherit the requirement. A preset is an
# absolute formalism, independent of what the current default happens to be.
iit4_2023: Mapping[str, Any] = _ReadOnlyMapping(
    {
        "iit": IITConfig(
            version="IIT_4_0_2023",
            # IIT 4.0 system φ without the requirement: GID at every level.
            mechanism_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            system_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            specification_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            # System MIP: smallest normalized φ; among partitions whose
            # clamped normalized φ is zero, the most negative unclamped
            # value; then largest raw φ; then lexicographic order.
            sia_tie_resolution=(
                "NORMALIZED_PHI",
                "SIGNED_NORMALIZED_PHI",
                "NEGATIVE_PHI",
                "PARTITION_LEX",
            ),
        ),
        "actual_causation": ActualCausationConfig(),
    }
)
"""The settings of IIT 4.0 (Albantakis et al. 2023).

φₛ = min(φ_c, φ_e), without the intrinsic-information requirement.

:meta hide-value:"""

iit4_2026: Mapping[str, Any] = _ReadOnlyMapping(
    {
        "iit": IITConfig(
            version="IIT_4_0_2026",
            mechanism_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            # System φ applies the intrinsic-information requirement, Eq. 23.
            system_phi_measure="INTRINSIC_INFORMATION",
            specification_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            # System MIP: smallest normalized φ; among partitions whose
            # clamped normalized φ is zero, the most negative unclamped
            # value; then largest raw φ; then lexicographic order.
            sia_tie_resolution=(
                "NORMALIZED_PHI",
                "SIGNED_NORMALIZED_PHI",
                "NEGATIVE_PHI",
                "PARTITION_LEX",
            ),
        ),
        "actual_causation": ActualCausationConfig(),
    }
)
"""The settings of IIT 4.0 with the intrinsic-information requirement.

φₛ = min(φ_c, φ_e, ii(s)) (Mayner et al. 2026, Eq. 23). These are PyPhi's
defaults.

:meta hide-value:"""

# Map a formalism version-name string (as stored in
# ``config.formalism.iit.version``) to its preset dict, for callers that select
# a formalism by name (e.g. ``pyphi.sweep``, ``pyphi.analyze``).
by_name: Mapping[str, Mapping[str, Any]] = _ReadOnlyMapping(
    {
        "IIT_3_0": iit3,
        "IIT_4_0_2023": iit4_2023,
        "IIT_4_0_2026": iit4_2026,
    }
)
"""The presets by version, which is ``"IIT_3_0"``, ``"IIT_4_0_2023"`` or
``"IIT_4_0_2026"``.

:meta hide-value:"""

# Options that choose how a quantity is computed, not its value. Applying a
# preset keeps their current values, so a preset never undoes them.
_STRATEGY_FIELDS = ("relation_computation",)

# Mark each preset's IITConfig so that applying it can be told apart from an
# explicit IITConfig that happens to equal it. The mark is an instance
# attribute outside the dataclass fields: copy, deepcopy and pickle keep it,
# dataclasses.replace() drops it, and equality ignores it.
_PRESET_MARK = "_pyphi_preset"
for _preset in (iit3, iit4_2023, iit4_2026):
    object.__setattr__(_preset["iit"], _PRESET_MARK, True)

# The same presets under the names they are exported by (``pyphi.iit3`` ...).
_ALIASES: dict[str, str] = {
    "iit3": "IIT_3_0",
    "iit4_2023": "IIT_4_0_2023",
    "iit4_2026": "IIT_4_0_2026",
}


def canonical(formalism: Any) -> str | None:
    """Return the name of the version of IIT that a ``formalism`` argument selects.

    Parameters
    ----------
    formalism : str, mapping or None
        The name of a version (``"IIT_3_0"``) or of its preset (``"iit3"``), in
        upper or lower case, or the preset itself (``pyphi.iit3``).

    Returns
    -------
    str or None
        The version, which is a key of :data:`by_name`, or ``None`` if
        ``formalism`` is ``None``.

    Raises
    ------
    ValueError
        If there is no such version, or if ``formalism`` is a preset with
        changes. Apply a changed preset with ``pyphi.config.override`` instead.

    Examples
    --------
    >>> from pyphi.conf import presets
    >>> presets.canonical("iit3")
    'IIT_3_0'
    """
    if formalism is None:
        return None
    if isinstance(formalism, Mapping):
        name = getattr(formalism.get("iit"), "version", None)
    else:
        name = _ALIASES.get(str(formalism).lower(), str(formalism).upper())
    preset = by_name.get(name) if isinstance(name, str) else None
    if preset is None:
        valid = ", ".join(sorted(by_name))
        raise ValueError(f"unknown formalism {formalism!r}; expected one of: {valid}")
    if isinstance(formalism, Mapping) and dict(formalism) != dict(preset):
        raise ValueError(
            f"formalism= selects a published version of IIT by its preset, but "
            f"this mapping differs from the {name} preset. To compute with "
            "modified settings, apply them with pyphi.config.override(**settings) "
            "and leave formalism unset."
        )
    return name


def _keep_strategy(iit: Any, current: Any) -> Any:
    """Return the settings to apply for ``iit``, keeping ``relation_computation``.

    Parameters
    ----------
    iit : IITConfig
        The settings that are about to be applied.
    current : IITConfig
        The settings that are in effect.

    Returns
    -------
    IITConfig
        If ``iit`` belongs to a preset, or to a copy of one, it is returned with
        the current value of ``relation_computation``. Any other ``IITConfig``
        is returned unchanged, even if its values equal those of a preset.
    """
    if not getattr(iit, _PRESET_MARK, False):
        return iit
    return replace(iit, **{name: getattr(current, name) for name in _STRATEGY_FIELDS})


def use(formalism: Any) -> AbstractContextManager[Any]:
    """Return a context manager that applies the preset of a version of IIT.

    Parameters
    ----------
    formalism : str, mapping or None
        The version, as for :func:`canonical`. ``None`` changes nothing.

    Returns
    -------
    contextlib.AbstractContextManager
        The context manager.

    Raises
    ------
    ValueError
        If ``formalism`` is not accepted by :func:`canonical`.
    """
    name = canonical(formalism)
    if name is None:
        return nullcontext()
    from pyphi.conf import config

    return config.override(**by_name[name])


__all__ = [
    "by_name",
    "canonical",
    "iit3",
    "iit4_2023",
    "iit4_2026",
    "use",
]
