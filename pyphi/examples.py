# examples.py
"""Example substrates, systems, TPMs and transitions.

These are the networks of the IIT papers and of PyPhi's documentation. The last word of a
function's name says what it returns: ``basic_substrate()`` returns a
:class:`~pyphi.substrate.Substrate`, ``basic_system()`` a :class:`~pyphi.system.System`
in a particular state, ``cond_depend_tpm()`` an array, and ``prevention_transition()`` a
:class:`~pyphi.actual.Transition`. A name with a year and a figure number, such as
``iit4_2023_fig6a_substrate``, refers to a figure of a paper, which the docstring cites.

:func:`catalog` returns a description of every registered example.

>>> from pyphi import examples
>>> examples.grid3_system().state
(0, 0, 0)

Notes
-----
Under the default formalism, IIT 4.0 (2026), a system whose next state is certain has
φₛ = 0. That is so for the deterministic logic gates of ``basic``, ``xor``, ``rule110``,
``rule154`` and most ``iit3_2014`` examples. For a φₛ above 0, start with ``grid3`` or
``iit4_2023_fig1a``.
"""

# pylint: disable=too-many-lines
# flake8: noqa

import difflib
import functools
import inspect
import string
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import actual
from .actual import Transition
from .conf import config
from .labels import UnitLabels
from .substrate import Substrate
from .substrate_generator import build_substrate, ising
from .system import System
from .utils import all_states

LABELS = string.ascii_uppercase

EXAMPLE_CATEGORIES = ("substrate", "system", "tpm", "transition")
"""The kinds of example. Each is the last word of its examples' function names."""

EXAMPLES = defaultdict(dict)
"""The registered examples, as ``EXAMPLES[category][name]``.

Each value is the function that builds the example: ``EXAMPLES["substrate"]["xor"]`` is
:func:`xor_substrate`. :func:`catalog` returns descriptions as well.

:meta hide-value:
"""


__all__ = [
    "EXAMPLES",
    "EXAMPLE_CATEGORIES",
    "ExampleInfo",
    "ac_2019_three_candidate_election_substrate",
    "actual_causation_substrate",
    "basic_noisy_selfloop_substrate",
    "basic_noisy_selfloop_system",
    "basic_state",
    "basic_substrate",
    "basic_system",
    "blackbox_substrate",
    "catalog",
    "cond_depend_tpm",
    "cond_independ_tpm",
    "differentiation_macro_tpm",
    "differentiation_micro_1_system",
    "differentiation_micro_tpm",
    "disjunction_conjunction_substrate",
    "example_info",
    "frog_substrate",
    "frog_transition",
    "gomez_p53_mdm2_substrate",
    "grid3_substrate",
    "grid3_system",
    "iit3_2014_fig10_substrate",
    "iit3_2014_fig14_substrate",
    "iit3_2014_fig16_substrate",
    "iit3_2014_fig1a_substrate",
    "iit3_2014_fig3a_substrate",
    "iit3_2014_fig3b_substrate",
    "iit3_2014_fig4_substrate",
    "iit3_2014_fig4_system",
    "iit3_2014_fig5a_substrate",
    "iit3_2014_fig5a_system",
    "iit3_2014_fig5b_substrate",
    "iit3_2014_fig5b_system",
    "iit3_2014_fig6_substrate",
    "iit3_2014_fig8_substrate",
    "iit3_2014_fig9_substrate",
    "iit4_2023_fig1a_substrate",
    "iit4_2023_fig1a_system",
    "iit4_2023_fig6a_substrate",
    "iit4_2023_fig6a_system",
    "iit4_2023_fig6b_substrate",
    "iit4_2023_fig6b_system",
    "iit4_2023_fig6c_substrate",
    "iit4_2023_fig6c_system",
    "iit4_2023_fig6d_substrate",
    "iit4_2023_fig6d_system",
    "iit4_2023_fig6e_substrate",
    "iit4_2023_fig6e_system",
    "iit4_2023_fig7_inactivated_substrate",
    "iit4_2023_fig7_inactivated_system",
    "iit4_2023_fig7_substrate",
    "iit4_2023_fig7_system",
    "macro_substrate",
    "macro_system",
    "marshall_2023_fig1_substrate",
    "marshall_2023_fig2_substrate",
    "marshall_2023_fig3_substrate",
    "marshall_2026_fig4_substrate",
    "mayner_2026_monad_substrate",
    "pqr_substrate",
    "pqr_system",
    "prevention_transition",
    "propagation_delay_substrate",
    "register_example",
    "residue_substrate",
    "residue_system",
    "resolve_example_name",
    "rule110_substrate",
    "rule110_system",
    "rule154_substrate",
    "rule154_system",
    "xor_substrate",
    "xor_system",
]


@dataclass(frozen=True, slots=True)
class ExampleInfo:
    """The name, description and builder function of one example.

    :func:`catalog` and :func:`example_info` return these.

    Attributes
    ----------
    name : str
        The name without the category, such as ``"basic"`` or ``"iit4_2023_fig1a"``.
    category : str
        ``"substrate"``, ``"system"``, ``"tpm"`` or ``"transition"``.
    factory : Callable[..., Any]
        The function that builds the example. It can be called without arguments.
    description : str
        The first paragraph of that function's docstring, on one line.
    has_system : bool
        Whether there is a system example of the same name.
    has_transition : bool
        Whether there is a transition example of the same name.
    """

    name: str
    category: str
    factory: Callable[..., Any]
    description: str
    has_system: bool = False
    has_transition: bool = False


def _summarize_docstring(func: Callable[..., Any]) -> str:
    """Extract a clean one-line summary from ``func``'s first docstring paragraph."""
    paragraph = inspect.cleandoc(func.__doc__ or "").split("\n\n")[0]
    return " ".join(paragraph.replace("``", "").split()) or "(no description)"


def _validate_category(category: str) -> None:
    """Raise ``ValueError`` if ``category`` is not in :data:`EXAMPLE_CATEGORIES`."""
    if category not in EXAMPLE_CATEGORIES:
        raise ValueError(
            f"category must be one of {EXAMPLE_CATEGORIES}, got {category!r}"
        )


def _build_example_info(
    name: str, category: str, func: Callable[..., Any]
) -> ExampleInfo:
    return ExampleInfo(
        name=name,
        category=category,
        factory=func,
        description=_summarize_docstring(func),
        has_system=name in EXAMPLES["system"],
        has_transition=name in EXAMPLES["transition"],
    )


def catalog(category: str = "substrate") -> dict[str, ExampleInfo]:
    """Return the registered examples of one category, sorted by name.

    Parameters
    ----------
    category : str
        ``"substrate"`` (default), ``"system"``, ``"tpm"`` or ``"transition"``.

    Returns
    -------
    dict[str, ExampleInfo]
        The :class:`ExampleInfo` of each example, by name.

    Raises
    ------
    ValueError
        If ``category`` is not one of these four.

    Examples
    --------
    >>> from pyphi import examples
    >>> list(examples.catalog("tpm"))
    ['cond_depend', 'cond_independ']
    """
    _validate_category(category)
    return {
        name: _build_example_info(name, category, func)
        for name, func in sorted(EXAMPLES[category].items())
    }


def _normalize_legacy_name(name: str) -> str:
    """Map PyPhi 1.x / release-candidate names to current module attribute names."""
    candidate = name
    for old, new in (("_network", "_substrate"), ("_subsystem", "_system")):
        if candidate.endswith(old):
            candidate = candidate.removesuffix(old) + new
    return _RENAMED.get(candidate, candidate)


def resolve_example_name(name: str, category: str = "substrate") -> str | None:
    """Return the current name of an example, given any of its names.

    Parameters
    ----------
    name : str
        The example's name (``"basic"``), its function's name (``"basic_substrate"``) or
        a name from an earlier version of PyPhi (``"fig4"``, ``"basic_network"``,
        ``"frog_example"``).
    category : str
        ``"substrate"`` (default), ``"system"``, ``"tpm"`` or ``"transition"``.

    Returns
    -------
    str or None
        The example's name in ``EXAMPLES[category]``, or None if the category has no such
        example.

    Raises
    ------
    ValueError
        If ``category`` is not one of these four.
    """
    _validate_category(category)
    if not isinstance(name, str):
        return None
    if name in EXAMPLES[category]:
        return name
    candidate = _normalize_legacy_name(name)
    for suffix in ("_substrate", "_system", "_tpm", "_transition"):
        candidate = candidate.removesuffix(suffix)
    if candidate in EXAMPLES[category]:
        return candidate
    return None


def example_info(name: str, category: str = "substrate") -> ExampleInfo:
    """Return the description and builder function of one example.

    Parameters
    ----------
    name : str
        The example's current name without its category, such as ``"basic"``.
        :func:`resolve_example_name` finds it from an older name or a function name.
    category : str
        ``"substrate"`` (default), ``"system"``, ``"tpm"`` or ``"transition"``.

    Returns
    -------
    ExampleInfo

    Raises
    ------
    KeyError
        If the category has no example of that name. The message gives the current name
        of a renamed example, or names that are spelled similarly.
    ValueError
        If ``category`` is not one of these four.
    """
    _validate_category(category)
    func = EXAMPLES[category].get(name) if isinstance(name, str) else None
    if func is not None:
        return _build_example_info(name, category, func)
    known = sorted(EXAMPLES[category])
    message = f"Unknown {category} example {name!r}."
    resolved = resolve_example_name(name, category) if isinstance(name, str) else None
    if resolved is not None:
        message += f" Known as {resolved!r}."
    else:
        close = difflib.get_close_matches(str(name), known, n=3)
        if close:
            message += f" Did you mean {' or '.join(map(repr, close))}?"
    raise KeyError(f"{message} Available: {', '.join(known)}.")


def register_example(func):
    """Add an example function to ``EXAMPLES`` (use as a decorator).

    The last word of the function's name is its category and the rest is its name, so
    ``xor_substrate`` becomes ``EXAMPLES["substrate"]["xor"]``.

    Parameters
    ----------
    func : Callable[..., Any]
        A function that can be called without arguments and returns an object of its
        category. The first paragraph of its docstring is the example's description.

    Returns
    -------
    Callable[..., Any]
        ``func`` itself.

    Raises
    ------
    ValueError
        If the name does not end in one of :data:`EXAMPLE_CATEGORIES`.
    """
    *name_parts, category = func.__name__.split("_")
    if category not in EXAMPLE_CATEGORIES:
        raise ValueError(
            f"example function {func.__name__!r} must end in one of "
            f"{EXAMPLE_CATEGORIES}, got {category!r}"
        )
    EXAMPLES[category]["_".join(name_parts)] = func
    return func


@register_example
def grid3_substrate():
    """Three probabilistic units in a row, each connected to itself and its neighbors.
    The network is small enough to list all of its distinctions and relations, and its φₛ
    is above 0 in state (0, 0, 0).

    B is in the middle, between A and C. A unit is ON next with probability σ(Σᵢ wᵢxᵢ),
    where σ is the logistic function, xᵢ is +1 if input i is ON and −1 if it is OFF, and
    wᵢ is 2.5 for the unit itself and 0.5 for a neighbor.
    """
    # Grid
    # fmt: off
    tpm = np.array([
       [[[0.04742587, 0.02931223, 0.04742587],
         [0.04742587, 0.07585818, 0.88079708]],

        [[0.11920292, 0.81757448, 0.11920292],
         [0.11920292, 0.92414182, 0.95257413]]],


       [[[0.88079708, 0.07585818, 0.04742587],
         [0.88079708, 0.18242552, 0.88079708]],

        [[0.95257413, 0.92414182, 0.11920292],
         [0.95257413, 0.97068777, 0.95257413]]]
    ])
    cm = np.array([
        [1, 1, 0],
        [1, 1, 1],
        [0, 1, 1],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=["A", "B", "C"])


@register_example
def grid3_system():
    """The three units of ``grid3_substrate`` as a system, all OFF."""
    return System(grid3_substrate(), state=(0, 0, 0), subset=(0, 1, 2))


@register_example
def basic_substrate(cm: np.ndarray | bool = False):
    """Three deterministic logic gates, each reading one or both of the others.
    A small example for trying things out: A is the OR of B and C, B copies C, and C is
    the XOR of A and B.

    Diagram::

                +~~~~~~~~+
          +~~~~>|   A    |<~~~~+
          |     |  (OR)  +~~~+ |
          |     +~~~~~~~~+   | |
          |                  | |
          |                  v |
        +~+~~~~~~+       +~~~~~+~+
        |   B    |<~~~~~~+   C   |
        | (COPY) +~~~~~~>| (XOR) |
        +~~~~~~~~+       +~~~~~~~+

    Parameters
    ----------
    cm : np.ndarray or bool or None, optional
        The connectivity matrix. False, the default, gives the connections of the
        diagram. None connects every unit to every unit, itself included. An array must
        contain at least the connections that the gates use.

    Raises
    ------
    ValueError
        If ``cm`` leaves out a connection that a gate uses.

    Notes
    -----
    The usual state is (1, 0, 0). The three units then have φₛ = 0.415 under IIT 4.0
    (2023) and φₛ = 0 under the default formalism, IIT 4.0 (2026), because the gates are
    deterministic.
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 0],
    ])
    if cm is False:
        cm = np.array([
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 0],
        ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


def basic_state():
    """The state in which ``basic_system`` is built: A ON, B and C OFF."""
    return (1, 0, 0)


@register_example
def basic_system():
    """The three units of ``basic_substrate`` as a system, in state (1, 0, 0)."""
    net = basic_substrate()
    state = basic_state()
    return System(net, state)


# The basic example under a second name. Each alias is the function it
# names, so it has that function's docstring and returns the same object.
pqr_substrate = basic_substrate
pqr_system = basic_system


@register_example
def basic_noisy_selfloop_substrate():
    """A noisy variant of ``basic_substrate`` in which every unit also reads itself.

    A is the OR of A, B and C, B is the OR of B and C, and C is ON when an odd number of
    A, B and C are ON. Every input to a gate is flipped with probability 0.1,
    independently of the others. The units have the default labels, ``u0`` for A, ``u1``
    for B and ``u2`` for C.

    Diagram::

                   +~~+
                   |  v
                +~~~~~~~~+
          +~~~~>|   A    |<~~~~+
          |     |  (OR)  +~~~+ |
          |     +~~~~~~~~+   | |
          |                  | |
          |                  v |
        +~+~~~~~~+       +~~~~~+~+
        |   B    |<~~~~~~+   C   |
      +>|  (OR)  +~~~~~~>| (XOR) |<+
      | +~~~~~~~~+       +~~~~~~~+ |
      |   |                    |   |
      +~~~+                    +~~~+
    """
    # fmt: off
    tpm = np.array([
        [0.271, 0.19, 0.244],
        [0.919, 0.19, 0.756],
        [0.919, 0.91, 0.756],
        [0.991, 0.91, 0.244],
        [0.919, 0.91, 0.756],
        [0.991, 0.91, 0.244],
        [0.991, 0.99, 0.244],
        [0.999, 0.99, 0.756],
    ])
    cm = np.array([
        [1, 0, 1],
        [1, 1, 1],
        [1, 1, 1],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm)


@register_example
def basic_noisy_selfloop_system():
    """The three units of ``basic_noisy_selfloop_substrate``, in state (1, 0, 0)."""
    net = basic_noisy_selfloop_substrate()
    state = basic_state()
    return System(net, state)


@register_example
@config.override(validate_connectivity=False)
def residue_substrate():
    """Two AND gates that share an input: A = AND(C, D) and B = AND(D, E).
    It shows how a pair of units can have an irreducible cause of its own when its
    members have an input in common.

    Compare the causes of A, B and AB with :meth:`~pyphi.system.System.cause_mip`. No
    unit has both inputs and outputs, so the network has no distinctions.

    Diagram::

                +~~~~~~~+         +~~~~~~~+
                |   A   |         |   B   |
            +~~>| (AND) |         | (AND) |<~~+
            |   +~~~~~~~+         +~~~~~~~+   |
            |        ^               ^        |
            |        |               |        |
            |        +~~~~~+   +~~~~~+        |
            |              |   |              |
        +~~~+~~~+        +~+~~~+~+        +~~~+~~~+
        |   C   |        |   D   |        |   E   |
        |       |        |       |        |       |
        +~~~~~~~+        +~~~~~~~+        +~~~~~~~+

    Notes
    -----
    In the TPM, C, D and E copy their own states, but the connectivity matrix gives them
    no inputs. PyPhi averages over inputs that the connectivity matrix leaves out, so C,
    D and E are each ON with probability 0.5 in every effect repertoire.
    """
    tpm = np.array([[int(s) for s in bin(x)[2:].zfill(5)[::-1]] for x in range(32)])
    tpm[np.where(np.sum(tpm[0:, 2:4], 1) == 2), 0] = 1
    tpm[np.where(np.sum(tpm[0:, 3:5], 1) == 2), 1] = 1
    tpm[np.where(np.sum(tpm[0:, 2:4], 1) < 2), 0] = 0
    tpm[np.where(np.sum(tpm[0:, 3:5], 1) < 2), 1] = 0

    cm = np.zeros((5, 5))
    cm[2:4, 0] = 1
    cm[3:, 1] = 1

    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def residue_system():
    """The five units of ``residue_substrate`` as a system, all OFF."""
    net = residue_substrate()
    state = (0, 0, 0, 0, 0)
    return System(net, state)


@register_example
def xor_substrate():
    """Three XOR gates, each reading the other two.
    In state (0, 0, 0) no single unit specifies a distinction, but every pair of units
    does: an example of high-order mechanisms without first-order ones.

    Diagram::

        +~~~~~~~+       +~~~~~~~+
        |   A   +<~~~~~~+   B   |
        | (XOR) +~~~~~~>| (XOR) |
        +~+~~~~~+       +~~~~~+~+
          | ^               ^ |
          | |   +~~~~~~~+   | |
          | +~~~+   C   +~~~+ |
          +~~~~>| (XOR) +<~~~~+
                +~~~~~~~+
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0],
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [0, 0, 0],
    ])
    cm = np.array([
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def xor_system():
    """The three units of ``xor_substrate`` as a system, all OFF."""
    net = xor_substrate()
    state = (0, 0, 0)
    return System(net, state)


@register_example
def cond_depend_tpm():
    """The TPM of two units that are not conditionally independent.
    PyPhi rejects it, so it serves to demonstrate that requirement. ``cond_independ_tpm``
    gives the same dynamics in a form that PyPhi accepts.

    When A and B are in the same state, both keep it. When they differ, both keep their
    states with probability 0.5, and otherwise both flip. The next state of A then
    determines that of B, even though the current state of both is given.
    :class:`~pyphi.substrate.Substrate` raises
    :class:`~pyphi.exceptions.ConditionallyDependentError` for this TPM.

    Returns
    -------
    np.ndarray
        The state-by-state TPM, of shape ``(4, 4)``.
    """
    # fmt: off
    tpm = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    # fmt: on
    return tpm


@register_example
def cond_independ_tpm():
    """A conditionally independent version of ``cond_depend_tpm``, with a third unit.
    The extra unit C is the common cause that is missing from the two-unit TPM.

    When A and B are in the same state, both keep it. When they differ, both flip if C is
    ON, and both keep their states if C is OFF. C is ON with probability 0.5 whatever the
    current state. Averaged over C, the transitions of A and B are those of
    :func:`cond_depend_tpm`.

    Returns
    -------
    np.ndarray
        The state-by-state TPM, of shape ``(8, 8)``.
    """
    # fmt: off
    tpm = np.array([
        [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5],
        [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0],
        [0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5],
    ])
    # fmt: on
    return tpm


@register_example
def propagation_delay_substrate():
    """The OR-AND-XOR network of the IIT 3.0 paper with a COPY gate on each connection.
    Every signal takes one step longer than in ``iit3_2014_fig4_substrate``, so one step
    of that network takes two steps here.

    Diagram::

                                   +----------+
                +------------------+ C (COPY) +<----------------+
                v                  +----------+                 |
        +-------+-+                                           +-+-------+
        |         |                +----------+               |         |
        | A (OR)  +--------------->+ B (COPY) +-------------->+ D (XOR) |
        |         |                +----------+               |         |
        +-+-----+-+                                           +-+-----+-+
          |     ^                                               ^     |
          |     |                                               |     |
          |     |   +----------+                 +----------+   |     |
          |     +---+ H (COPY) +<----+     +---->+ F (COPY) +---+     |
          |         +----------+     |     |     +----------+         |
          |                          |     |                          |
          |                        +-+-----+-+                        |
          |         +----------+   |         |   +----------+         |
          +-------->+ I (COPY) +-->| G (AND) |<--+ E (COPY) +<--------+
                    +----------+   |         |   +----------+
                                   +---------+

    Notes
    -----
    In the original network, the state with only XOR ON is followed by the paper's state,
    with only OR ON. The same transition here is ``(0, 0, 0, 1, 0, 0, 0, 0, 0)``,
    ``(0, 0, 1, 0, 1, 0, 0, 0, 0)``, ``(1, 0, 0, 0, 0, 0, 0, 0, 0)``.
    """
    num_units = 9
    num_states = 2**num_units

    tpm = np.zeros((num_states, num_units))

    for previous_state_index, previous in enumerate(all_states(num_units)):
        current_state = [0 for i in range(num_units)]
        if previous[2] == 1 or previous[7] == 1:
            current_state[0] = 1
        if previous[0] == 1:
            current_state[1] = 1
            current_state[8] = 1
        if previous[3] == 1:
            current_state[2] = 1
            current_state[4] = 1
        if (previous[1] == 1) ^ (previous[5] == 1):
            current_state[3] = 1
        if previous[4] == 1 and previous[8] == 1:
            current_state[6] = 1
        if previous[6] == 1:
            current_state[5] = 1
            current_state[7] = 1
        tpm[previous_state_index, :] = current_state

    # fmt: off
    cm = np.array([
        [0, 1, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0],
    ])
    # fmt: on

    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def macro_substrate():
    """Four units in two pairs, {A, B} and {C, D}, that drive each other. The units of a
    pair are certain to be ON next if both units of the other pair are ON. Otherwise each
    is ON with probability 0.3.

    Notes
    -----
    Group A with B and C with D, so that a macro unit is ON when both of its units are
    ON; :class:`~pyphi.macro.MacroSystem` builds that system. Under IIT 4.0 (2023) its φₛ
    is higher than that of the four units in every state. Under IIT 4.0 (2026) it is
    higher in the states in which exactly one of the two macro units is ON, and in the
    others both systems have φₛ = 0.

    The pairs are not valid macro units in IIT 4.0, which requires the units inside a
    macro unit to form an integrated whole (Marshall et al. 2026). A and B do not read
    each other, so φₛ of {A, B} is 0, and a search across grains with
    :func:`pyphi.macro.complexes` leaves this grouping out.
    """
    # fmt: off
    tpm = np.array([
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 1.0, 1.0],
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 1.0, 1.0],
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 0.3, 0.3],
        [0.3, 0.3, 1.0, 1.0],
        [1.0, 1.0, 0.3, 0.3],
        [1.0, 1.0, 0.3, 0.3],
        [1.0, 1.0, 0.3, 0.3],
        [1.0, 1.0, 1.0, 1.0],
    ])
    # fmt: on
    return Substrate(tpm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def macro_system():
    """The four units of ``macro_substrate`` as a system, all OFF."""
    net = macro_substrate()
    state = (0, 0, 0, 0)
    return System(net, state)


@register_example
def blackbox_substrate():
    """Two AND gates, C and F, that reach each other through pairs of COPY gates.
    Treated as two macro units, {A, B, C} with output C and {D, E, F} with output F, they
    copy each other every two time steps: an example of black-boxing.

    Diagram::

                                +----------+
          +-------------------->+ A (COPY) + <---------------+
          |                     +----------+                 |
          |                 +----------+                     |
          |     +-----------+ B (COPY) + <-------------+     |
          v     v           +----------+               |     |
        +-+-----+-+                                  +-+-----+-+
        |         |                                  |         |
        | C (AND) |                                  | F (AND) |
        |         |                                  |         |
        +-+-----+-+                                  +-+-----+-+
          |     |                                      ^     ^
          |     |           +----------+               |     |
          |     +---------> + D (COPY) +---------------+     |
          |                 +----------+                     |
          |                     +----------+                 |
          +-------------------> + E (COPY) +-----------------+
                                +----------+

    Notes
    -----
    The two groups are not valid macro units in IIT 4.0, which requires the units inside
    a macro unit to form an integrated whole (Marshall et al. 2026). Within each group,
    all connections run toward the output, so its φₛ is 0, and a search across grains
    with :func:`pyphi.macro.complexes` leaves this grouping out.
    """
    num_units = 6
    num_states = 2**num_units
    tpm = np.zeros((num_states, num_units))

    for index, previous_state in enumerate(all_states(num_units)):
        current_state = [0 for i in range(num_units)]
        if previous_state[5] == 1:
            current_state[0] = 1
            current_state[1] = 1
        if previous_state[0] == 1 and previous_state[1]:
            current_state[2] = 1
        if previous_state[2] == 1:
            current_state[3] = 1
            current_state[4] = 1
        if previous_state[3] == 1 and previous_state[4] == 1:
            current_state[5] = 1
        tpm[index, :] = current_state

    # fmt: off
    cm = np.array([
        [0, 0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0, 0],
    ])
    # fmt: on

    return Substrate(tpm, cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def rule110_substrate():
    """A ring of three units that follow Rule 110, an elementary cellular automaton.

    A unit's next state depends on the preceding unit, itself and the following unit, in
    that order. It is OFF after 000, 100 and 111, and ON after the other five patterns.
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1],
        [0, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
        [0, 0, 0]
    ])
    # fmt: on
    return Substrate(tpm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def rule110_system():
    """The three units of ``rule110_substrate`` as a system, all OFF."""
    return System(rule110_substrate(), (0, 0, 0), subset=(0, 1, 2))


@register_example
def rule154_substrate():
    """A ring of five units that follow Rule 154, an elementary cellular automaton.

    A unit's next state depends on the preceding unit, itself and the following unit, in
    that order. It is ON after 001, 011, 100 and 111, and OFF after the other four
    patterns.
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1],
        [1, 0, 1, 0, 0],
        [1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 1, 1],
        [1, 1, 0, 1, 0],
        [1, 1, 0, 1, 1],
        [0, 0, 1, 0, 1],
        [0, 1, 1, 0, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 0],
        [0, 1, 1, 0, 1],
        [0, 0, 1, 0, 0],
        [1, 1, 1, 0, 1],
        [1, 1, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [0, 1, 0, 1, 1],
        [0, 0, 1, 1, 0],
        [1, 0, 1, 1, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1],
        [1, 0, 1, 1, 0],
        [0, 1, 1, 1, 1],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 1, 1],
        [1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1],
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
    ])
    cm = np.array([
        [1, 1, 0, 0, 1],
        [1, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1],
        [1, 0, 0, 1, 1],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def rule154_system():
    """The five units of ``rule154_substrate`` as a system, all OFF."""
    return System(rule154_substrate(), (0,) * 5)


@register_example
def iit3_2014_fig1a_substrate():
    """The six-unit network that introduces IIT 3.0 (Oizumi et al. 2014, Figs 1A and 14).
    Its logic gates A, B and C form a complex; D, E and F are background units.

    A = OR(B, C, D), B = AND(A, C), C = XOR(A, B) and E = COPY(B). D and F have no inputs
    and are always OFF next. In the figure, A and E are ON and the other units are OFF:
    state (1, 0, 0, 0, 1, 0).
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0],
    ])
    cm = np.array([
        [0, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def iit3_2014_fig3a_substrate():
    """A unit whose inputs are too noisy to affect it (Oizumi et al. 2014, Fig 3A).
    Its state says nothing about its causes: it could have followed from any state of its
    inputs with equal probability. Compare ``iit3_2014_fig3b_substrate``.

    A has inputs from B, C and D, but is ON next with probability 0.5 whatever their
    state. B, C and D have no inputs and are always OFF next.
    """
    # fmt: off
    tpm = np.array([
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
        [0.5, 0, 0, 0],
    ])
    cm = np.array([
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def iit3_2014_fig3b_substrate():
    """An AND gate with three reliable inputs (Oizumi et al. 2014, Fig 3B).
    When it is ON, only one state of its inputs could have caused it. Compare
    ``iit3_2014_fig3a_substrate``, in which the inputs are noise.

    A = AND(B, C, D). B, C and D have no inputs and are always OFF next.
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ])
    cm = np.array([
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def iit3_2014_fig4_substrate():
    """The OR-AND-XOR network worked through in the IIT 3.0 paper (Oizumi et al. 2014).
    Figures 4, 6, 8, 9 and 10 use it to demonstrate the steps of the analysis.

    A = OR(B, C), B = AND(A, C) and C = XOR(A, B). The figures show state (1, 0, 0), in
    which the network has Φ = 1.92 under IIT 3.0 (Fig 12).

    Diagram::

                +~~~~~~~+
          +~~~~>|   A   |<~~~~+
          | +~~~+ (OR)  +~~~+ |
          | |   +~~~~~~~+   | |
          | |               | |
          | v               v |
        +~+~~~~~+       +~~~~~+~+
        |   B   |<~~~~~~+   C   |
        | (AND) +~~~~~~>| (XOR) |
        +~~~~~~~+       +~~~~~~~+
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 0, 0],
        [1, 0, 0],
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
    ])
    cm = np.array([
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def iit3_2014_fig4_system():
    """The three units of ``iit3_2014_fig4_substrate`` in state (1, 0, 1).

    The paper's figures use the state (1, 0, 0), which is
    ``System(iit3_2014_fig4_substrate(), (1, 0, 0))``.
    """
    return System(iit3_2014_fig4_substrate(), state=(1, 0, 1), subset=(0, 1, 2))


@register_example
def iit3_2014_fig5a_substrate():
    """A network whose unit A has inputs but no outputs (Oizumi et al. 2014, Fig 5A).
    A has causes but no effects within the system, so it specifies no concept.

    A = AND(B, C), and B and C copy each other.

    Diagram::

                 +~~~~~~~+
           +~~~~>|   A   |<~~~~+
           |     | (AND) |     |
           |     +~~~~~~~+     |
           |                   |
        +~~+~~~~~+       +~~~~~+~~+
        |    B   |<~~~~~~+   C    |
        | (COPY) +~~~~~~>| (COPY) |
        +~~~~~~~~+       +~~~~~~~~+
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 1, 1],
        [1, 1, 1],
    ])
    cm = np.array([
        [0, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def iit3_2014_fig5a_system():
    """The three units of ``iit3_2014_fig5a_substrate``, all OFF.

    The figure shows only A ON. The network cannot reach that state, because A turns ON
    only when B and C were both ON, and then both of them stay ON.
    """
    return System(iit3_2014_fig5a_substrate(), state=(0, 0, 0), subset=(0, 1, 2))


@register_example
def iit3_2014_fig5b_substrate():
    """A network whose unit A has outputs but no inputs (Oizumi et al. 2014, Fig 5B).
    A has effects but no causes within the system, so it specifies no concept.

    A is always ON next, B = AND(A, C) and C = OR(A, B).

    Diagram::

                 +~~~~~~~+
            +~~~~+   A   +~~~~+
            |    |       |    |
            |    +~~~~~~~+    |
            v                 v
        +~~~~~~~~+       +~~~~~~~~+
        |    B   |<~~~~~~+   C    |
        | (AND)  +~~~~~~>|  (OR)  |
        +~~~~~~~~+       +~~~~~~~~+
    """
    # fmt: off
    tpm = np.array([
        [1, 0, 0],
        [1, 0, 1],
        [1, 0, 1],
        [1, 0, 1],
        [1, 0, 0],
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ])
    cm = np.array([
        [0, 1, 1],
        [0, 0, 1],
        [0, 1, 0],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def iit3_2014_fig5b_system():
    """The three units of ``iit3_2014_fig5b_substrate`` in state (1, 0, 1).

    The figure shows only A ON, which is the state (1, 0, 0).
    """
    return System(iit3_2014_fig5b_substrate(), state=(1, 0, 1), subset=(0, 1, 2))


# The substrates in figures 4, 6, 8, 9 and 10 are the same.
iit3_2014_fig6_substrate = iit3_2014_fig4_substrate
iit3_2014_fig8_substrate = iit3_2014_fig4_substrate
iit3_2014_fig9_substrate = iit3_2014_fig4_substrate
iit3_2014_fig10_substrate = iit3_2014_fig4_substrate

# The substrate in Figure 14 is the same as that in Figure 1A.
iit3_2014_fig14_substrate = iit3_2014_fig1a_substrate


@register_example
def iit3_2014_fig16_substrate():
    """Seven units that divide into several complexes (Oizumi et al. 2014, Fig 16).
    In the paper {A, B, C} is the major complex, and {D, E} and {F, G} are minor ones.

    A = OR(B, C), B = AND(A, C, D), C = XOR(A, B), D = OR(D, E), E = OR(A, D, E),
    F = OR(F, G) and G = AND(F, G). The figure shows A, D, E and F ON: state
    (1, 0, 0, 1, 1, 1, 0). It also has units H to L, which belong to no complex and are
    left out here.
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 1, 0, 0],
        [1, 0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 0],
        [1, 0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 0, 0],
        [1, 1, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 0, 0],
        [1, 1, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 1, 0],
        [1, 0, 0, 0, 1, 1, 0],
        [1, 0, 0, 0, 0, 1, 0],
        [1, 0, 1, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 1, 0],
        [1, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 1, 0],
        [1, 0, 0, 0, 1, 1, 0],
        [1, 0, 0, 0, 0, 1, 0],
        [1, 0, 1, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 1, 0],
        [1, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1],
        [0, 0, 1, 0, 1, 1, 1],
        [1, 0, 1, 0, 0, 1, 1],
        [1, 0, 0, 0, 1, 1, 1],
        [1, 0, 0, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 1, 1],
        [1, 0, 1, 0, 0, 1, 1],
        [1, 0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 1, 1, 1],
        [1, 0, 0, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1],
        [1, 1, 0, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 1, 1, 1],
        [1, 0, 0, 1, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 1, 1, 1],
        [1, 0, 0, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1],
        [1, 1, 0, 1, 1, 1, 1],
    ])
    cm = np.array([
        [0, 1, 1, 0, 1, 0, 0],
        [1, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0],
        [0, 1, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1, 1],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm, unit_labels=LABELS[: tpm.shape[1]])


# Actual Causation
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@register_example
def actual_causation_substrate():
    """An OR gate and an AND gate, each of which reads both gates.

    The paper on actual causation explains the analysis with this network (Albantakis et
    al. 2019, Figs 1 and 6). In the transition that it analyzes, the state (1, 0), with
    the OR gate ON, is followed by the same state. To find what caused what in it, build a
    :class:`~pyphi.actual.Transition` and pass it to :func:`pyphi.actual.account`.
    """
    # fmt: off
    tpm = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ])
    cm = np.array([
        [1, 1],
        [1, 1],
    ])
    # fmt: on
    return Substrate(tpm, cm, unit_labels=("OR", "AND"))


@register_example
def disjunction_conjunction_substrate():
    """A gate D = (A AND B) OR C, from Albantakis et al. (2019), Fig 9.
    The question in the paper is whether A is a cause of D when A and C are ON and B is
    OFF.

    A, B and C have no inputs and are always OFF next.
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
    ])
    cm = np.array([
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
    ])
    # fmt: on
    return Substrate(tpm, cm, unit_labels=LABELS[: tpm.shape[1]])


@register_example
def gomez_p53_mdm2_substrate():
    """The p53-Mdm2 regulatory network, in which one unit has three states.
    An example of an analysis with units that are not binary, from Gomez et al. (2021),
    Fig 3A.

    The units are, in order, the tumor suppressor p53 (``P``, with activity levels 0, 1
    and 2) and the cytoplasmic and nuclear forms of the protein Mdm2 (``Mc`` and ``Mn``,
    each 0 or 1). Their next states are, from Table 3 of the paper::

        P'  = 2  if Mn == 0 else 0
        Mc' = 1  if P == 2  else 0
        Mn' = 0  if (Mc == 0 and P >= 1) else 1

    So nuclear Mdm2 suppresses p53, and much p53 raises cytoplasmic Mdm2. The paper
    analyzes the fixed point ``(P, Mc, Mn) = (0, 0, 1)``.

    References
    ----------
    Gomez JD, Mayner WGP, Beheler-Amass M, Tononi G, Albantakis L. Computing integrated
    information (Φ) in discrete dynamical systems with multi-valued elements. Entropy
    23(1), 6.
    """
    alphabet = (3, 2, 2)  # P ternary; Mc, Mn binary
    update = (
        lambda p, mc, mn: 2 if mn == 0 else 0,
        lambda p, mc, mn: 1 if p == 2 else 0,
        lambda p, mc, mn: 0 if (mc == 0 and p >= 1) else 1,
    )
    marginals = []
    for i, k in enumerate(alphabet):
        factor = np.zeros((*alphabet, k))
        for state in np.ndindex(*alphabet):
            factor[(*state, update[i](*state))] = 1.0
        marginals.append(factor)
    return Substrate(
        marginals=marginals,
        state_space=((0, 1, 2), (0, 1), (0, 1)),
        unit_labels=("P", "Mc", "Mn"),
    )


@register_example
def prevention_transition():
    """A transition in which one unit prevents another from having an effect.
    It is the prevention example of actual causation (Albantakis et al. 2019, Fig 7D).

    Units A and B are the possible causes and F the possible effect. F turns OFF only if
    A is ON and B is OFF. All three are ON before and after, so B is the cause of F being
    ON, and A has no effect. In the story told of this example, A is an assassin who
    poisons the king's tea, B a bodyguard who adds an antidote, and F the king's
    survival. A and B are each ON next with probability 0.5 whatever the state.
    """
    # fmt: off
    tpm = np.array([
        [0.5, 0.5, 1],
        [0.5, 0.5, 0],
        [0.5, 0.5, 1],
        [0.5, 0.5, 1],
        [0.5, 0.5, 1],
        [0.5, 0.5, 0],
        [0.5, 0.5, 1],
        [0.5, 0.5, 1],
    ])
    cm = np.array([
        [0, 0, 1],
        [0, 0, 1],
        [0, 0, 0],
    ])
    # fmt: on
    substrate = Substrate(tpm, cm, unit_labels=["A", "B", "F"])
    x_state = (1, 1, 1)
    y_state = (1, 1, 1)

    return Transition(substrate, x_state, y_state, (0, 1), (2,))


# The frogs of Grasso, Albantakis, Lang & Tononi (2021), "Causal reductionism and
# causal structures" (Nat. Neurosci. 24, 1348-1355). F3 has a neuron that detects
# super-bugs. In F2 a pair of neurons does, which an account of single neurons
# misses. In F1 nothing does. See
# papers/2021__grasso-et-al__causal-reductionism.pdf and
# docs/tutorials/causal-reductionism.md.

# fmt: off
_FROG_SPECIES = {
    # F3: three sensors, three central neurons (CC detects super-bugs), two motors.
    "F3": {
        "unit_labels": ("SL", "SC", "SR", "CL", "CC", "CR", "ML", "MR"),
        "weights": [
            [0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0],  # SL
            [0.0, 0.0, 0.0, 0.5, 0.9, 0.5, 0.0, 0.0],  # SC
            [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0],  # SR
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0],  # CL
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.2],  # CC
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8],  # CR
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # ML
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # MR
        ],
        "before_state": (1, 0, 1, 1, 1, 1, 1, 1),
        "after_state": (1, 0, 1, 1, 1, 1, 1, 1),
        "cause_units": (0, 1, 2, 3, 4, 5),
        "effect_units": (3, 4, 5, 6, 7),
    },
    # F2: no CC. CL and CR detect super-bugs together (seven units).
    "F2": {
        "unit_labels": ("SL", "SC", "SR", "CL", "CR", "ML", "MR"),
        "weights": [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # SL
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0],  # SC
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # SR
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.2],  # CL
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.8],  # CR
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # ML
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # MR
        ],
        "before_state": (1, 0, 1, 1, 1, 1, 1),
        "after_state": (1, 0, 1, 1, 1, 1, 1),
        "cause_units": (0, 1, 2, 3, 4),
        "effect_units": (3, 4, 5, 6),
    },
    # F1: two unconnected "half-frogs" (left and right), each with two sensors, one
    # central neuron (CL / CR) and one motor (ML / MR) (eight units).
    "F1": {
        "unit_labels": ("S1", "S2", "S3", "S4", "CL", "CR", "ML", "MR"),
        "weights": [
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # S1
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0],  # S2
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],  # S3
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # S4
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # CL
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # CR
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # ML
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # MR
        ],
        "before_state": (1, 0, 0, 1, 1, 1, 1, 1),
        "after_state": (1, 0, 0, 1, 1, 1, 1, 1),
        "cause_units": (0, 1, 2, 3, 4, 5),
        "effect_units": (4, 5, 6, 7),
    },
}
# fmt: on


def _frog_net(weights, unit_labels, *, mu=1.0, si=0.3):
    """Build a frog substrate from a connection-weight matrix.

    Each unit turns ON in the next state with a probability given by a Gaussian
    (mean ``mu``, standard deviation ``si``) of its total weighted input, where
    ``weights[i][j]`` is the weight of the connection from unit ``i`` to unit
    ``j``.

    Parameters
    ----------
    weights : array_like
        Square connection-weight matrix in from-to order.
    unit_labels : sequence of str
        One label per unit.
    mu : float, optional
        Mean of the Gaussian activation function.
    si : float, optional
        Standard deviation of the Gaussian activation function.

    Returns
    -------
    Substrate
    """
    weights = np.asarray(weights, dtype=float)
    incoming = weights.T
    n = len(incoming)
    tpm = np.zeros((2**n, n))
    for index, state in enumerate(all_states(n)):
        activation = incoming @ np.asarray(state)  # total input to each unit
        tpm[index] = np.exp(-0.5 * (((activation - mu) / si) ** 2))
    cm = (weights != 0).astype(float)
    return Substrate(tpm, cm, unit_labels=list(unit_labels))


def _frog_spec(species):
    """Return the definition for a frog species, or raise on an unknown one."""
    try:
        return _FROG_SPECIES[species]
    except KeyError:
        raise ValueError(
            f"unknown frog species {species!r}; expected one of {sorted(_FROG_SPECIES)}"
        ) from None


@register_example
def frog_substrate(species="F3"):
    """The nervous system of a simulated frog, from Grasso et al. (2021).
    The paper compares frogs that are wired differently but react alike, to show that
    neurons together can have causes and effects that no single neuron has.

    The frogs jump left or right to catch a small bug on that side, and jump over a
    "super-bug", a predator that looks like a left and a right bug joined together.

    Parameters
    ----------
    species : str, optional
        Which wiring to build.

        - ``"F3"`` (default): three sensors (SL, SC, SR), three central neurons (CL, CC,
          CR) and two motor neurons (ML, MR). CC detects super-bugs.
        - ``"F2"``: the same without CC. CL and CR detect super-bugs together.
        - ``"F1"``: two unconnected "half-frogs" side by side. The left one has sensors
          S1 and S2, central neuron CL and motor neuron ML; the right one has S3, S4, CR
          and MR.

    Returns
    -------
    Substrate
        Each unit is ON next with probability exp(−½((x − 1)/0.3)²), where x is the sum
        of the weights of its ON inputs.

    Raises
    ------
    ValueError
        If ``species`` is not one of these.

    References
    ----------
    Grasso M, Albantakis L, Lang JP, Tononi G (2021). Causal reductionism and causal
    structures. Nature Neuroscience 24, 1348-1355.
    """
    spec = _frog_spec(species)
    return _frog_net(spec["weights"], spec["unit_labels"])


@register_example
def frog_transition(species="F3"):
    """The moment at which a simulated frog reacts to a super-bug (Grasso et al. 2021).
    Pass it to ``pyphi.actual.account`` to find what caused what.

    The left and right sensors are ON and those between them OFF, and all other neurons
    are ON, both before and after. The possible causes are the sensors and central
    neurons, and the possible effects are the central and motor neurons. See
    :func:`frog_substrate` for the frogs.

    Parameters
    ----------
    species : str, optional
        ``"F3"`` (default), ``"F2"`` or ``"F1"``.

    Returns
    -------
    Transition

    Raises
    ------
    ValueError
        If ``species`` is not one of these.

    Notes
    -----
    The paper's code uses the settings ``alpha_measure="WPMI"`` and
    ``mechanism_partition_scheme="WEDGE_TRIPARTITION"`` of
    ``config.formalism.actual_causation``, which are not the defaults. For these frogs,
    only the first one changes the account.
    """
    spec = _frog_spec(species)
    return actual.Transition(
        frog_substrate(species),
        spec["before_state"],
        spec["after_state"],
        spec["cause_units"],
        spec["effect_units"],
    )


def differentiation_micro_tpm(p, epsilon):
    """The TPM of two imperfect AND gates (Mayner, Marshall & Tononi 2026, Fig 4A).

    With :func:`differentiation_macro_tpm`, it shows how φₛ of two units compares with
    that of the one macro unit they form. A unit is ON next with probability ``p`` when
    both units are OFF, and with probability ``1 − p`` when both are ON. When exactly one
    is ON, it stays ON with probability ``p``, and the other turns ON with probability
    ``p + epsilon``.

    Parameters
    ----------
    p : float
        The probability that a unit is ON next when both units are OFF. The paper uses
        values between 0 and 0.5.
    epsilon : float
        The increase of that probability for a unit that is OFF while the other is ON.
        The paper uses 0.01. At 0, the three states other than (1, 1) have identical
        dynamics.

    Returns
    -------
    np.ndarray
        The state-by-unit TPM, of shape ``(4, 2)``: the probability that each unit is ON
        next, with one row for each current state in little-endian order: (0, 0), (1, 0),
        (0, 1), (1, 1). Entries above 1 are set to 1.
    """
    return np.minimum(
        1, np.array([[p, p], [p, p + epsilon], [p + epsilon, p], [1 - p, 1 - p]])
    )


def differentiation_macro_tpm(p, epsilon):
    r"""The TPM of the macro unit formed by the units of ``differentiation_micro_tpm``.

    The macro unit is ON when both units are ON, and OFF in the three other states
    (Mayner, Marshall & Tononi 2026, Fig 4B).

    Parameters
    ----------
    p : float
        As in :func:`differentiation_micro_tpm`.
    epsilon : float
        As in :func:`differentiation_micro_tpm`.

    Returns
    -------
    np.ndarray
        The state-by-unit TPM, of shape ``(2, 1)``: the probability that the macro unit
        is ON next when it is OFF (row 0) and when it is ON (row 1). Entries above 1 are
        set to 1.

    Notes
    -----
    Row 0 is the probability that both units are ON next, averaged with equal weights
    over the three states in which the macro unit is OFF:

    .. math::
        \frac{p \cdot p + p (p + ε) + (p + ε) p}{3} = p^2 + \frac{2 p ε}{3}.

    Row 1 is the probability that both units stay ON, :math:`(1 - p)^2`.
    """
    return np.minimum(1, np.array([[p * p + 2 * p * epsilon / 3], [(1 - p) * (1 - p)]]))


@register_example
def differentiation_micro_1_system():
    """Two noisy NAND gates, each of which reads both, in the state in which both are OFF.
    Each is ON next with probability 0.1 if both are ON now, and with probability 0.9 or
    0.91 otherwise.

    The TPM is ``differentiation_micro_tpm(0.9, 0.01)``. The units have the default
    labels, ``u0`` and ``u1``.
    """
    return System(
        substrate=Substrate(differentiation_micro_tpm(0.9, 0.01)),
        state=(0, 0),
        subset=(0, 1),
    )


# --------------------------------------------------------------------------- #
# Albantakis et al. 2023, PLoS Comput Biol 19(10): e1011465
# --------------------------------------------------------------------------- #
# The example architectures of Figures 1A, 6 and 7 are Ising networks: each
# unit's next state is a logistic (sigmoid) function of its weighted inputs in
# {-1, +1} with slope k = 4, realized by `ising.probability` at
# `temperature = 1 / k` (weights[i, j] is the weight of the edge from unit i to
# unit j). Figure 1A's weights are read from the figure; the Figure 6 and 7
# weight matrices, given only graphically in the paper, were supplied by the
# authors.


@register_example
def iit4_2023_fig1a_substrate():
    """The three-unit network that introduces IIT 4.0 (Albantakis et al. 2023, Fig 1A).
    A good first example: it is small and probabilistic, and Figures 1, 2 and 4 of the
    paper work through its complexes, distinctions and relations.

    Each unit is ON next with probability 1/(1 + exp(−4·Σᵢ wᵢxᵢ)), where xᵢ is +1 for an
    ON input and −1 for an OFF one (Eq. 60 with k = 4). The weights are::

        A→A = −0.2   A→B = +0.7   A→C = +0.2
        B→A = +0.7   B→B = −0.2   (no B→C)
        (no C→A)     C→B = −0.8   C→C = +0.2

    The paper's state is aBC, or (0, 1, 1). In that state the complexes are {A, B} and
    {C}. The candidate systems of Fig 1E have these values of φₛ:

    =========  ===============  ===============
    System     IIT 4.0 (2023)   IIT 4.0 (2026)
    =========  ===============  ===============
    {A}        0.0396           0.0389
    {A, B}     0.1719           0.0405
    {A, B, C}  0.1339           0.1339
    =========  ===============  ===============

    The 2023 values are those of the paper, which rounds them to two decimals.
    """
    # fmt: off
    weights = np.array([
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ])
    # fmt: on
    return build_substrate([ising.probability] * 3, weights, temperature=1 / 4)


@register_example
def iit4_2023_fig1a_system():
    """The three units of ``iit4_2023_fig1a_substrate`` in the paper's state, (0, 1, 1).

    This is the candidate system {A, B, C} of Albantakis et al. (2023), Fig 1E. For the
    complex {A, B}, use
    ``System(iit4_2023_fig1a_substrate(), (0, 1, 1), subset=(0, 1))``.
    """
    return System(
        iit4_2023_fig1a_substrate(),
        state=(0, 1, 1),
        subset=(0, 1, 2),
    )


@register_example
def iit4_2023_fig6a_substrate():
    """A bottleneck: five units that are connected only through a sixth, A.
    It shows how degeneracy, where many states can have the same effect, keeps complexes
    small (Albantakis et al. 2023, Fig 6A).

    A has strong connections (weight 0.9) to B, C, D, E and F, and each of those has a
    weaker one to A and a weak one to itself. In the paper's state, only A ON, the
    complexes are {A, B} and the single units C, D, E and F. See
    :func:`iit4_2023_fig1a_substrate` for how a unit responds to its inputs.
    """
    s = 0.1
    w = 1 - s  # strong fan connection (0.9)
    j = 0.22  # B -> A return connection
    back = (1 - j) / 4  # C-F -> A return connections (0.195)
    # fmt: off
    weights = np.array([
        [0, w, w, w, w, w],
        [j, s, 0, 0, 0, 0],
        [back, 0, s, 0, 0, 0],
        [back, 0, 0, s, 0, 0],
        [back, 0, 0, 0, s, 0],
        [back, 0, 0, 0, 0, s],
    ])
    # fmt: on
    return build_substrate([ising.probability] * 6, weights, temperature=1 / 4)


@register_example
def iit4_2023_fig6a_system():
    """The six units of ``iit4_2023_fig6a_substrate``, with only A ON as in the paper.

    The Φ-structures in the figure are those of the complexes {A, B} and {C}. Pass
    ``subset=`` to :class:`~pyphi.system.System` to build one of those.
    """
    return System(
        iit4_2023_fig6a_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig6b_substrate():
    """A modular network: three pairs of units with weak connections between the pairs.
    It shows how a network divides into complexes along its fault lines (Albantakis et
    al. 2023, Fig 6B).

    Within {A, B}, {C, D} and {E, F} the weights are 0.6 between the units and 0.2 from
    each unit to itself. The few connections between the pairs have weight 0.1. In the
    paper's state, only A ON, each pair is a complex. See
    :func:`iit4_2023_fig1a_substrate` for how a unit responds to its inputs.
    """
    s = 0.6  # within-module coupling
    m = 0.2  # self connection
    w = 0.1  # between-module coupling
    # fmt: off
    weights = np.array([
        [m, s, 0, w, 0, w],
        [s, m, 0, 0, 0, 0],
        [0, w, m, s, 0, w],
        [0, 0, s, m, 0, 0],
        [0, w, 0, w, m, s],
        [0, 0, 0, 0, s, m],
    ])
    # fmt: on
    return build_substrate([ising.probability] * 6, weights, temperature=1 / 4)


@register_example
def iit4_2023_fig6b_system():
    """The six units of ``iit4_2023_fig6b_substrate``, with only A ON as in the paper.

    The Φ-structures in the figure are those of the complexes {A, B}, {C, D} and {E, F}.
    Pass ``subset=`` to :class:`~pyphi.system.System` to build one of those.
    """
    return System(
        iit4_2023_fig6b_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig6c_substrate():
    """A directed cycle of six units, in which each unit copies the one before it.
    The whole cycle is a complex, but its Φ-structure is sparse: only single units
    specify distinctions (Albantakis et al. 2023, Fig 6C).

    Each connection has weight 1, so a unit takes the state of the one before it with
    probability 0.98. See :func:`iit4_2023_fig1a_substrate` for how a unit responds to
    its inputs. The paper's state is (1, 0, 0, 0, 0, 0).
    """
    # fmt: off
    weights = np.array([
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0],
    ])
    # fmt: on
    return build_substrate([ising.probability] * 6, weights, temperature=1 / 4)


@register_example
def iit4_2023_fig6c_system():
    """The six units of ``iit4_2023_fig6c_substrate``, with only A ON as in the paper."""
    return System(
        iit4_2023_fig6c_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig6d_substrate(k=4.0):
    """A densely connected network of six units that differ in their inputs.
    The whole network is a complex with a rich Φ-structure, of 27 distinctions and more
    than 1.5 million relations (Albantakis et al. 2023, Fig 6D).

    Each unit has one strong input (weight 0.7), two intermediate ones (0.12 and 0.09)
    and three weak ones (0.03), counting the one from itself. See
    :func:`iit4_2023_fig1a_substrate` for how a unit responds to its inputs. The paper's
    state is (1, 0, 0, 0, 0, 0).

    Parameters
    ----------
    k : float, optional
        How deterministic the units are: the slope of their logistic function. The
        default, 4, is that of the paper. Mayner, Marshall & Tononi (2026), Fig 3D-G,
        vary it.
    """
    s = 0.7  # strong connection
    d = (1 - s) / 10  # weak connection (0.03)
    m = 3 * d  # self connection (0.09)
    w = 4 * d  # intermediate connection (0.12)
    # fmt: off
    weights = np.array([
        [m, s, d, d, d, w],
        [d, d, w, m, d, s],
        [d, m, d, s, w, d],
        [w, d, m, d, s, d],
        [s, w, d, d, m, d],
        [d, d, s, w, d, m],
    ])
    # fmt: on
    return build_substrate([ising.probability] * 6, weights, temperature=1 / k)


@register_example
def iit4_2023_fig6d_system():
    """The six units of ``iit4_2023_fig6d_substrate``, with only A ON as in the paper."""
    return System(
        iit4_2023_fig6d_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig6e_substrate():
    """A variant of the Fig 6D network in which only part of the network is a complex.
    It shows exclusion: the whole network has φₛ above 0, but less than {A, B, E, F} has,
    so it is not a complex (Albantakis et al. 2023, Fig 6E).

    In the paper's state, only A ON, the complexes are {A, B, E, F} and {C, D}. The
    weights are those of ``iit4_2023_fig6d_substrate`` with 0.8 for the strong inputs,
    0.08 and 0.06 for the intermediate ones and 0.02 for the weak ones, and with some of
    the inputs to C, D and E changed. See :func:`iit4_2023_fig1a_substrate` for how a
    unit responds to its inputs.
    """
    s = 0.8  # strong connection
    d = (1 - s) / 10  # weak connection (0.02)
    m = 3 * d  # self connection (0.06)
    w = 4 * d  # intermediate connection (0.08)
    # fmt: off
    weights = np.array([
        [m, s, d,        d,        d,        w],
        [d, d, w,        m,        d,        s],
        [d, m, d + 0.2,  s - 0.2,  w,        d],
        [w, d, m + 0.2,  d + 0.2,  s - 0.4,  d],
        [s, w, d,        d,        m,        d],
        [d, d, s - 0.4,  w,        d + 0.4,  m],
    ])
    # fmt: on
    return build_substrate([ising.probability] * 6, weights, temperature=1 / 4)


@register_example
def iit4_2023_fig6e_system():
    """The six units of ``iit4_2023_fig6e_substrate``, with only A ON as in the paper.

    The Φ-structures in the figure are those of the complexes {A, B, E, F} and {C, D}.
    Pass ``subset=`` to :class:`~pyphi.system.System` to build one of those.
    """
    return System(
        iit4_2023_fig6e_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig7_substrate():
    """Five units with excitatory and inhibitory connections.
    It shows how the Φ-structure depends on the state of a single unit, E (Albantakis et
    al. 2023, Fig 7).

    The strongest connections (weight 0.8) form a loop, A→B→C→D→E→A. D→A has weight 0.4,
    and the other weights are 0.05 or −0.05. In Fig 7A, E is ON and the state is
    (1, 1, 0, 0, 1). In Fig 7B, E is OFF and the state is (1, 1, 0, 0, 0). All five units
    form the complex in both. Fig 7C is :func:`iit4_2023_fig7_inactivated_substrate`. See
    :func:`iit4_2023_fig1a_substrate` for how a unit responds to its inputs.
    """
    s = 0.8  # strong forward connection
    w = (1 - s) / 4  # weak connection (0.05)
    q = -w  # inhibitory connection (-0.05)
    m = 0.4  # perturbed A <- D connection
    # fmt: off
    weights = np.array([
        [w, s, w, w, q],
        [q, w, s, w, w],
        [w, q, w, s, w],
        [m, w, q, w, s],
        [s, w, w, q, w],
    ])
    # fmt: on
    return build_substrate([ising.probability] * 5, weights, temperature=1 / 4)


@register_example
def iit4_2023_fig7_system():
    """The five units of ``iit4_2023_fig7_substrate``, with A, B and E ON (Fig 7A).

    For Fig 7B, in which E is OFF, use
    ``System(iit4_2023_fig7_substrate(), (1, 1, 0, 0, 0))``.
    """
    return System(
        iit4_2023_fig7_substrate(), state=(1, 1, 0, 0, 1), subset=tuple(range(5))
    )


@register_example
def iit4_2023_fig7_inactivated_substrate():
    """The network of ``iit4_2023_fig7_substrate`` with unit E inactivated (fixed OFF).
    It shows the difference between a unit that is OFF and one that is inactivated, which
    has no cause-effect power (Albantakis et al. 2023, Fig 7C).

    An inactivated unit has no other state to be in, so it contributes nothing to a
    Φ-structure and belongs to no complex. The complex is {A, B, C, D}; in the original
    network it is all five units. See :meth:`~pyphi.substrate.Substrate.inactivate`.
    """
    return iit4_2023_fig7_substrate().inactivate({"E": 0})


@register_example
def iit4_2023_fig7_inactivated_system():
    """Units A to D of ``iit4_2023_fig7_inactivated_substrate``, with only A and B ON.

    E is fixed OFF and is not part of the system, but it is still a unit of the
    substrate, so the state given to the system is (1, 1, 0, 0, 0).
    """
    return System(
        iit4_2023_fig7_inactivated_substrate(),
        state=(1, 1, 0, 0, 0),
        subset=(0, 1, 2, 3),
    )


# --------------------------------------------------------------------------- #
# Mayner, Marshall & Tononi 2026, Entropy 28(4): 410
# --------------------------------------------------------------------------- #


@register_example
def mayner_2026_monad_substrate(p=0.744):
    """A single unit that keeps its state with probability ``p``.
    The smallest possible system. It shows that φₛ is highest for a unit that is neither
    fully random nor deterministic (Mayner, Marshall & Tononi 2026, Fig 2).

    Parameters
    ----------
    p : float, optional
        Probability that the unit has the same state next. Above 0.5 the unit is an
        imperfect COPY of itself. The default, 0.744, gives the highest φₛ, 0.427.

    Notes
    -----
    For p > 0.5, φₛ = min(p·log₂(2p), −log₂ p) under IIT 4.0 (2026), Eq. 27. IIT 4.0
    (2023) has only the first term, which increases with p.
    """
    # Rows are the current state (0, 1); the column is P(unit is ON next).
    return Substrate(np.array([[1 - p], [p]]), unit_labels=("M",))


# --------------------------------------------------------------------------- #
# Marshall et al. (2023), System Integrated Information, Entropy 25(2): 334
# --------------------------------------------------------------------------- #


@register_example
def marshall_2023_fig1_substrate(variant="deterministic"):
    """Four deterministic logic units, or a noisy or a degenerate variant of them.
    It shows how indeterminism and degeneracy reduce a system's intrinsic information
    (Marshall et al. 2023, Fig 1).

    Parameters
    ----------
    variant : {"deterministic", "noisy", "degenerate"}, optional
        Which version to build. The values of cause and effect intrinsic information are
        for the paper's state, (1, 1, 0, 1).

        - ``"deterministic"`` (default): each state has its own next state, so both are 4
          (Fig 1B).
        - ``"noisy"``: D has its prescribed next state only with probability 0.6. Both
          are 1.95 (Fig 1C).
        - ``"degenerate"``: D has the same function as A, so different states can have
          the same next state. They are 1.5 and 3 (Fig 1D).

    Raises
    ------
    ValueError
        If ``variant`` is not one of these.
    """
    if variant not in ("deterministic", "noisy", "degenerate"):
        raise ValueError(f"unknown variant {variant!r}")
    n = 4
    # Figure 1A, translated to little-endian row and output indices.
    images = np.array([0, 14, 13, 3, 9, 10, 12, 4, 7, 5, 15, 1, 11, 6, 8, 2])
    marginals = []
    for i in range(n):
        bit = 0 if i == 3 and variant == "degenerate" else i
        on = ((images >> bit) & 1).astype(float)
        if i == 3 and variant == "noisy":
            on = (2 + on) / 5
        marginals.append(
            np.stack((1 - on, on), axis=1).reshape((2,) * n + (2,), order="F")
        )
    return Substrate(
        marginals=marginals,
        state_space=((0, 1),) * n,
        unit_labels=("A", "B", "C", "D"),
    )


@register_example
def marshall_2023_fig2_substrate(panel="A"):
    """Four sigmoid units with one of three patterns of connections.
    It shows how fault lines, along which a system is only weakly connected, reduce its
    φₛ (Marshall et al. 2023, Fig 2).

    Each unit is ON next with probability 1/(1 + exp(−3·Σᵢ wᵢxᵢ)), where xᵢ is +1 for an
    ON input and −1 for an OFF one (Eq. 2 with k = 3 and l = 1). The weights of a unit's
    inputs sum to 1.

    Parameters
    ----------
    panel : {"A", "B", "C"}, optional
        The panel of the figure. The paper's φₛ is that of all four units, all OFF.

        - ``"A"`` (default): no fault line, φₛ = 0.34. The weights are 0.4 along the
          cycle A→B→C→D→A, 0.3 in the other direction, 0.2 from each unit to itself and
          0.1 to the unit opposite.
        - ``"B"``: D is only weakly connected to the others, φₛ = 0.06. The weights are
          0.3 between A, B and C, 0.2 to and from D, 0.2 from A, B and C to themselves
          and 0.4 from D to itself.
        - ``"C"``: {A, B} is only weakly connected to {C, D}, φₛ = 0.15. The weights are
          0.4 within the pairs, 0.15 between them and 0.3 from each unit to itself.

    Raises
    ------
    ValueError
        If ``panel`` is not one of these.
    """
    if panel == "A":
        # forward cycle A->B->C->D->A at 0.4, reverse at 0.3, self 0.2,
        # opposite unit 0.1
        w = np.array(
            [
                [0.2, 0.4, 0.1, 0.3],
                [0.3, 0.2, 0.4, 0.1],
                [0.1, 0.3, 0.2, 0.4],
                [0.4, 0.1, 0.3, 0.2],
            ]
        )
    elif panel == "B":
        w = np.array(
            [
                [0.2, 0.3, 0.3, 0.2],
                [0.3, 0.2, 0.3, 0.2],
                [0.3, 0.3, 0.2, 0.2],
                [0.2, 0.2, 0.2, 0.4],
            ]
        )
    elif panel == "C":
        w = np.array(
            [
                [0.3, 0.4, 0.15, 0.15],
                [0.4, 0.3, 0.15, 0.15],
                [0.15, 0.15, 0.3, 0.4],
                [0.15, 0.15, 0.4, 0.3],
            ]
        )
    else:
        raise ValueError(f"unknown panel {panel!r}")
    assert np.allclose(w.sum(axis=0), 1.0)
    return build_substrate([ising.probability] * 4, w, temperature=1 / 3)


@register_example
def marshall_2023_fig3_substrate(moderate="forward"):
    """Eight units that divide into three complexes of different sizes.
    It shows exclusion: systems that overlap a complex and have a lower φₛ are not
    complexes themselves (Marshall et al. 2023, Fig 3).

    Units A to E form a cluster whose strongest connections make a loop, F is connected
    mainly to itself, and G and H mainly to each other. In the state with every unit OFF
    the complexes are {F}, {A, B, C, D, E} and {G, H}. The paper gives their φₛ as 0.49,
    0.12 and 0.06, computed with ``background_conditioning="CONDITION_CURRENT_STATE"``.

    Parameters
    ----------
    moderate : {"forward", "back"}, optional
        Which cluster unit supplies each unit's moderate input, which the paper does not
        say. ``"forward"`` (the default) takes it from the next unit in the loop, which
        gives the published cluster φₛ of 0.12. ``"back"`` takes it from the unit two
        steps back, which gives 0.10.

    Raises
    ------
    ValueError
        If ``moderate`` is neither ``"forward"`` nor ``"back"``.

    Notes
    -----
    Each unit is ON next with probability 1/(1 + exp(−k·Σᵢ wᵢxᵢ)), where xᵢ is +1 for an
    ON input and −1 for an OFF one, and k is 2 for A to F and 0.2 for G and H (Eq. 2 with
    l = 1). A cluster unit has a strong input from the previous unit in the loop (weight
    0.45), a moderate one (0.225), two weak ones from the rest of the cluster (0.1) and
    one from itself (0.025). F's weight to itself and those between G and H are 0.769.
    All other weights are 0.033.
    """
    if moderate not in ("forward", "back"):
        raise ValueError(
            f"moderate must be 'forward' or 'back', not {moderate!r}: "
            "'forward' takes each unit's moderate input from the next unit in "
            "the loop, 'back' from the unit two steps back"
        )
    n = 8
    w = np.zeros((n, n))
    cluster = range(5)
    for i in cluster:
        w[i, i] = 0.025
        w[(i - 1) % 5, i] = 0.45
        mod = (i + 1) % 5 if moderate == "forward" else (i - 2) % 5
        w[mod, i] = 0.225
        for j in cluster:
            if j not in (i, (i - 1) % 5, mod):
                w[j, i] = 0.1
        for j in (5, 6, 7):
            w[j, i] = 0.033
    # F
    w[5, 5] = 0.769
    for j in (6, 7):
        w[j, 5] = 0.033
    for j in cluster:
        w[j, 5] = 0.033
    # G, H
    for i, other in ((6, 7), (7, 6)):
        w[other, i] = 0.769
        w[i, i] = 0.033
        w[5, i] = 0.033
        for j in cluster:
            w[j, i] = 0.033
    assert np.allclose(w.sum(axis=0), 1.0, atol=0.002)
    units = [functools.partial(ising.probability, temperature=1 / 2)] * 6 + [
        functools.partial(ising.probability, temperature=1 / 0.2)
    ] * 2
    return build_substrate(units, w, unit_labels=UnitLabels("ABCDEFGH", range(n)))


# --------------------------------------------------------------------------- #
# Marshall, Findlay, Albantakis & Tononi (2026), Intrinsic units, niag013
# --------------------------------------------------------------------------- #


@register_example
def marshall_2026_fig4_substrate():
    """Two noisy AND gates that form a single macro unit.
    A minimal network in which a macro unit has a higher φₛ than every system of micro
    units (Marshall et al. 2026, Fig 4).

    A unit is ON next with probability 0.95 if both units are ON, 0.06 if only the other
    unit is ON, and 0.05 if neither or only the unit itself is.

    Notes
    -----
    The values are for both units OFF, the paper's state. As two micro units, A and B have
    φₛ = 0.005. The system that a search across grains finds
    (:func:`pyphi.macro.complexes`) is one macro unit made of A and B. Under IIT 4.0
    (2023) that unit is ON when both A and B are, and its φₛ is 0.788, as in the paper.
    Under IIT 4.0 (2026) it is ON when at least one of them is, and its φₛ is 0.148.
    """
    # The rows are the current states 00, 10, 01 and 11 of A and B.
    tpm = np.array([[0.05, 0.05], [0.05, 0.06], [0.06, 0.05], [0.95, 0.95]])
    return Substrate(tpm, unit_labels=("A", "B"))


# --------------------------------------------------------------------------- #
# Actual causation (2019) -- Albantakis, Marshall, Hoel & Tononi, Entropy 21:459
# --------------------------------------------------------------------------- #


@register_example
def ac_2019_three_candidate_election_substrate():
    """An election with seven voters and three candidates.
    An example of actual causation with units that have more than two states (Albantakis
    et al. 2019, Fig 11).

    Voters A to G have state 0, 1 or 2, for candidates "1", "2" and "3", and keep it. W
    is the winner: 1, 2 or 3 for the candidate with the most votes, or 0 if two or more
    candidates tie for the most. Three votes win if the other candidates have two each.
    The paper analyzes five votes for "1" and two for "2", which here is
    ``(0, 0, 0, 0, 0, 1, 1)`` for the voters and leads to W = 1.
    """
    n_voters = 7
    voter_states = np.indices((3,) * n_voters)
    counts = np.stack([(voter_states == c).sum(axis=0) for c in range(3)], axis=-1)
    best = counts.max(axis=-1, keepdims=True)
    unique_best = (counts == best).sum(axis=-1) == 1
    winner = np.where(unique_best, counts.argmax(axis=-1) + 1, 0)
    winner_table = np.eye(4, dtype=np.float64)[winner]
    voter_table = np.eye(3, dtype=np.float64)
    factors = [voter_table] * n_voters + [winner_table]
    parents = [(i,) for i in range(n_voters)] + [tuple(range(n_voters))]
    sizes = (3,) * n_voters + (4,)
    return Substrate.from_factors(
        factors,
        parents,
        cm=np.ones((n_voters + 1, n_voters + 1), dtype=int),
        state_space=tuple(tuple(range(k)) for k in sizes),
        unit_labels=(*"ABCDEFG", "W"),
    )


_2014_FIGURES = ("1a", "3a", "3b", "4", "5a", "5b", "6", "8", "9", "10", "14", "16")

# Earlier names of renamed examples: the PyPhi 1.x names, and the unprefixed
# names of the 2014 examples in the 2.0 release candidates.
_RENAMED = {
    **{f"fig{n}": f"iit3_2014_fig{n}_substrate" for n in _2014_FIGURES},
    **{f"fig{n}_substrate": f"iit3_2014_fig{n}_substrate" for n in _2014_FIGURES},
    **{f"fig{n}_system": f"iit3_2014_fig{n}_system" for n in ("4", "5a", "5b")},
    "actual_causation": "actual_causation_substrate",
    "prevention": "prevention_transition",
    "frog_example": "frog_substrate",
}


def __getattr__(name: str):
    message = f"module {__name__!r} has no attribute {name!r}"
    renamed = _normalize_legacy_name(name)
    if renamed in globals():
        message += f". PyPhi 2.0 renamed it `{renamed}`"
    raise AttributeError(message)
