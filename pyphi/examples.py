# examples.py
"""Example substrates and systems to go along with the documentation."""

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

EXAMPLES = defaultdict(dict)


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
    """Metadata for a registered built-in example.

    Attributes
    ----------
    name : str
        Short example name (e.g. ``"basic"``, ``"iit4_2023_fig1a"``).
    category : str
        One of :data:`EXAMPLE_CATEGORIES`.
    factory : Callable[..., Any]
        Constructor function registered for this example.
    description : str
        Single-line summary derived from the first paragraph of the
        constructor's docstring.
    has_system : bool
        Whether a paired ``<name>_system`` constructor is registered.
    has_transition : bool
        Whether a paired ``<name>_transition`` constructor is registered.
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
    """Return a sorted mapping of registered examples in ``category``.

    Parameters
    ----------
    category : str
        One of :data:`EXAMPLE_CATEGORIES` (default ``"substrate"``).

    Returns
    -------
    dict[str, ExampleInfo]
        Sorted mapping from short example name to its :class:`ExampleInfo`.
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
    """Resolve an example name, legacy alias, or function name to its canonical
    short name in ``category``.

    Parameters
    ----------
    name : str
        Short example name (e.g. ``"basic"``), full function name (e.g.
        ``"basic_substrate"``), or legacy name (e.g. ``"fig4"``,
        ``"basic_network"``, ``"frog_example"``).
    category : str
        One of :data:`EXAMPLE_CATEGORIES` (default ``"substrate"``).

    Returns
    -------
    str or None
        The canonical short name registered under ``EXAMPLES[category]``, or
        ``None`` if no matching example exists.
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
    """Return :class:`ExampleInfo` for a registered example.

    Parameters
    ----------
    name : str
        Canonical short name in ``EXAMPLES[category]``.
    category : str
        One of :data:`EXAMPLE_CATEGORIES` (default ``"substrate"``).

    Raises
    ------
    KeyError
        If ``name`` is not registered in ``category``, including a hint when
        ``name`` is a renamed/legacy alias or close typo.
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
    """Register an example function in ``EXAMPLES[category][name]``.

    The category is the last underscore-delimited token of the function name
    (so ``xor_substrate`` registers under ``EXAMPLES["substrate"]["xor"]``) and
    must be one of :data:`EXAMPLE_CATEGORIES`; a name that does not end in a
    known category raises, rather than registering under a spurious one.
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
    """3-node grid substrate."""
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
    """The system of all three units of
    :func:`~pyphi.examples.grid3_substrate`, in state (0, 0, 0).

    Returns
    -------
    System
        Units A, B and C, all off.
    """
    return System(grid3_substrate(), state=(0, 0, 0), subset=(0, 1, 2))


@register_example
def basic_substrate(cm: np.ndarray | bool = False):
    """A 3-node substrate of logic gates.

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

    A is the OR of B and C, B copies C, and C is the XOR of A and B.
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
    """The state of nodes in :func:`~pyphi.examples.basic_substrate`."""
    return (1, 0, 0)


@register_example
def basic_system():
    """A system containing all the nodes of the
    :func:`~pyphi.examples.basic_substrate`.
    """
    net = basic_substrate()
    state = basic_state()
    return System(net, state)


# The basic example under a second name. Each alias is the function it
# names, so it has that function's docstring and returns the same object.
pqr_substrate = basic_substrate
pqr_system = basic_system


@register_example
def basic_noisy_selfloop_substrate():
    """Based on the basic_substrate, but with added selfloops and noisy edges.

    Nodes perform deterministic functions of their inputs, but those inputs
    may be flipped (i.e. what should be a 0 becomes a 1, and vice versa) with
    probability epsilon (eps = 0.1 here).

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
      +>| (COPY) +~~~~~~>| (XOR) |<+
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
    """A system containing all the nodes of the
    :func:`~pyphi.examples.basic_noisy_selfloop_substrate`.
    """
    net = basic_noisy_selfloop_substrate()
    state = basic_state()
    return System(net, state)


@register_example
@config.override(validate_connectivity=False)
def residue_substrate():
    """The substrate for the residue example.

    The input units C, D, E carry self-copying TPM columns, but the
    connectivity matrix (matching the diagram below) gives them no inputs, so
    their self-state is marginalized to an unconstrained (uniform) effect
    repertoire.

    Current and previous state are all nodes OFF.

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
    """The system containing all the nodes of the
    :func:`~pyphi.examples.residue_substrate`.
    """
    net = residue_substrate()
    state = (0, 0, 0, 0, 0)
    return System(net, state)


@register_example
def xor_substrate():
    """A fully connected system of three XOR gates. In the state ``(0, 0, 0)``,
    none of the elementary mechanisms exist.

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
    """The system containing all the nodes of the
    :func:`~pyphi.examples.xor_substrate`.
    """
    net = xor_substrate()
    state = (0, 0, 0)
    return System(net, state)


@register_example
def cond_depend_tpm():
    """A system of two general logic gates A and B such if they are in the same
    state they stay the same, but if they are in different states, they flip
    with probability 50%.

    Diagram::

        +~~~~~+         +~~~~~+
        |  A  |<~~~~~~~~+  B  |
        |     +~~~~~~~~>|     |
        +~~~~~+         +~~~~~+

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
    """A system of three general logic gates A, B and C such that: if A and B
    are in the same state then they stay the same; if they are in different
    states, they flip if C is ON and stay the same if C is OFF; and C is ON 50%
    of the time, independent of the previous state.

    Diagram::

        +~~~~~+         +~~~~~+
        |  A  +~~~~~~~~>|  B  |
        |     |<~~~~~~~~+     |
        +~+~~~+         +~~~+~+
          | ^             ^ |
          | |   +~~~~~+   | |
          | ~~~~+  C  +~~~+ |
          +~~~~>|     |<~~~~+
                +~~~~~+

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
    """A version of the primary example from the IIT 3.0 paper with
    deterministic COPY gates on each connection. These copy gates essentially
    function as propagation delays on the signal between OR, AND and XOR gates
    from the original system.

    The current and previous states of the substrate are also selected to mimic
    the corresponding states from the IIT 3.0 paper.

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

    States:

    In the IIT 3.0 paper example, the previous state of the system has only the
    XOR gate ON. For the propagation delay substrate, this corresponds to a state
    of
    ``(0, 0, 0, 1, 0, 0, 0, 0, 0)``.

    The current state of the IIT 3.0 example has only the OR gate ON. By
    advancing the propagation delay system two time steps, the current state
    ``(1, 0, 0, 0, 0, 0, 0, 0, 0)`` is achieved, with corresponding previous
    state ``(0, 0, 1, 0, 1, 0, 0, 0, 0)``.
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
    """A substrate of micro elements which has greater integrated information
    after coarse graining to a macro scale.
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
    """A system containing all the nodes of
    :func:`~pyphi.examples.macro_substrate`.
    """
    net = macro_substrate()
    state = (0, 0, 0, 0)
    return System(net, state)


@register_example
def blackbox_substrate():
    """A micro-substrate to demonstrate blackboxing.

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

    In the documentation example, the state is (0, 0, 0, 0, 0, 0).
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
    """A substrate of three elements which follows the logic of the Rule 110
    cellular automaton with current and previous state (0, 0, 0).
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
    """The system of all three units of
    :func:`~pyphi.examples.rule110_substrate`, in state (0, 0, 0).

    Returns
    -------
    System
        Units A, B and C, all off.
    """
    return System(rule110_substrate(), (0, 0, 0), subset=(0, 1, 2))


@register_example
def rule154_substrate():
    """A substrate of five elements which follows the logic of the Rule 154
    cellular automaton.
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
    """The system of all five units of
    :func:`~pyphi.examples.rule154_substrate`, in state (0, 0, 0, 0, 0).

    Returns
    -------
    System
        Units A to E, all off.
    """
    return System(rule154_substrate(), (0,) * 5)


@register_example
def iit3_2014_fig1a_substrate():
    """The substrate shown in Figure 1A of the 2014 IIT 3.0 paper."""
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
    """The substrate shown in Figure 3A of the 2014 IIT 3.0 paper."""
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
    """The substrate shown in Figure 3B of the 2014 IIT 3.0 paper."""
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
    """The substrate shown in Figures 4, 6, 8, 9 and 10 of the 2014 IIT 3.0 paper.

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
    """The system of all the units of
    :func:`~pyphi.examples.iit3_2014_fig4_substrate`, in state (1, 0, 1)
    (A and C on, B off).
    """
    return System(iit3_2014_fig4_substrate(), state=(1, 0, 1), subset=(0, 1, 2))


@register_example
def iit3_2014_fig5a_substrate():
    """The substrate shown in Figure 5A of the 2014 IIT 3.0 paper.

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
    """The system of all the units of
    :func:`~pyphi.examples.iit3_2014_fig5a_substrate`, in state (0, 0, 0)
    (every unit off).
    """
    return System(iit3_2014_fig5a_substrate(), state=(0, 0, 0), subset=(0, 1, 2))


@register_example
def iit3_2014_fig5b_substrate():
    """The substrate shown in Figure 5B of the 2014 IIT 3.0 paper.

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
    """The system of all the units of
    :func:`~pyphi.examples.iit3_2014_fig5b_substrate`, in state (1, 0, 1)
    (A and C on, B off).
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
    """The ABCDEFG portion of the substrate shown in Figure 16 of the 2014
    IIT 3.0 paper."""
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
    """The actual causation example substrate, consisting of an ``OR`` and
    ``AND`` gate with self-loops.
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
    """The disjunction-conjunction example from Actual Causation Figure 9.

    A substrate of four elements, one output ``D`` with three inputs ``A B C``.
    The output turns ON if ``A`` AND ``B`` are ON or if ``C`` is ON.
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
    """The multi-valued p53-Mdm2 regulatory network from Gómez et al. (2020).

    A three-element *non-binary* substrate from "PyPhi for multi-valued
    elements" (Gómez, Mayner, Beheler-Amass, Tononi & Albantakis, *Entropy*
    23(1):6; network in Fig. 3A, evolution function in Table 3), itself the
    logical model of Abou-Jaoudé et al. The units are the tumour-suppressor
    ``P`` (p53), modelled as *ternary* (activity levels 0/1/2), and the nuclear
    and cytoplasmic forms of the ubiquitin ligase Mdm2, ``Mn`` and ``Mc`` (each
    *binary*). Node (and state) order is ``(P, Mc, Mn)`` and the deterministic
    evolution function from Table 3 is::

        P'  = 2  if Mn == 0 else 0          (nuclear Mdm2 degrades p53)
        Mc' = 1  if P == 2  else 0          (high p53 up-regulates cyto. Mdm2)
        Mn' = 0  if (Mc == 0 and P >= 1) else 1

    The fixed point analysed in the paper (Fig. 3A) is ``(P, Mc, Mn) = (0, 0,
    1)``.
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
    """The :class:`~pyphi.actual.Transition` for the prevention example from
    Actual Causation Figure 7D.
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


# The frog example from Grasso, Albantakis, Lang & Tononi (2021), "Causal
# reductionism and causal structures" (Nat. Neurosci. 24, 1348-1355). Three
# species of simulated "frog" organisms (F3, F2, F1) whose actual-causation
# accounts expose composite, higher-order causes that a first-order account
# misses. See papers/2021__grasso-et-al__causal-reductionism.pdf and
# docs/tutorials/causal-reductionism.md.

# fmt: off
_FROG_SPECIES = {
    # F3: three sensors, three central neurons (CC is the composite super-bug
    # detector), two motors.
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
    # F2: the super-bug detector CC is gone, but CL and CR still jointly form a
    # composite cause (seven units).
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
    # F1: a pair of "half-frogs" (left and right), each reduced to two sensors,
    # one central neuron (CL / CR), and one motor (ML / MR) -- the reductionist
    # baseline (eight units).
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
    """The substrate of a frog from Grasso et al. (2021).

    Three species are available. **F3** has three sensors (SL, SC, SR), three
    central neurons (CL, CC, CR — CC is a composite super-bug detector), and two
    motors (ML, MR). **F2** removes CC, leaving CL and CR to jointly form a
    composite cause. **F1** is a pair of reduced "half-frogs," each with two
    sensors, one central neuron, and one motor.

    Parameters
    ----------
    species : str, optional
        One of ``"F3"`` (default), ``"F2"``, or ``"F1"``.

    Returns
    -------
    Substrate

    Raises
    ------
    ValueError
        If ``species`` is not a known frog species.

    References
    ----------
    Grasso M, Albantakis L, Lang JP, Tononi G (2021). Causal reductionism and
    causal structures. Nature Neuroscience 24, 1348-1355.
    """
    spec = _frog_spec(species)
    return _frog_net(spec["weights"], spec["unit_labels"])


@register_example
def frog_transition(species="F3"):
    """The state transition analyzed for a frog from Grasso et al. (2021).

    Wraps :func:`frog_substrate` in the actual-causation transition — the before
    and after states and the cause and effect unit sets — that the paper
    analyzes with :func:`pyphi.actual.account`. Computing the account requires
    the paper's IIT 3.0 actual-causation configuration; see the
    causal-reductionism tutorial.

    Parameters
    ----------
    species : str, optional
        One of ``"F3"`` (default), ``"F2"``, or ``"F1"``.

    Returns
    -------
    Transition

    Raises
    ------
    ValueError
        If ``species`` is not a known frog species.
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
    """The TPM of two units that each depend on both units' states.

    A unit is on at the next step with probability ``p`` when both units are
    off now, and with probability ``1 − p`` when both are on. When exactly
    one unit is on, the unit that is on stays on with probability ``p`` and
    the unit that is off turns on with probability ``p + epsilon``. So
    ``epsilon`` is how much the three states other than (1, 1) differ in
    their dynamics; at ``epsilon = 0`` they are identical.

    Parameters
    ----------
    p : float
        The probability that a unit is on next when both units are off.
    epsilon : float
        The amount added to ``p`` for the unit that is off when the other
        unit is on.

    Returns
    -------
    np.ndarray
        The state-by-unit TPM, of shape ``(4, 2)``: one row per current state
        in little-endian order, (0, 0), (1, 0), (0, 1), (1, 1), and one
        column per unit, giving the probability that the unit is on next.
        Entries above 1 are set to 1.

    See Also
    --------
    differentiation_macro_tpm : The same dynamics seen through one macro
        unit.
    """
    return np.minimum(
        1, np.array([[p, p], [p, p + epsilon], [p + epsilon, p], [1 - p, 1 - p]])
    )


def differentiation_macro_tpm(p, epsilon):
    """The TPM of one macro unit over :func:`differentiation_micro_tpm`.

    The macro unit is on when the micro state is (1, 1) and off in the
    other three micro states.

    Parameters
    ----------
    p : float
        As in :func:`differentiation_micro_tpm`.
    epsilon : float
        As in :func:`differentiation_micro_tpm`.

    Returns
    -------
    np.ndarray
        The state-by-unit TPM, of shape ``(2, 1)``: the probability that the
        macro unit is on next, given that it is off (row 0) or on (row 1).
        Entries above 1 are set to 1.

    Notes
    -----
    Row 0 is the average, with equal weights, over the three micro states
    in which the macro unit is off, of the probability that the next micro
    state is (1, 1):

    .. math::
        \\frac{p \\cdot p + p (p + ε) + (p + ε) p}{3} = p^2 + \\frac{2 p ε}{3}.

    Row 1 is the probability that both micro units stay on,
    :math:`(1 - p)^2`.
    """
    return np.minimum(1, np.array([[p * p + 2 * p * epsilon / 3], [(1 - p) * (1 - p)]]))


@register_example
def differentiation_micro_1_system():
    """The two-unit system of :func:`differentiation_micro_tpm` with
    ``p = 0.9`` and ``epsilon = 0.01``, in state (0, 0).

    Returns
    -------
    System
        Both units of the substrate, both off. The units have the default
        labels ``u0`` and ``u1``.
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
    """The 3-unit logistic substrate of Fig 1A.

    The example the IIT 4.0 paper introduces the theory with (Albantakis et
    al. 2023, Figs 1, 2 and 4). Each unit's activation is a logistic function
    of its weighted inputs in {−1, +1} (Eq. 60) with slope k = 4. The
    connection weights are read from the Fig 1A causal model::

        A→A = −0.2   A→B = +0.7   A→C = +0.2
        B→A = +0.7   B→B = −0.2   (no B→C)
        (no C→A)     C→B = −0.8   C→C = +0.2

    In the state aBC = (0, 1, 1) the paper reports φₛ = 0.04 for {A}, 0.17 for
    {A, B} (the complex), and 0.13 for {A, B, C} (Fig 1E) — the values under
    IIT 4.0 as published in 2023. Under the intrinsic-information requirement
    (Mayner, Marshall & Tononi 2026), {A, B, C} is unchanged at 0.1339 and
    {A, B} falls from 0.1719 to 0.0405. {A} changes in the third decimal
    place, from 0.0396 to 0.0389, so it still rounds to the published 0.04.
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
    """All three units of :func:`~pyphi.examples.iit4_2023_fig1a_substrate`
    in the state of the paper's figure, aBC = (0, 1, 1).

    This is the candidate system {A, B, C} of Albantakis et al. (2023),
    Fig 1E. The complex in that figure is {A, B}, which is
    ``System(substrate, (0, 1, 1), subset=(0, 1))``.

    Returns
    -------
    System
        Units A, B and C, with A off and B and C on.
    """
    return System(
        iit4_2023_fig1a_substrate(),
        state=(0, 1, 1),
        subset=(0, 1, 2),
    )


@register_example
def iit4_2023_fig6a_substrate():
    """The 6-unit "bottleneck" architecture of Fig 6A.

    Unit A both drives and is driven by a fan of five units (B-F), each of which
    is otherwise only weakly self-connected; all causal traffic between the
    periphery is funnelled through A. The figure shows the cause-effect
    structures of the subsystems {A, B} and {C} in the canonical state
    (1, 0, 0, 0, 0, 0).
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
    """All six units of :func:`~pyphi.examples.iit4_2023_fig6a_substrate`
    (the "bottleneck" architecture of Albantakis et al. 2023, Fig 6A) in
    the state of the figure, Abcdef = (1, 0, 0, 0, 0, 0).

    The figure shows the cause-effect structures of the subsystems {A, B} and
    {C}, which are subsets of this system: pass ``subset=`` to
    :class:`~pyphi.system.System` to build one of them.

    Returns
    -------
    System
        Units A to F, with A on and the others off.
    """
    return System(
        iit4_2023_fig6a_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig6b_substrate():
    """The 6-unit "modular" architecture of Fig 6B.

    Three strongly self-coupled pairs ({A, B}, {C, D}, {E, F}) with sparse weak
    links between modules. The figure shows the cause-effect structures of the
    subsystems {A, B}, {C, D} and {E, F} in the canonical state (1, 0, 0, 0, 0, 0).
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
    """All six units of :func:`~pyphi.examples.iit4_2023_fig6b_substrate`
    (the "modular" architecture of Albantakis et al. 2023, Fig 6B) in
    the state of the figure, Abcdef = (1, 0, 0, 0, 0, 0).

    The figure shows the cause-effect structures of the subsystems {A, B},
    {C, D} and {E, F}, which are subsets of this system: pass ``subset=`` to
    :class:`~pyphi.system.System` to build one of them.

    Returns
    -------
    System
        Units A to F, with A on and the others off.
    """
    return System(
        iit4_2023_fig6b_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig6c_substrate():
    """The 6-unit "copy" architecture of Fig 6C.

    A directed cycle in which six units are unidirectionally connected with
    weight 1.0: each unit copies the state of the unit before it (A -> B -> ...
    -> F -> A), with some indeterminism. This is the only Fig 6 panel whose
    weights are given exactly in the paper's text (p. 32). The figure shows the
    cause-effect structure of the full system in the canonical state
    (1, 0, 0, 0, 0, 0).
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
    """All six units of :func:`~pyphi.examples.iit4_2023_fig6c_substrate`
    (the "copy" architecture of Albantakis et al. 2023, Fig 6C) in
    the state of the figure, Abcdef = (1, 0, 0, 0, 0, 0).

    The figure shows the cause-effect structure of this system.

    Returns
    -------
    System
        Units A to F, with A on and the others off.
    """
    return System(
        iit4_2023_fig6c_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig6d_substrate(k=4.0):
    """The 6-unit "specialized" architecture of Fig 6D.

    A densely connected network in which each unit has one strong input, two
    intermediate inputs and weak inputs from the rest, producing a highly
    integrated structure with a large number of high-degree relations. The figure
    shows the cause-effect structure of the full system in the canonical state
    (1, 0, 0, 0, 0, 0). ``k`` is the logistic slope (the paper's determinism
    parameter, K = 4 in Fig 6D); Mayner et al. (2026, Fig 3D-G) vary it on this
    same network.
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
    """All six units of :func:`~pyphi.examples.iit4_2023_fig6d_substrate`
    (the "specialized" architecture of Albantakis et al. 2023, Fig 6D) in
    the state of the figure, Abcdef = (1, 0, 0, 0, 0, 0).

    The figure shows the cause-effect structure of this system.

    Returns
    -------
    System
        Units A to F, with A on and the others off.
    """
    return System(
        iit4_2023_fig6d_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig6e_substrate():
    """The 6-unit "structured" architecture of Fig 6E.

    A variant of the Fig 6D specialized network with the inputs to units C, D and
    E perturbed away from the regular pattern, breaking some of its symmetry. The
    figure shows the cause-effect structures of the subsystems {C, D} and
    {A, B, E, F} in the canonical state (1, 0, 0, 0, 0, 0).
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
    """All six units of :func:`~pyphi.examples.iit4_2023_fig6e_substrate`
    (the "structured" architecture of Albantakis et al. 2023, Fig 6E) in
    the state of the figure, Abcdef = (1, 0, 0, 0, 0, 0).

    The figure shows the cause-effect structures of the subsystems {C, D} and
    {A, B, E, F}, which are subsets of this system: pass ``subset=`` to
    :class:`~pyphi.system.System` to build one of them.

    Returns
    -------
    System
        Units A to F, with A on and the others off.
    """
    return System(
        iit4_2023_fig6e_substrate(),
        state=(1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )


@register_example
def iit4_2023_fig7_substrate():
    """The 5-unit state-dependent network of Fig 7.

    A near-symmetric ring of five units with predominantly strong forward
    coupling, a few inhibitory (negative-weight) connections, and one perturbed
    input (A <- D, weight 0.4). Fig 7 illustrates state-dependence: the same
    substrate yields different cause-effect structures in different states. The
    figure analyses the full system {A, B, C, D, E} with unit E active, in state
    (1, 1, 0, 0, 1) (panel A), and inactive, in state (1, 1, 0, 0, 0) (panel B).
    Panel C, with E *inactivated*, is :func:`iit4_2023_fig7_inactivated_substrate`.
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
    """All five units of :func:`~pyphi.examples.iit4_2023_fig7_substrate` in
    the state of Albantakis et al. (2023), Fig 7A, ABcdE = (1, 1, 0, 0, 1).

    The state of Fig 7B, in which E is off, is
    ``System(substrate, (1, 1, 0, 0, 0))``.

    Returns
    -------
    System
        Units A to E, with A, B and E on and C and D off.
    """
    return System(
        iit4_2023_fig7_substrate(), state=(1, 1, 0, 0, 1), subset=tuple(range(5))
    )


@register_example
def iit4_2023_fig7_inactivated_substrate():
    """The Fig 7 network with unit E *inactivated* (Fig 7C).

    Inactivating a unit abolishes its cause-effect power: its state is frozen and
    folded into the dynamics of the remaining units (it has no counterfactual
    states and cannot be intervened upon). This is distinct from holding E as a
    *background condition* of a candidate system -- it is a lesion of the
    substrate itself. Here E is frozen in its OFF state, conditioning the Fig 7
    substrate's transition probabilities so that E's (strong, weight-0.8) input to
    A becomes a fixed bias; the first-maximal complex then shrinks to {A, B, C, D}.
    Built with :meth:`~pyphi.substrate.Substrate.inactivate`.
    """
    return iit4_2023_fig7_substrate().inactivate({"E": 0})


@register_example
def iit4_2023_fig7_inactivated_system():
    """The four units A to D of
    :func:`~pyphi.examples.iit4_2023_fig7_inactivated_substrate` in the state
    of Albantakis et al. (2023), Fig 7C, ABcd.

    The substrate still has five units. E is inactivated, so it is fixed off
    and is not part of the system, and the full substrate state is
    (1, 1, 0, 0, 0).

    Returns
    -------
    System
        Units A, B, C and D, with A and B on and C and D off.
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
    """A single binary unit that keeps its state with probability ``p``
    (Mayner, Marshall & Tononi 2026, Fig 2A-B): an imperfect COPY for
    ``p > 0.5``. Its φₛ is ``min{p·log₂(2p), −log₂ p}`` (2026, Eq. 27),
    maximal at ``p ≈ 0.744`` where φₛ ≈ 0.427 (Fig 2C).
    """
    # Rows are the current state (0, 1); the column is P(unit is ON next).
    return Substrate(np.array([[1 - p], [p]]), unit_labels=("M",))


# --------------------------------------------------------------------------- #
# Marshall et al. (2023), System Integrated Information, Entropy 25(2): 334
# --------------------------------------------------------------------------- #


@register_example
def marshall_2023_fig1_substrate(variant="deterministic"):
    """The four-unit systems of Marshall et al. (2023), Fig 1.

    The deterministic table is a bijection, so each state specifies a
    unique cause and effect with ``ii_c = ii_e = 4`` (Fig 1B). The noisy
    variant gives D its prescribed next state with probability 0.6
    (Fig 1C). The degenerate variant gives D the same function as A
    (Fig 1D).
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
    """The four-unit sigmoid systems of Marshall et al. (2023), Fig 2.

    Units follow Eq. 2 (logistic of the weighted ±1 inputs, ``k = 3``,
    ``l = 1``) in the all-OFF state. ``panel="A"``: a symmetric cycle of
    strong (0.4) forward and weaker (0.3) reverse connections, self 0.2,
    non-neighbour 0.1, with no fault line. ``"B"``: {A, B, C} strongly
    interconnected (0.3), unit D weakly attached (0.2). ``"C"``: two
    strongly coupled pairs {A, B}, {C, D} (0.4 within, 0.15 between,
    self 0.3). Every column sums to 1.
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
    """The eight-unit universe of Marshall et al. (2023), Fig 3.

    A five-unit cluster {A, B, C, D, E} whose strong (0.45) connections
    form a loop, with a moderate (0.225) input from the next unit in the
    loop, weak (0.1) inputs from the other two cluster units,
    a weak self-connection (0.025), and weak (0.033) inputs from the three
    units outside; unit F with a strong self-connection (0.769); units G
    and H strongly (0.769) coupled to each other. Sigmoid units per Eq. 2
    with ``k = 2`` (A-F) and ``k = 0.2`` (G, H), ``l = 1``. Every column
    sums to 1. Condenses into the complexes {F}, {A, B, C, D, E}, {G, H}
    (Fig 3C) under the paper's convention of conditioning the background on
    its current state.

    Parameters
    ----------
    moderate : {"forward", "back"}, optional
        Which cluster unit supplies each unit's moderate input, which the
        paper does not say. ``"forward"`` (the default) takes it from the
        next unit in the loop, which gives the published cluster φₛ of 0.12.
        ``"back"`` takes it from the unit two steps back, which gives 0.10.

    Raises
    ------
    ValueError
        If ``moderate`` is neither ``"forward"`` nor ``"back"``.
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
# Actual causation (2019) -- Albantakis, Marshall, Hoel & Tononi, Entropy 21:459
# --------------------------------------------------------------------------- #


@register_example
def ac_2019_three_candidate_election_substrate():
    """The three-candidate, seven-voter election of Albantakis et al.
    (2019), Fig 11: voters ``A``-``G`` each in state 0, 1, or 2 (candidates
    "1", "2", "3"), and ``W`` in state 1, 2, or 3 for the candidate with a
    strict majority of votes, or 0 for a tie. Voters repeat their state.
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
