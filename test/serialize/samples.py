"""Objects to save and load: computed results, and one object of each class.

The files in ``test/data/serialize`` hold what :func:`one_of_each` returned when they
were written. Later versions of PyPhi must be able to read them. If a class or an
attribute is new, write another file beside them, and commit it::

    python -m test.serialize.samples test/data/serialize/<version>.json.gz

Until 2.0 is released, replace the only file instead.
"""

from __future__ import annotations

import math
import sys
import types
import typing
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from decimal import Decimal
from enum import Enum
from typing import Any
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

import pyphi
from pyphi import Direction
from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi.inference import estimate_substrate
from pyphi.inference import phi_posterior
from pyphi.landscape import landscape_section
from pyphi.landscape import perturb
from pyphi.landscape import weight_axis
from pyphi.macro.system import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import coarse_grain
from pyphi.matching import Differentiation
from pyphi.matching import MatchingAnalysis
from pyphi.matching import PerceptualSystem
from pyphi.matching import segment
from pyphi.matching import triggering_coefficient
from pyphi.optimization import optimize
from pyphi.optimization import weight_axes
from pyphi.partition import partition_types
from pyphi.partition import system_partition_types
from pyphi.relations import Relation
from pyphi.serialize import convert
from pyphi.substrate_generator import ising

PRESETS = {"3.0": pyphi.iit3, "2023": pyphi.iit4_2023, "2026": pyphi.iit4_2026}


def random_substrate(seed: int, alphabet: tuple[int, ...], **options: Any) -> Any:
    rng = np.random.default_rng(seed)
    weights = [rng.uniform(0.02, 1, (*alphabet, k)) ** 3 for k in alphabet]
    tables = [w / w.sum(axis=-1, keepdims=True) for w in weights]
    return pyphi.Substrate(marginals=tables, **options)


# ---- Computed results ----


def named_states() -> Iterator[Any]:
    substrate = random_substrate(
        1,
        (2, 3, 2),
        unit_labels=("Na", "Ca", "K"),
        state_space=(("off", "on"), ("low", "mid", "high"), (0, 1)),
    )
    yield substrate
    for preset in PRESETS.values():
        with config.override(**preset):
            yield pyphi.analyze(substrate, ("on", "high", 1), subset=("Na", "Ca"))


def reducible_systems() -> Iterator[Any]:
    copies = pyphi.Substrate(np.array([[0.0, 0], [1, 0], [0, 1], [1, 1]]))
    noise = pyphi.Substrate(np.full((4, 2), 0.5))
    for preset in PRESETS.values():
        with config.override(**preset):
            for substrate in (copies, noise):
                yield pyphi.analyze(substrate, (1, 0))
                system = pyphi.System(substrate, (1, 0))
                yield system.mic((0, 1))
                yield system.find_mip(Direction.CAUSE, (0,), (1,))


def partition_schemes() -> Iterator[Any]:
    system = pyphi.System(random_substrate(11, (2, 3, 2)), (1, 2, 0))
    with config.override(**pyphi.iit4_2026):
        for scheme in system_partition_types:
            with config.override(system_partition_scheme=scheme):
                yield system.sia()
        for scheme in partition_types:
            with config.override({"iit.mechanism_partition_scheme": scheme}):
                yield system.mic((0, 1, 2))


def ties_and_relations() -> Iterator[Any]:
    system = pyphi.System(examples.xor_substrate(), (0, 0, 0))
    for preset in PRESETS.values():
        with config.override(**preset):
            yield system.sia()
    for relations in ("CONCRETE", "ANALYTICAL"):
        with config.override(**pyphi.iit4_2023, relation_computation=relations):
            structure = system.ces()
            yield structure
            yield structure.distinctions[0].cause
            yield structure.relations
    yield system.distinctions()


def actual_causation() -> Iterator[Any]:
    substrate = examples.actual_causation_substrate()
    transition = actual.Transition(substrate, (1, 0), (1, 0), ("OR", "AND"), ("OR",))
    yield transition
    yield transition.effect_system
    yield actual.account(transition)
    yield actual.account(transition, Direction.CAUSE)
    yield actual.sia(transition)
    yield actual.causal_nexus(substrate, (1, 0), (1, 0))
    yield actual.events(substrate, (1, 0), (1, 0), (1, 0))


def complexes_and_macro_units() -> Iterator[Any]:
    with config.override(**pyphi.iit4_2023):
        yield random_substrate(7, (2, 2, 2), unit_labels="ABC").complexes((1, 0, 1))
        substrate = random_substrate(8, (2, 2), unit_labels="AB")
        yield pyphi.analyze(substrate, (1, 0), grains=True)
        both_on = MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2}))
        system = MacroSystem.from_micro(substrate, (both_on,), ((1, 1),))
        yield system
        yield system.ces()


def sweeps() -> Iterator[Any]:
    pair = {str(seed): random_substrate(seed, (2, 2)) for seed in (9, 10)}
    yield pyphi.sweep(pair, states="all", formalisms=["IIT_3_0", "IIT_4_0_2026"])
    with config.override(**pyphi.iit4_2023):
        yield pyphi.sweep(pair["9"], states="all", subsets="all", compute="ces")
        yield pyphi.sweep(
            pair["9"], states="all", compute=lambda s: {"A": s.sia().phi, "B": None}
        )
        yield pyphi.analyze_trajectory(pair["9"], [(0, 0), (1, 0), (1, 1), (0, 0)])


def inferred_substrates() -> Iterator[Any]:
    data = np.random.default_rng(12).integers(0, 2, (60, 3))
    posterior = estimate_substrate(data, regime="observational", unit_labels="ABC")
    yield posterior
    with config.override(**pyphi.iit4_2023):
        yield phi_posterior(posterior, (1, 0, 0), n_samples=3, seed=3)


def landscapes() -> Iterator[Any]:
    weights = np.array([[-0.2, 0.7, 0.2], [0.7, -0.2, 0.0], [0.0, -0.8, 0.2]])
    units = [ising.probability] * 3
    axis = weight_axis(units, weights, (0, 1), temperature=0.25)
    axes = weight_axes(units, weights, [(0, 1), (1, 0)], temperature=0.25)
    with config.override(**pyphi.iit4_2023):
        yield landscape_section(axis, (1, 0, 0), [0.55, 0.6, 0.65])
        yield perturb(axis, (1, 0, 0), 0.6)
        yield optimize(axes, (1, 0, 0), [(0.2, 1.2)] * 2, seed=5, popsize=2, maxiter=1)


def perceptions() -> Iterator[Any]:
    table = np.random.default_rng(23).uniform(0.05, 0.95, (2,) * 4 + (4,))
    table[..., :2] = 0.5
    substrate = pyphi.Substrate(table, unit_labels=("S1", "S2", "A", "B"))
    with config.override(**pyphi.iit4_2026):
        system = PerceptualSystem(
            substrate, system_indices=(2, 3), sensory_indices=(0, 1)
        )
        yield system
        probabilities = system.triggered_tpm(tau=2, tau_clamp=2)
        yield triggering_coefficient(probabilities, (2,), (1,), (0, 1))
        found = system.perceptions(tau=2, tau_clamp=2)
        yield Differentiation(tuple(found.values()))
        analysis = MatchingAnalysis(found, segment(2, 1, 0.7))
        yield analysis
        yield analysis.matching(k=3, seed=42, n_trials=20, subsequence_max=True)


COMPUTED: tuple[Callable[[], Iterator[Any]], ...] = (
    named_states,
    reducible_systems,
    partition_schemes,
    ties_and_relations,
    actual_causation,
    complexes_and_macro_units,
    sweeps,
    inferred_substrates,
    landscapes,
    perceptions,
)


# ---- One object of each class ----

ANYTHING = [
    *(None, True, "text", b"\x00\xff", Decimal("0.10"), 1j),
    *(3, -(2**63), 2**64, 0.1, -0.0, 1e-320, math.inf, -math.inf, math.nan),
    *((), (1, "a"), [], {}, {"a": 1, (0, 1): None, 2: [()]}, {1, "a"}, frozenset({2})),
]
_VALUES: dict[Any, Any] = {
    Any: ANYTHING,
    None: None,
    types.NoneType: None,
    bool: True,
    int: 3,
    float: 0.1,
    str: "text",
    Decimal: Decimal("0.10"),
    dict: {"a": 1},
    list: [1],
    tuple: (1,),
}


def one_of_each() -> dict[str, Any]:
    """Return an object of each class that can be saved, by the name of the class.

    Each attribute has a value that fits its declared type, and not None. The values
    have no meaning. For an enumeration, all its members are returned.
    """
    with config.override(**pyphi.iit4_2023, relation_computation="CONCRETE"):
        system = examples.basic_system()
        relations = system.ces().relations
    table = pd.DataFrame(
        {"state": [(0, 1), None], "phi": [0.1, math.nan]},
        pd.Index(["a", "b"], name="unit"),
    )
    table.attrs["seed"] = 42
    made: dict[str, Any] = {
        "ConfigSnapshot": config.snapshot(),
        "ConcreteRelations": relations,
        "DataFrame": table,
        "FactoredTPM": system.substrate.tpm,
        "Relation": Relation(next(iter(relations))),
        "Substrate": system.substrate,
        "ndarray": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
    }

    def value(annotation: Any) -> Any:  # noqa: PLR0911
        origin, args = typing.get_origin(annotation), typing.get_args(annotation)
        if origin is np.ndarray or annotation is ArrayLike:
            return made["ndarray"]
        if isinstance(annotation, typing.TypeAliasType):
            return value(annotation.__value__)
        if isinstance(origin, typing.TypeAliasType):  # NDArray since NumPy 2.5
            return value(origin.__value__[args])
        if annotation in _VALUES:
            return _VALUES[annotation]
        if origin is Literal:
            return args[0]
        if origin is None:
            return any_of(annotation)
        items = [value(arg) for arg in args if arg is not Ellipsis]
        if origin in (typing.Union, types.UnionType):
            return next((item for item in items if item is not None), None)
        if origin in (dict, Mapping):
            return {"key" if args[0] is Any else items[0]: items[1]}
        if any(item is None for item in items):
            return None
        return items if origin is list else tuple(items)

    def any_of(cls: type) -> Any:
        """Return the object of a class or, if the class is abstract, of one derived."""
        if issubclass(cls, Enum):
            return next(iter(cls))
        name = cls.__name__
        if name not in convert._MODULES:
            name = next(
                n for n in convert._MODULES if issubclass(convert._kind(n).cls, cls)
            )
        if name not in made:
            made[name] = None
            made[name] = make(name)  # lacks attributes with objects of its own class
            made[name] = make(name)  # has them
        return made[name]

    def make(name: str) -> Any:
        kind = convert._kind(name)
        obj = kind.make(
            **{a: value(kind.types[a]) for a in kind.types if a not in kind.ties}
        )
        for a, attribute in kind.ties.items():
            own = kind.checkers[a]((obj,))
            object.__setattr__(obj, attribute, (obj,) if own else value(kind.types[a]))
        return obj

    for name in convert._MODULES:
        cls = convert._kind(name).cls
        made[name] = list(cls) if issubclass(cls, Enum) else any_of(cls)
    return made


if __name__ == "__main__":
    pyphi.save(one_of_each(), sys.argv[1])
