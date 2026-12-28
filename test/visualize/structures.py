"""Cause-effect structures whose distinctions and relations are known.

Tests of the plots read the data back from a figure and compare them with these.
"""

import random
from fractions import Fraction
from itertools import combinations

import numpy as np

import pyphi
from pyphi import examples
from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
from pyphi.models.ces import CauseEffectStructure
from pyphi.relations import AnalyticalRelations
from test.conftest import IIT_4_CONFIG
from test.relations.oracle import Oracle
from test.relations.oracle import make_distinctions
from test.relations.oracle import random_specs


def example_structure(name, relations="ANALYTICAL"):
    """Return the structure of an example system under IIT 4.0 (2023)."""
    with (
        IIT_4_CONFIG,
        pyphi.config.override(progress_bars=False, relation_computation=relations),
    ):
        return examples.EXAMPLES["system"][name]().ces()


def chosen_structure(specs):
    """Return a structure with the distinctions described by ``specs``.

    Each item is ``(mechanism, φ_d, cause, effect)``. The cause and the effect map each
    unit of the purview to its state.
    """
    distinctions = make_distinctions(specs)
    return CauseEffectStructure(
        sia=NullSystemIrreducibilityAnalysis(unit_indices=tuple(range(8))),
        distinctions=distinctions,
        relations=AnalyticalRelations(distinctions),
    )


def random_structure(seed):
    """Return a structure of a few random distinctions.

    Their φ_d are between 10⁻⁹ and 1, and some of them are equal.
    """
    rng = random.Random(seed)
    phis = [10 ** rng.uniform(-9, 0) for _ in range(4)]
    specs = random_specs(
        rng,
        n=rng.randint(1, 6),
        n_units=rng.randint(2, 5),
        phis=lambda r: r.choice(phis),
    )
    return chosen_structure(specs)


def faces_by_definition(ces):
    """Return the φ_r of every relation face, by the positions of its members.

    A face is a set of at least two causes and effects whose purviews have a unit in the
    same state in common (Albantakis et al. 2023, Eqs. 49-50). The cause of distinction
    ``i`` has position ``2*i``, and its effect ``2*i + 1``.
    """
    oracle = Oracle(ces.distinctions)
    sides = [
        side for both in zip(oracle.causes, oracle.effects, strict=True) for side in both
    ]
    return {
        frozenset(members): float(
            oracle.relations[frozenset(i // 2 for i in members)]["phi"]
        )
        for size in range(2, len(sides) + 1)
        for members in combinations(range(len(sides)), size)
        if frozenset.intersection(*(sides[i] for i in members))
    }


def pair_sums_by_definition(ces):
    """Return the sum of φ_r over the relations that contain two given distinctions.

    The diagonal of the array holds the φ_r of each distinction's relation with itself.
    """
    n = len(ces.distinctions)
    sums = np.array([[Fraction(0)] * n for _ in range(n)])
    for members, relation in Oracle(ces.distinctions).relations.items():
        pairs = [(i, j) for i in members for j in members if i != j]
        for pair in pairs or [tuple(members) * 2]:
            sums[pair] += relation["phi"]
    return sums.astype(float)
