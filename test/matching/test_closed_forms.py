"""Closed forms of the matching formalism against enumeration.

Every quantity here has two routes: a closed form (or a method that
enumerates only what structures share) and a brute-force enumeration of
relations, subsets or stimulus sequences. The tests pin the first to the
second.
"""

import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

import pyphi
from pyphi import combinatorics
from pyphi import examples
from pyphi.conf import presets
from pyphi.display.numbers import format_value
from pyphi.exceptions import WorkLimitExceeded
from pyphi.matching import Differentiation
from pyphi.matching import MatchingAnalysis
from pyphi.matching import PerceptualSystem
from pyphi.matching import _overlap
from pyphi.matching.matching import differentiation_of_sets
from pyphi.matching.matching import expected_differentiation
from pyphi.matching.perception import DistinctionInstance
from pyphi.matching.perception import Perception
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.relations import AnalyticalRelations
from pyphi.utils import all_states
from test.conftest import skip_if_no_emd_backend

from ._structures import hierarchy_substrate
from ._structures import triggered_perceptions
from ._structures import with_concrete_relations

SEED = 20261207


def _subsets(n, minimum=2):
    for size in range(minimum, n + 1):
        yield from itertools.combinations(range(n), size)


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture(scope="module", params=["stimulus background", "fixed background"])
def perceptions(request):
    """Four structures of a 3-unit system; overlapping under a fixed background."""
    substrate, sensory, system = hierarchy_substrate(2)
    return triggered_perceptions(
        substrate,
        sensory,
        system,
        fixed_background=request.param == "fixed background",
    )


@pytest.fixture(scope="module")
def overlapping():
    """Structures that pairs of stimuli share whole, with different coefficients."""
    substrate, sensory, system = hierarchy_substrate(2)
    return triggered_perceptions(substrate, sensory, system, fixed_background=True)


@pytest.fixture(scope="module")
def enumerated(perceptions):
    return {x: with_concrete_relations(p) for x, p in perceptions.items()}


def _brute_richness(perception):
    return math.fsum(
        [perception.distinction_perception(d) for d in perception.ces.distinctions]
        + [perception.relation_perception(r) for r in perception._relations]
    )


# --- Richness (Eq. 13) ----------------------------------------------------------


def test_fixture_structures_have_relations_and_closed_form_summaries(perceptions):
    assert all(
        type(p.ces.relations) is AnalyticalRelations for p in perceptions.values()
    )
    assert max(p.ces.relations.num_relations() for p in perceptions.values()) > 100


def test_richness_matches_enumeration_of_relations(perceptions, enumerated):
    for stimulus, perception in perceptions.items():
        brute = _brute_richness(enumerated[stimulus])
        assert perception.richness == pytest.approx(brute, rel=1e-14, abs=1e-14)


def test_richness_does_not_enumerate_relations(perceptions, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("relations were enumerated")

    monkeypatch.setattr(AnalyticalRelations, "materialize", fail)
    for perception in perceptions.values():
        fresh = Perception(
            ces=perception.ces,
            triggered_tpm=perception.triggered_tpm,
            stimulus=perception.stimulus,
        )
        assert fresh.richness == perception.richness


def test_richness_is_the_sum_of_fold_perceptions(perceptions):
    """Eq. 14: richness as a sum over the Φ-folds of the distinctions."""
    for perception in perceptions.values():
        ces = perception.ces
        folds = math.fsum(
            perception.fold_perception(ces.fold([d])) for d in ces.distinctions
        )
        assert perception.richness == pytest.approx(folds, rel=1e-13, abs=1e-13)


def test_richness_of_an_enumerated_structure_uses_its_own_relations(enumerated):
    """A filtered relation set must not be replaced by the full one."""
    perception = max(enumerated.values(), key=lambda p: len(p.ces.relations))
    ces = perception.ces
    pairs = type(ces.relations)(r for r in ces.relations if len(r) <= 2)
    assert len(pairs) < len(ces.relations)
    filtered = Perception(
        ces=type(ces)(sia=ces.sia, distinctions=ces.distinctions, relations=pairs),
        triggered_tpm=perception.triggered_tpm,
        stimulus=perception.stimulus,
    )
    expected = math.fsum(
        [filtered.distinction_perception(d) for d in ces.distinctions]
        + [filtered.relation_perception(r) for r in pairs]
    )
    assert filtered.richness == pytest.approx(expected, rel=1e-13)
    assert filtered.richness < perception.richness


@skip_if_no_emd_backend
def test_richness_without_relations_is_that_of_the_distinctions():
    """IIT 3.0 has no relations. A perception can still be shown and plotted."""
    with pyphi.config.override(**presets.iit3):
        system = PerceptualSystem(
            examples.grid3_substrate(), system_indices=("B", "C"), sensory_indices=("A",)
        )
        perception = system.perceptions(tau=2, tau_clamp=1, parallel=False)[(1,)]
    distinctions = perception.ces.distinctions
    assert len(distinctions) == 3
    expected = math.fsum(map(perception.distinction_perception, distinctions))
    assert perception.richness == pytest.approx(expected, rel=1e-13)
    assert "Perceptual richness P" in str(perception)
    assert perception.plot().data


# --- Perceptual differentiation (Eq. 19) ----------------------------------------


def test_overlapping_fixture_shares_whole_structures(overlapping):
    structures = {id(p.ces) for p in overlapping.values()}
    assert len(structures) < len(overlapping)
    coefficients = {
        tuple(c.value for c in p.triggering_coefficients.values())
        for p in overlapping.values()
    }
    assert len(coefficients) == len(overlapping)


def test_perceptual_differentiation_matches_enumeration(perceptions, enumerated):
    stimuli = sorted(perceptions)
    for size in range(1, len(stimuli) + 1):
        for subset in itertools.combinations(stimuli, size):
            fast = Differentiation(tuple(perceptions[x] for x in subset))
            slow = Differentiation(tuple(enumerated[x] for x in subset))
            assert fast._pooled is not None
            assert slow._pooled is None
            assert fast.perceptual_differentiation == pytest.approx(
                slow.perceptual_differentiation, rel=1e-13, abs=1e-13
            )


def test_perceptual_differentiation_enumerates_only_shared_relations(
    perceptions, monkeypatch
):
    def fail(*args, **kwargs):
        raise AssertionError("relations were enumerated")

    monkeypatch.setattr(AnalyticalRelations, "materialize", fail)
    d = Differentiation(tuple(perceptions.values()))
    assert d.perceptual_differentiation > 0
    lower, upper = d.perceptual_differentiation_bounds
    assert lower <= upper


def test_structures_that_share_nothing_sum_their_richness():
    substrate, sensory, system = hierarchy_substrate(1)
    perceptions = triggered_perceptions(substrate, sensory, system)
    d = Differentiation(tuple(perceptions.values()))
    assert not d._pooled._shared
    total = math.fsum(p.richness for p in perceptions.values())
    assert d.perceptual_differentiation == total
    assert d.perceptual_differentiation_bounds == (total, total)


def _fail_to_list(*_args):
    raise AssertionError("the common relations were listed")


def test_the_same_structure_twice_counts_once(overlapping, monkeypatch):
    monkeypatch.setattr(_overlap, "relation_value_blocks", _fail_to_list)
    p = next(iter(overlapping.values()))
    assert Differentiation((p, p)).perceptual_differentiation == p.richness
    assert Differentiation((p, replace(p))).perceptual_differentiation == p.richness


def test_equal_bounds_are_the_perceptual_differentiation(overlapping, monkeypatch):
    # The first structure has the larger coefficient for every distinction.
    pair = (overlapping[(1, 0)], overlapping[(0, 0)])
    listed = Differentiation(pair).perceptual_differentiation
    monkeypatch.setattr("pyphi.matching.differentiation.FEW_ROWS", 0)
    monkeypatch.setattr(_overlap, "relation_value_blocks", _fail_to_list)
    assert Differentiation(pair).perceptual_differentiation == pytest.approx(
        listed, rel=1e-13
    )


def test_too_many_common_relations_raise_an_error(monkeypatch):
    """Two stimuli trigger one structure, each with some larger coefficients."""
    substrate, sensory, system = hierarchy_substrate(15)
    perceptions = triggered_perceptions(
        substrate, sensory, system, fixed_background=True
    )
    pair = (perceptions[(0, 1)], perceptions[(1, 1)])
    exact = Differentiation(pair).perceptual_differentiation

    monkeypatch.setattr("pyphi.matching.differentiation.FEW_ROWS", 0)
    monkeypatch.setattr(_overlap, "MAX_ROWS", 30)
    d = Differentiation(pair)
    with pytest.raises(WorkLimitExceeded, match="differentiation_bounds") as error:
        _ = d.perceptual_differentiation
    # One purview unit is common to all 5 distinctions, another to 3 of them and a
    # third to 2 of them: 26 + 4 + 1 terms.
    assert (error.value.required, error.value.limit) == (31, 30)
    lower, upper = d.perceptual_differentiation_bounds
    assert lower < exact < upper

    analysis = MatchingAnalysis(perceptions, dict.fromkeys(perceptions, 0.25))
    with pytest.raises(WorkLimitExceeded):
        analysis.exact_matching(k=2)
    with pytest.raises(WorkLimitExceeded):
        analysis.matching(seed=0, n_trials=8, k=4)


def test_perceptual_differentiation_does_not_depend_on_structure_order(overlapping):
    values = {
        Differentiation(tuple(order)).perceptual_differentiation
        for order in itertools.permutations(overlapping.values())
    }
    assert len(values) == 1


def test_bounds_bracket_perceptual_differentiation(perceptions, enumerated):
    stimuli = sorted(perceptions)
    for size in range(1, len(stimuli) + 1):
        for subset in itertools.combinations(stimuli, size):
            d = Differentiation(tuple(perceptions[x] for x in subset))
            exact = Differentiation(
                tuple(enumerated[x] for x in subset)
            ).perceptual_differentiation
            lower, upper = d.perceptual_differentiation_bounds
            slack = 1e-12 * max(1.0, exact)
            assert lower - slack <= exact <= upper + slack


def test_bounds_of_enumerated_structures_are_the_exact_value(enumerated):
    d = Differentiation(tuple(enumerated.values()))
    value = d.perceptual_differentiation
    assert d.perceptual_differentiation_bounds == (value, value)


def test_bounds_of_no_structures_are_zero():
    assert Differentiation(()).perceptual_differentiation_bounds == (0.0, 0.0)
    assert Differentiation(()).perceptual_differentiation == 0.0


# --- The shared-relation routines on synthetic incidence -------------------------


def _random_incidence(rng, n_distinctions, n_structures):
    present = rng.random((n_distinctions, n_structures)) < 0.75
    present[:, :2] |= ~present.any(axis=1, keepdims=True)
    density = np.where(present, rng.uniform(0.1, 2.0, (n_distinctions, 1)), 0.0)
    triggering = np.where(present, rng.uniform(0.0, 1.0, present.shape), 0.0)
    return present, density, triggering


def _brute_shared_relations(present, density, triggering):
    """``{subset: values by structure}`` for subsets held by >= 2 structures."""
    result = {}
    for subset in _subsets(len(present)):
        members = list(subset)
        held = present[members].all(axis=0)
        if held.sum() < 2:
            continue
        lowest = density[members].min(axis=0)
        mean = triggering[members].sum(axis=0) / len(members)
        result[subset] = np.where(held, lowest * mean, 0.0)
    return result


@pytest.mark.parametrize("limit", [2**18, 64])
def test_relation_value_blocks_list_every_shared_subset_once(limit, monkeypatch):
    # The small limit forces the rows to be split and continued separately.
    monkeypatch.setattr(_overlap, "_BLOCK_ELEMENTS", limit)
    rng = np.random.default_rng([SEED, 1])
    for n_distinctions, n_structures in [(2, 2), (5, 3), (9, 4), (11, 2), (12, 3)]:
        arrays = _random_incidence(rng, n_distinctions, n_structures)
        expected = _brute_shared_relations(*arrays)
        rows = np.concatenate(
            [
                np.zeros((0, n_structures)),
                *_overlap.relation_value_blocks(*arrays),
            ]
        )
        assert len(rows) == len(expected)
        assert _overlap.count_shared_relations(arrays[0]) == len(expected)
        reference = np.array(list(expected.values())).reshape(-1, n_structures)
        order = np.lexsort(rows.T)
        assert rows[order] == pytest.approx(
            reference[np.lexsort(reference.T)], rel=1e-14, abs=1e-15
        )


def test_relation_class_sums_match_enumeration_and_bound_the_maxima():
    rng = np.random.default_rng([SEED, 2])
    strict = 0
    for n_distinctions, n_structures in [(3, 2), (6, 3), (8, 4), (9, 3)]:
        present, density, triggering = _random_incidence(
            rng, n_distinctions, n_structures
        )
        classes: dict[tuple, dict] = {}
        for subset, values in _brute_shared_relations(
            present, density, triggering
        ).items():
            members = list(subset)
            held = tuple(np.flatnonzero(present[members].all(axis=0)).tolist())
            entry = classes.setdefault(held, {"sums": 0.0, "largest": 0.0, "upper": 0.0})
            entry["sums"] = entry["sums"] + values
            entry["largest"] += values.max()
            entry["upper"] += density[members].min(axis=0)[list(held)].max() * (
                triggering[members][:, list(held)].max(axis=1).sum() / len(members)
            )
        total, lower, upper = _overlap.relation_class_sums(present, density, triggering)
        assert total == pytest.approx(sum(e["sums"].sum() for e in classes.values()))
        assert lower == pytest.approx(sum(e["sums"].max() for e in classes.values()))
        assert upper == pytest.approx(sum(e["upper"] for e in classes.values()))
        largest = sum(e["largest"] for e in classes.values())
        assert lower <= largest * (1 + 1e-12)
        assert largest <= upper * (1 + 1e-12)
        strict += lower < largest * (1 - 1e-9) and largest < upper * (1 - 1e-9)
    # With unrelated coefficients no structure dominates, so both bounds are loose.
    assert strict >= 2


def test_class_bounds_coincide_when_one_structure_dominates():
    rng = np.random.default_rng([SEED, 3])
    present = np.ones((7, 3), dtype=bool)
    density = np.repeat(rng.uniform(0.1, 2.0, (7, 1)), 3, axis=1)
    weakest = rng.uniform(0.0, 0.3, 7)
    triggering = np.stack([weakest, weakest + 0.2, weakest + 0.5], axis=1)
    _total, lower, upper = _overlap.relation_class_sums(present, density, triggering)
    assert lower == pytest.approx(upper, rel=1e-13)
    largest = sum(
        v.max() for v in _brute_shared_relations(present, density, triggering).values()
    )
    assert lower == pytest.approx(largest, rel=1e-13)


@pytest.mark.parametrize("n_structures", [1, 2, 3, 6])
def test_union_relation_sum_matches_enumeration(n_structures):
    rng = np.random.default_rng([SEED, 4, n_structures])
    for n_distinctions in (2, 5, 10):
        densities = rng.uniform(0.1, 2.0, n_distinctions).tolist()
        masks = rng.integers(1, 2**n_structures, n_distinctions).tolist()
        expected = math.fsum(
            min(densities[i] for i in subset)
            for subset in _subsets(n_distinctions)
            if _common(masks, subset)
        )
        total = combinatorics.ScaledSum()
        _overlap.accumulate_union_relation_sum(
            total, densities, masks, 2**n_structures - 1
        )
        result = combinatorics.scaled_to_float(*total.result())
        assert result == pytest.approx(expected, rel=1e-14, abs=1e-15)


def _common(masks, subset) -> int:
    common = -1
    for i in subset:
        common &= masks[i]
    return common


class _SyntheticStructure:
    """What the shared-component routines read of a perception."""

    def __init__(self, instances):
        self._instances = tuple(instances)

    @property
    def richness(self):
        return _brute_perceptual_differentiation([self])


def _synthetic_structures(rng, n_structures, n_distinctions, atoms_of):
    pool = []
    for serial in range(n_distinctions):
        atoms = atoms_of(serial)
        pool.append(
            (
                serial,
                float(rng.uniform(0.1, 2.0)),
                atoms,
                int(rng.integers(len(atoms) + 1)),
            )
        )
    return [
        _SyntheticStructure(
            DistinctionInstance(
                distinction=serial,
                triggering=float(rng.uniform()),
                phi=phi,
                atoms=atoms,
                self_overlap=own,
            )
            for serial, phi, atoms, own in pool
            if rng.random() < 0.75
        )
        for _ in range(n_structures)
    ]


def _brute_perceptual_differentiation(structures):
    """Every distinction, self-relation and relation, at its largest value."""
    best: dict = {}

    def record(key, value):
        best[key] = max(best.get(key, 0.0), value)

    for structure in structures:
        instances = structure._instances
        for instance in instances:
            record(
                ("distinction", instance.distinction), instance.triggering * instance.phi
            )
            record(
                ("self-relation", instance.distinction),
                instance.triggering * instance.self_relation_phi,
            )
        for subset in _subsets(len(instances)):
            members = [instances[i] for i in subset]
            overlap = frozenset.intersection(*(m.atoms for m in members))
            if overlap:
                record(
                    frozenset(m.distinction for m in members),
                    len(overlap)
                    * min(m.density for m in members)
                    * math.fsum(m.triggering for m in members)
                    / len(members),
                )
    return math.fsum(best.values())


@pytest.mark.parametrize("layout", ["two units carried by all", "random units"])
def test_shared_components_on_synthetic_structures(layout):
    """Purview units that carry the same distinctions each count."""
    rng = np.random.default_rng([SEED, 5, len(layout)])
    for n_structures in (2, 3, 4):
        if layout == "random units":

            def atoms_of(serial):
                size = int(rng.integers(1, 4))
                return frozenset(rng.choice(4, size=size, replace=False).tolist())
        else:

            def atoms_of(serial):
                return frozenset({0, 1})

        structures = _synthetic_structures(rng, n_structures, 8, atoms_of)
        shared = _overlap.PooledStructures(structures, lambda serial: serial)  # pyright: ignore[reportArgumentType]
        assert shared._shared
        multiplicities = [m for _c, _v, m in shared.relation_blocks()]
        if layout == "two units carried by all":
            assert set(multiplicities) == {2}
        expected = _brute_perceptual_differentiation(structures)
        total = math.fsum(shared.richness)
        assert total - shared.excess() == pytest.approx(expected, rel=1e-13)
        lower, upper = shared.excess_bounds()
        assert total - upper <= expected * (1 + 1e-12)
        assert expected <= (total - lower) * (1 + 1e-12)


# --- Differentiation D (Eq. 16) --------------------------------------------------


def test_differentiation_matches_enumeration(perceptions, enumerated):
    stimuli = sorted(perceptions)
    for size in range(1, len(stimuli) + 1):
        for subset in itertools.combinations(stimuli, size):
            fast = Differentiation(tuple(perceptions[x] for x in subset))
            slow = Differentiation(tuple(enumerated[x] for x in subset))
            assert fast.differentiation == pytest.approx(slow.differentiation, rel=1e-13)


def test_differentiation_does_not_enumerate_relations(perceptions, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("relations were enumerated")

    monkeypatch.setattr(AnalyticalRelations, "materialize", fail)
    fresh = tuple(replace(perception) for perception in perceptions.values())
    d = Differentiation(fresh)
    assert d.differentiation >= max(float(p.ces.big_phi) for p in fresh)
    assert format_value(d.differentiation) in str(d)


def test_differentiation_of_enumerated_structures_uses_their_own_relations(enumerated):
    """Relations that were left out of the structures don't count."""
    perception = max(enumerated.values(), key=lambda p: len(p.ces.relations))
    ces = perception.ces
    pairs = type(ces.relations)(r for r in ces.relations if len(r) <= 2)
    assert len(pairs) < len(ces.relations)
    filtered = CauseEffectStructure(
        sia=ces.sia, distinctions=ces.distinctions, relations=pairs
    )
    d = Differentiation((replace(perception, ces=filtered),))
    assert d.differentiation == pytest.approx(float(filtered.big_phi), rel=1e-14)
    assert d.differentiation < 0.9 * float(ces.big_phi)
    assert format_value(d.differentiation) in str(d)


def test_differentiation_of_many_overlapping_structures(overlapping):
    """Sixteen structures cut from one: 65,535 intersections, never formed."""
    base = list(
        max(overlapping.values(), key=lambda p: len(p.ces.distinctions)).ces.distinctions
    )
    assert len(base) >= 6
    rng = np.random.default_rng(SEED)
    cuts = set()
    while len(cuts) < 16:
        cuts.add(
            frozenset(rng.choice(len(base), size=len(base) - 2, replace=False).tolist())
        )
    structures = [[base[i] for i in sorted(cut)] for cut in sorted(cuts, key=sorted)]
    # Brute force: every set of distinctions inside one structure, once.
    union = {}
    for structure in structures:
        for size in range(1, len(structure) + 1):
            for subset in itertools.combinations(structure, size):
                union[frozenset(id(d) for d in subset)] = subset
    terms = []
    for subset in union.values():
        if len(subset) == 1:
            (d,) = subset
            terms.append(float(d.phi))
            own = frozenset(d.cause.purview_units) & frozenset(d.effect.purview_units)
            terms.append(len(own) * float(d.phi) / len(d.purview_union))
            continue
        overlap = frozenset.intersection(*(frozenset(d.purview_union) for d in subset))
        terms.append(
            len(overlap) * min(float(d.phi) / len(d.purview_union) for d in subset)
        )
    expected = math.fsum(terms)
    whole = max(overlapping.values(), key=lambda p: len(p.ces.distinctions))
    d = Differentiation(
        tuple(
            replace(
                whole,
                ces=CauseEffectStructure(
                    sia=whole.ces.sia,
                    distinctions=ResolvedDistinctions(structure),
                    relations=AnalyticalRelations(ResolvedDistinctions(structure)),
                ),
            )
            for structure in structures
        )
    )
    assert d.differentiation == pytest.approx(expected, rel=1e-13)


def _structures_on_one_unit(*groups):
    """Structures of distinctions with φ = 1 whose only purview unit is the same.

    Every subset of two or more distinctions is then a relation with φ = 1, so a
    structure of n distinctions has 2ⁿ − n − 1 relations.
    """
    structures = [
        _SyntheticStructure(
            DistinctionInstance(
                distinction=serial,
                triggering=1.0,
                phi=1.0,
                atoms=frozenset({0}),
                self_overlap=0,
            )
            for serial in group
        )
        for group in groups
    ]
    return _overlap.PooledStructures(structures, lambda serial: serial)  # pyright: ignore[reportArgumentType]


def test_differentiation_counts_common_relations_once():
    relations = 2 * (2**12 - 13) - (2**8 - 9)
    structures = _structures_on_one_unit(range(12), range(4, 16))
    assert structures.differentiation() == 16 + relations


def test_differentiation_beyond_the_floating_point_range_is_infinite():
    # Each structure has about 2**1100 relations, and they share 2**1050.
    structures = _structures_on_one_unit(range(1100), range(50, 1150))
    assert structures.differentiation() == math.inf


def _perceptions_of(rule, *, n_sensory):
    """The perceptions of a system, where ``rule`` gives Pr(ON) for each state."""
    states = list(all_states(len(rule((0,) * 10))))
    substrate = pyphi.Substrate(np.array([rule(state) for state in states]))
    units = substrate.unit_indices
    system = PerceptualSystem(
        substrate,
        system_indices=units[n_sensory:],
        sensory_indices=units[:n_sensory],
    )
    with pyphi.config.override(**presets.iit4_2026, progress_bars=False):
        return system.perceptions(tau=1, tau_clamp=1)


def test_opposite_states_of_a_unit_do_not_overlap():
    """B copies A, and A does the opposite of B.

    So the cause and the effect of a distinction can have a unit in common in opposite
    states, which isn't an overlap. D of one structure is still its Φ.
    """

    def rule(state):
        x, a, b, *_ = state
        return [0.5, 0.1 + 0.6 * (1 - b) + 0.2 * x, 0.1 + 0.8 * a]

    perception = _perceptions_of(rule, n_sensory=1)[0,]
    ces = perception.ces
    cause, effect = ces.distinctions[0].cause, ces.distinctions[0].effect
    assert cause.purview == effect.purview
    assert cause.specified_state != effect.specified_state
    assert Differentiation((perception,)).differentiation == pytest.approx(
        float(ces.big_phi), rel=1e-13
    )


# --- Exact matching (Eq. 21) -----------------------------------------------------


def _expectations_by_enumeration(perceptions, distribution, length):
    """E[D_p] over every sequence of ``length`` stimuli, by enumeration."""
    stimuli = sorted(perceptions)
    cache = {}

    def differentiation(sequence):
        key = frozenset(sequence)
        if key not in cache:
            cache[key] = Differentiation(
                tuple(perceptions[s] for s in sorted(key))
            ).perceptual_differentiation
        return cache[key]

    return math.fsum(
        math.prod(distribution.get(s, 0.0) for s in sequence) * differentiation(sequence)
        for sequence in itertools.product(stimuli, repeat=length)
    )


@pytest.fixture(scope="module")
def world(perceptions):
    stimuli = sorted(perceptions)
    probabilities = np.random.default_rng(SEED).dirichlet(np.ones(len(stimuli)))
    return dict(zip(stimuli, probabilities.tolist(), strict=True))


@pytest.mark.parametrize("relations", ["closed form", "enumerated"])
def test_exact_matching_matches_enumeration_of_all_sequences(
    perceptions, enumerated, world, relations
):
    structures = perceptions if relations == "closed form" else enumerated
    analysis = MatchingAnalysis(perceptions=structures, world_distribution=world)
    for k in range(1, 5):
        expected_world = _expectations_by_enumeration(enumerated, world, k)
        expected_noise = _expectations_by_enumeration(
            enumerated, analysis.noise_distribution, k
        )
        result = analysis.exact_matching(k=k)
        assert result.world_differentiation == pytest.approx(expected_world, rel=1e-13)
        assert result.noise_differentiation == pytest.approx(expected_noise, rel=1e-13)
        assert result.value == pytest.approx(
            expected_world - expected_noise, abs=1e-13 * expected_noise
        )
        assert result.window_length is None
        assert result.gap_by_length is None
        assert (result.seed, result.n_trials, result.standard_error) == (None, 0, 0.0)


def test_exact_matching_with_impossible_stimuli(perceptions, enumerated):
    stimuli = sorted(perceptions)
    world = {stimuli[0]: 0.25, stimuli[-1]: 0.75}
    analysis = MatchingAnalysis(perceptions=perceptions, world_distribution=world)
    result = analysis.exact_matching(k=3)
    expected = _expectations_by_enumeration(enumerated, world, 3)
    assert result.world_differentiation == pytest.approx(expected, rel=1e-13)


def test_exact_matching_over_window_lengths(perceptions, enumerated, world):
    analysis = MatchingAnalysis(perceptions=perceptions, world_distribution=world)
    result = analysis.exact_matching(k=4, subsequence_max=True)
    gaps = {
        length: _expectations_by_enumeration(enumerated, world, length)
        - _expectations_by_enumeration(enumerated, analysis.noise_distribution, length)
        for length in range(2, 5)
    }
    assert result.gap_by_length == pytest.approx(gaps, abs=1e-12)
    assert result.window_length == max(gaps, key=gaps.__getitem__)
    assert result.value == result.gap_by_length[result.window_length]
    assert result.value == pytest.approx(
        result.world_differentiation - result.noise_differentiation
    )
    assert result.to_dict()["gap_by_length"] == result.gap_by_length


def test_exact_matching_of_noise_is_zero_and_resolves_to_the_shortest(perceptions):
    uniform = dict.fromkeys(perceptions, 1 / len(perceptions))
    analysis = MatchingAnalysis(perceptions, uniform)
    result = analysis.exact_matching(k=5, subsequence_max=True)
    assert result.gap_by_length == {2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
    assert result.window_length == 2
    assert result.value == 0.0


def test_exact_matching_arguments(perceptions, world):
    analysis = MatchingAnalysis(perceptions=perceptions, world_distribution=world)
    with pytest.raises(ValueError, match="k must be at least 1"):
        analysis.exact_matching(k=0)
    with pytest.raises(TypeError, match="k must be an integer"):
        analysis.exact_matching(k=2.0)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="subsequence_max requires k >= 2"):
        analysis.exact_matching(k=1, subsequence_max=True)
    assert analysis.exact_matching(k=np.int64(3)) == analysis.exact_matching(k=3)


@pytest.mark.parametrize("again", ["the same object", "an equal object"])
def test_one_structure_listed_under_two_stimuli(perceptions, again, monkeypatch):
    """The stimuli of a shared structure pool their probability."""
    monkeypatch.setattr(_overlap, "relation_value_blocks", _fail_to_list)
    stimuli = sorted(perceptions)
    first, second = perceptions[stimuli[0]], perceptions[stimuli[1]]
    third = second if again == "the same object" else replace(second)
    pooled = MatchingAnalysis(
        perceptions={(0,): first, (1,): second, (2,): third},
        world_distribution={(0,): 0.5, (1,): 0.2, (2,): 0.3},
    ).exact_matching(k=3)
    direct = expected_differentiation(
        *Differentiation((first, second))._value_blocks()[1:],
        [[0.5, 0.5], [1 / 3, 2 / 3]],
        [3],
    )
    order = sorted((first, second), key=lambda p: p.stimulus)
    assert order == [first, second]
    assert pooled.world_differentiation == pytest.approx(direct[0, 0], rel=1e-13)
    assert pooled.noise_differentiation == pytest.approx(direct[1, 0], rel=1e-13)


def test_matching_counts_relations_over_every_unit_of_their_purview():
    """In a system of equal units, a relation has the same value on each of them."""

    def rule(state):
        x, y, a, b, c, *_ = state
        inputs = a + b + c - 0.5
        return [0.5, 0.5, *(1 / (1 + np.exp(-inputs - d)) for d in (2 * x + y, 0, 0))]

    perceptions = _perceptions_of(rule, n_sensory=2)
    concrete = {x: with_concrete_relations(p) for x, p in perceptions.items()}
    analysis = MatchingAnalysis(perceptions, {(1, 0): 0.5, (1, 1): 0.5})
    exact = analysis.exact_matching(k=3)
    expected_world, expected_noise = (
        _expectations_by_enumeration(concrete, distribution, 3)
        for distribution in (analysis.world_distribution, analysis.noise_distribution)
    )
    assert exact.world_differentiation == pytest.approx(expected_world, rel=1e-13)
    assert exact.noise_differentiation == pytest.approx(expected_noise, rel=1e-13)
    sampled = analysis.matching(k=3, n_trials=5000, seed=0)
    assert abs(sampled.value - exact.value) < 3 * sampled.standard_error


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_monte_carlo_matching_converges_to_exact_matching(overlapping, seed):
    """The sampled estimate lies within its standard error of the exact value."""
    stimuli = sorted(overlapping)
    probabilities = np.random.default_rng([SEED, seed]).dirichlet(np.ones(len(stimuli)))
    analysis = MatchingAnalysis(
        perceptions=overlapping,
        world_distribution=dict(zip(stimuli, probabilities.tolist(), strict=True)),
    )
    exact = analysis.exact_matching(k=4)
    errors = []
    for n_trials in (200, 3200):
        sampled = analysis.matching(seed=seed, n_trials=n_trials, k=4)
        assert abs(sampled.value - exact.value) < 3 * sampled.standard_error
        errors.append(sampled.standard_error)
    # Sixteen times the trials: a quarter of the standard error.
    assert errors[1] < 0.4 * errors[0]


def test_largest_sampled_window_gap_is_biased_above_the_exact_maximum(overlapping):
    """The maximum over lengths of sampled gaps overshoots; the exact one cannot."""
    uniform = dict.fromkeys(overlapping, 1 / len(overlapping))
    stimuli = sorted(overlapping)
    world = dict(uniform)
    world[stimuli[0]] += 0.05
    world[stimuli[-1]] -= 0.05
    analysis = MatchingAnalysis(perceptions=overlapping, world_distribution=world)
    exact = analysis.exact_matching(k=4, subsequence_max=True)
    sampled = [
        analysis.matching(seed=s, n_trials=8, k=4, subsequence_max=True).value
        for s in range(200)
    ]
    standard_error = np.std(sampled, ddof=1) / np.sqrt(len(sampled))
    assert np.mean(sampled) - exact.value > 3 * standard_error
    full = [analysis.matching(seed=s, n_trials=8, k=4).value for s in range(200)]
    exact_full = analysis.exact_matching(k=4).value
    assert abs(np.mean(full) - exact_full) < 3 * np.std(full, ddof=1) / np.sqrt(200)


def test_expected_noise_differentiation_approaches_that_of_all_stimuli(overlapping):
    """Eq. 22: long noise sequences contain every stimulus."""
    uniform = dict.fromkeys(overlapping, 1 / len(overlapping))
    everything = Differentiation(tuple(overlapping.values())).perceptual_differentiation
    analysis = MatchingAnalysis(overlapping, uniform)
    result = analysis.exact_matching(k=400)
    assert result.noise_differentiation == pytest.approx(everything, rel=1e-12)
    single = analysis.exact_matching(k=1)
    mean_richness = np.mean([p.richness for p in overlapping.values()])
    assert single.noise_differentiation == pytest.approx(mean_richness, rel=1e-13)


def _brute_expected_differentiation(probabilities, components, length):
    """Neon's oracle: enumerate all sequences over synthetic components."""
    total = []
    for sequence in itertools.product(range(len(probabilities)), repeat=length):
        weight = math.prod(probabilities[s] for s in sequence)
        occurring = set(sequence)
        total.append(
            weight
            * math.fsum(
                max((values.get(s, 0.0) for s in occurring), default=0.0)
                for values in components
            )
        )
    return math.fsum(total)


def _synthetic_components(rng, m):
    """Random components of ``m`` structures, their richness, and the shared ones."""
    components = [
        {
            int(s): float(rng.uniform(0.01, 2.0))
            for s in rng.choice(m, size=int(rng.integers(1, m + 1)), replace=False)
        }
        for _ in range(int(rng.integers(5, 25)))
    ]
    richness = [math.fsum(values.get(s, 0.0) for values in components) for s in range(m)]
    blocks = [
        (np.array(list(values)), np.array([list(values.values())]), 1)
        for values in components
        if len(values) > 1
    ]
    return components, richness, blocks


@pytest.mark.parametrize("m", [3, 8, 9, 70])
def test_differentiation_of_sets_on_synthetic_components(m):
    rng = np.random.default_rng([SEED, m])
    components, richness, blocks = _synthetic_components(rng, m)
    held = rng.random((2, 20, m)) < 0.4
    result = differentiation_of_sets(richness, blocks, held)
    assert result.shape == (2, 20)
    for position in np.ndindex(result.shape):
        inside = np.flatnonzero(held[position]).tolist()
        expected = math.fsum(
            max((values.get(s, 0.0) for s in inside), default=0.0)
            for values in components
        )
        assert result[position] == pytest.approx(expected, rel=1e-13)


def test_expected_differentiation_on_synthetic_components():
    rng = np.random.default_rng(SEED)
    for _ in range(30):
        m = int(rng.integers(3, 6))
        probabilities = rng.dirichlet(np.ones(m))
        components, richness, blocks = _synthetic_components(rng, m)
        lengths = [1, 2, 3, 4]
        result = expected_differentiation(richness, blocks, probabilities, lengths)
        for length, value in zip(lengths, result, strict=True):
            expected = _brute_expected_differentiation(probabilities, components, length)
            assert value == pytest.approx(expected, rel=1e-13)


def test_expected_differentiation_at_the_scale_of_the_paper():
    """256 stimuli, window lengths 2 to 20: 256**20 sequences, never formed."""
    rng = np.random.default_rng(SEED)
    m = 256
    probabilities = rng.dirichlet(np.ones(m))
    richness = rng.uniform(1.0, 20.0, m)
    columns = np.array([rng.choice(m, size=4, replace=False) for _ in range(500)])
    values = rng.uniform(0.01, 1.0, (500, 4))
    lengths = np.arange(2, 21)
    result = expected_differentiation(
        richness, [(columns, values, 1)], probabilities, lengths
    )
    assert result.shape == (19,)
    assert np.all(np.diff(result) > 0)
    # For one length, estimate by sampling sequences what the occurring structures
    # share, and subtract it from the expected sum of their richness.
    shared = []
    for sequence in rng.choice(m, size=(2000, 5), p=probabilities):
        present = np.where(np.isin(columns, sequence), values, 0.0)
        shared.append((present.sum(axis=1) - present.max(axis=1)).sum())
    standard_error = np.std(shared, ddof=1) / np.sqrt(len(shared))
    assert np.mean(shared) > 20 * standard_error
    separate = richness @ (1 - (1 - probabilities) ** 5)
    assert abs(separate - np.mean(shared) - result[3]) < 4 * standard_error


# --- PerceptualSystem ------------------------------------------------------------


def test_perceptual_system_unfolds_the_structure_of_every_stimulus():
    substrate, sensory, system = hierarchy_substrate(2)
    reference = triggered_perceptions(substrate, sensory, system, tau=3, tau_clamp=3)
    ps = PerceptualSystem(substrate, system_indices=system, sensory_indices=sensory)
    with pyphi.config.override(**presets.iit4_2026):
        perceptions = ps.perceptions(tau=3, tau_clamp=3)
    assert list(perceptions) == list(reference)
    for stimulus, perception in perceptions.items():
        assert perception.stimulus == stimulus
        assert perception.richness == pytest.approx(reference[stimulus].richness)
