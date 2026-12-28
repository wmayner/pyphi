"""Check the proof that a pair has a partition with φ = 0, and which is the first."""

from __future__ import annotations

import itertools
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _dependence
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _mechanism_mip as mip
from pyphi.formalism.iit4 import _product_bounds as pb
from pyphi.formalism.iit4 import _separable_mip
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.partition import all_joint_partitions
from pyphi.warnings import MechanismFallbackWarning
from test.conftest import IIT_4_CONFIG
from test.formalism.search_results import mip_summary

# ---- helpers ----


def _driver_table(sources: int, targets: int) -> np.ndarray:
    """Give each target one source, with the sources used in turn."""
    n = max(sources, targets)
    table = np.full((1 << n, n), 0.5)
    x = (np.arange(1 << n)[:, None] >> (np.arange(targets)[None, :] % sources)) & 1
    table[:, :targets] = np.where(x, 0.625, 0.125)
    return table


def _drivers(sources: int, targets: int) -> Substrate:
    """Give each target one source."""
    return Substrate(_driver_table(sources, targets))


def _gated_drivers(sources: int, targets: int) -> Substrate:
    """Give each target one source, or every source while one more unit is on.

    That unit is the last one, and it copies itself.
    """
    off = _driver_table(sources, targets)
    on = off.copy()
    odd = np.bitwise_count(np.arange(len(on))) % 2
    on[:, :targets] += 0.0625 * odd[:, None]
    gate = np.repeat([0.0, 1.0], len(off))
    return Substrate(np.column_stack([np.concatenate([off, on]), gate]))


def _flat(n: int, on: float) -> Substrate:
    """Make every unit independent of the others and of itself."""
    return Substrate(np.full((1 << n, n), on))


def _pair(direction: Direction, sources: int, targets: int) -> tuple:
    """Return a mechanism and a purview with these numbers of units."""
    sizes = (targets, sources) if direction == Direction.CAUSE else (sources, targets)
    return tuple(tuple(range(size)) for size in sizes)


def _off_state(system: System, direction: Direction, mechanism, purview):
    """Return the specified state in which every purview unit is off."""
    specification = system.intrinsic_specification(
        direction,
        mechanism,
        purview,
        specification_measure=generalized_intrinsic_difference,
    )
    return next(tie for tie in specification.ties if not any(tie.state))


@pytest.fixture
def no_fallback():
    """Fail if a search gives up and enumerates the partitions."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", MechanismFallbackWarning)
        yield


def _xor_ring_substrate(
    n: int, *, eps: float = 0.1, sparse_cm: bool = False
) -> Substrate:
    """Build the n-unit 3-input noisy XOR ring from GitHub issue #161."""
    states = np.arange(1 << n, dtype=np.intp)
    bits = (states[:, None] >> np.arange(n, dtype=np.intp)[None, :]) & 1
    tpm = np.empty((1 << n, n), dtype=np.float64)
    cm = np.zeros((n, n), dtype=int) if sparse_cm else np.ones((n, n), dtype=int)
    for i in range(n):
        prev_u, next_u = (i - 1) % n, (i + 1) % n
        parity = bits[:, prev_u] ^ bits[:, i] ^ bits[:, next_u]
        tpm[:, i] = np.where(parity == 1, 1.0 - eps, eps)
        if sparse_cm:
            cm[prev_u, i] = cm[i, i] = cm[next_u, i] = 1
    return Substrate(tpm, cm=cm)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize(
    ("m", "p"), [(2, 2), (2, 3), (3, 2), (3, 3), (2, 5), (5, 2), (4, 4), (4, 5), (5, 4)]
)
def test_certificate_agrees_with_every_partition(m: int, p: int, direction) -> None:
    """Compare with every partition, for all or many patterns of dependence."""
    mechanism, purview = tuple(range(m)), tuple(range(p))
    partitions = list(all_joint_partitions(mechanism, purview))
    table = mip.joint_partition_table(m, p)
    s, t = (p, m) if direction == Direction.CAUSE else (m, p)
    kept = table.purview_of if direction == Direction.CAUSE else table.mechanism_of
    # The sources that each target depends on, as a bitmask.
    patterns = list(itertools.islice(itertools.product(range(1 << s), repeat=t), 600))
    if len(patterns) == 600:
        rng = np.random.default_rng(m * 10 + p)
        dense = rng.integers(1 << s, size=(150, t))
        sparse = dense & rng.integers(1 << s, size=(150, t))
        patterns = [*dense, *sparse, *(sparse & rng.integers(1 << s, size=(150, t)))]
    seen = set()
    for pattern in patterns:
        needed = np.asarray(pattern)[:, None]
        factors = np.where((np.arange(1 << s) & needed) == needed, 0.5, 0.25)
        values = _kernels.MechanismFactors(factors, 0.5, 0.5**t, None)
        zero = np.flatnonzero(((kept & needed.T) == needed.T).all(axis=1))
        for stop in (True, False):
            certificate = pb.certify_zero_tie_family(
                values, direction, mechanism, purview, ("PHI",), shortcircuit=stop
            )
            # A complete search also needs the margin, and so a second partition.
            assert (certificate is not None) == (len(zero) >= (1 if stop else 2))
            if certificate is not None:
                first = pb.first_component_preserving_partition(
                    mechanism, purview, certificate.components or ()
                )
                assert first == partitions[zero[0]]
        seen.add(min(len(zero), 2))
    assert seen == {0, 1, 2}


def test_zero_tie_certificate_with_rounded_intact_product() -> None:
    """Verify the complete effect family when the intact product rounds."""
    # Here the intact product of three binary64 factors rounds.
    # On a 7-unit XOR ring, mechanism (0..6) -> purview (0, 1, 2) uses sources
    # {6, 0, 1, 2, 3}, leaving 2 free mechanism units {4, 5}: 2^2 - 1 = 3 exact
    # zero ties in a single component with no free purview.
    sub = _xor_ring_substrate(7, eps=0.1, sparse_cm=True)
    state = (0,) * 7
    with (
        IIT_4_CONFIG,
        config.override(precision=13, parallel=False, progress_bars=False),
    ):
        sys_obj = System(sub, state)
        m, z = tuple(range(7)), (0, 1, 2)
        spec = sys_obj.intrinsic_specification(
            Direction.EFFECT,
            m,
            z,
            specification_measure=generalized_intrinsic_difference,
        )
        st = spec.ties[0]
        rep = sys_obj.repertoire(Direction.EFFECT, m, z)
        vals = mip.mechanism_factors(
            sys_obj, Direction.EFFECT, m, z, tuple(st.state), rep
        )
        replay = mip.scores.Replay(
            sys_obj,
            {Direction.EFFECT: tuple(st.state)},
            pair=(m, z),
            selectivity=vals.selectivity,
        )
        counts = replay.laws[0].binary_counts
        assert not pb._exact_intact_product(vals.factors[:, -1], float(vals.probability))
        # Without counts, certification declines.
        assert (
            pb.certify_zero_tie_family(
                vals, Direction.EFFECT, m, z, mip._strategy(), shortcircuit=False
            )
            is None
        )
        # The exact counts certify every component-preserving partition.
        cert = pb.certify_zero_tie_family(
            vals,
            Direction.EFFECT,
            m,
            z,
            mip._strategy(),
            shortcircuit=False,
            counts=counts,
        )
        assert cert is not None and not cert.single_prefix_stop
        assert cert.components is not None and len(cert.components) == 1

        # Exact parity against disabled kernels!
        with config.override(shortcircuit_sia=False):
            with _kernels.disabled():
                ref = sys_obj.find_mip(Direction.EFFECT, m, z, state=st)
            pending = mip._pending_from_zero_cert(cert, m, z, sys_obj.unit_labels)
            sel = pending.to_selection()
            assert sel is not None
            got = mip._evaluate_selection(
                sys_obj,
                st,
                Direction.EFFECT,
                m,
                z,
                rep,
                generalized_intrinsic_difference,
                sel,
            )
            assert got is not None
            assert got.phi == ref.phi == 0.0
            assert got.partition == ref.partition
            assert got.partition_margin == ref.partition_margin == 0.0
            assert len(got.partition_ties) == len(ref.partition_ties) == 1


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize(
    ("build", "stop"),
    [
        (lambda: _flat(4, 0.3), False),
        (lambda: _drivers(4, 3), False),
        (lambda: _drivers(4, 3), True),
    ],
    ids=["flat", "drivers", "drivers-stop"],
)
def test_search_with_certificate_matches_every_partition(
    build, stop, direction, monkeypatch
) -> None:
    """Search a pair that is small enough to evaluate all of its partitions."""
    monkeypatch.setattr(mip, "SEARCH_ABOVE_PARTITIONS", 0)
    monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 1)
    certificates = []
    certify = pb.certify_zero_tie_family

    def record(*args, **kwargs):
        certificates.append(certify(*args, **kwargs))
        return certificates[-1]

    monkeypatch.setattr(pb, "certify_zero_tie_family", record)
    with IIT_4_CONFIG, config.override(shortcircuit_sia=stop, parallel=False):
        system = System(build(), (0,) * 4)
        pair = (direction, *_pair(direction, 4, 3))
        with _kernels.disabled():
            reference = system.find_mip(*pair)
        assert not certificates
        found = system.find_mip(*pair)
    assert any(certificates)
    assert mip_summary(found) == mip_summary(reference)
    assert found.phi == 0
    assert found.partition_margin == (None if stop else 0)


# ---- pairs with too many partitions to evaluate ----


@pytest.mark.parametrize(
    ("build", "direction", "sources"),
    [
        (lambda: _drivers(16, 4), Direction.CAUSE, 16),
        (lambda: _flat(11, 0.3), Direction.CAUSE, 11),
        (lambda: _flat(11, 0.3), Direction.EFFECT, 11),
    ],
    ids=["drivers", "flat-cause", "flat-effect"],
)
@pytest.mark.usefixtures("no_fallback")
def test_reducible_large_pair_has_one_partition(build, direction, sources) -> None:
    """One partition shows that φ = 0, although hundreds of millions do."""
    with IIT_4_CONFIG, config.override(parallel=False):
        system = System(build(), (0,) * sources)
        pair = _pair(direction, sources, 4)
        state = _off_state(system, direction, *pair)
        found = []
        for precision, stop in itertools.product((6, 13), (True, False)):
            with config.override(precision=precision, shortcircuit_sia=stop):
                result = system.find_mip(direction, *pair, state=state)
            assert result.phi == result.signed_phi == 0
            assert result.partition_ties == (result,)
            assert result.partition_margin == (None if stop else 0)
            found.append(result.partition)
    # Every search reports the first partition with φ = 0.
    assert found == found[:1] * 4


@pytest.mark.parametrize(
    ("s", "t", "preset"), [(11, 12, "iit4_2023"), (15, 16, "iit4_2026")]
)
@pytest.mark.usefixtures("no_fallback")
def test_first_partition_isolates_the_last_target_with_its_own_source(
    s: int, t: int, preset: str
) -> None:
    pair = _pair(Direction.CAUSE, s, t)
    with config.override(**getattr(presets, preset), precision=13, parallel=False):
        system = System(_drivers(s, t), (0,) * t)
        state = _off_state(system, Direction.CAUSE, *pair)
        result = system.find_mip(Direction.CAUSE, *pair, state=state)
    assert result.phi == 0
    assert result.partition_margin is None
    # The first and last targets share the first source.
    alone = t - s
    assert result.partition[0].mechanism == result.partition[0].purview == (alone,)


@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.usefixtures("no_fallback")
def test_states_with_the_same_probabilities_share_one_search(monkeypatch, stop):
    searches = 0
    original = mip._select_pending

    def counted(*args, **kwargs):
        nonlocal searches
        searches += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mip, "_select_pending", counted)
    # The transition probabilities settle this pair without a search.
    monkeypatch.setattr(_dependence, "applies", lambda _: False)
    with IIT_4_CONFIG, config.override(shortcircuit_sia=stop, parallel=False):
        m, z = _pair(Direction.CAUSE, 11, 4)
        system = System(_gated_drivers(11, 4), (0,) * 12, subset=z)
        result = system.find_mice(Direction.CAUSE, m, purviews=[z])
        assert searches == 1
        reference = system.find_mip(Direction.CAUSE, m, z)
        assert searches == 2
        assert len(result.state_ties) == 128
        assert mip_summary(result.ria) == mip_summary(reference)
        for peer in result.ria.state_ties:
            assert peer.phi == 0
            assert peer.partition_ties == (peer,)
            assert peer.partition_margin == (None if stop else 0)
        last = result.ria.state_ties[-1]
        alone = system.find_mip(Direction.CAUSE, m, z, state=last.specified_state)
        assert alone.partition == last.partition


def test_shared_selection_requires_identical_inputs_and_scalars(monkeypatch):
    m, z = _pair(Direction.CAUSE, 11, 4)
    direction = Direction.CAUSE
    with IIT_4_CONFIG, config.override(shortcircuit_sia=False, parallel=False):
        system = System(_drivers(11, 4), (0,) * 11)
        spec = system.intrinsic_specification(
            direction, m, z, specification_measure=generalized_intrinsic_difference
        )
        states = spec.ties[:2]
        rep = system.repertoire(direction, m, z)

        def shared(repertoire):
            return mip.shared_zero_selection(system, direction, m, z, states, repertoire)

        assert shared(rep) is not None
        changed = rep.copy()
        index = tuple(states[1].state)
        changed.squeeze()[index] = np.nextafter(changed.squeeze()[index], 1.0)
        assert shared(changed) is None

        original = mip.ra.checked_forward_probability

        def adjusted(*args):
            value = original(*args)
            return float(np.nextafter(value, 1.0)) if args[-1] == index else value

        with monkeypatch.context() as patch:
            patch.setattr(mip.ra, "checked_forward_probability", adjusted)
            assert shared(rep) is None

        # A changed input can affect a single counterfactual entry while
        # the two specified states retain identical unpartitioned values.
        source = next(i for i in z if states[0].state[i] != states[1].state[i])
        tables = _kernels.factor_tables(system)
        likelihood = tables.cause_likelihood(0).copy()
        idx = [1] * likelihood.ndim
        idx[tables.cause_inputs[0].index(source)] = 0
        likelihood[tuple(idx)] = np.nextafter(likelihood[tuple(idx)], 1.0)
        read = tables.cause_likelihood
        monkeypatch.setattr(
            tables, "cause_likelihood", lambda u: likelihood if u == 0 else read(u)
        )
        assert shared(rep) is None


def test_smallest_loss_contradicts_a_certificate(monkeypatch):
    """Discard a certified φ of zero if the evaluation gives any loss at all."""
    pair = (0, 1), (0, 1)
    certificate = pb.ZeroTieCertificate(components=None, single_prefix_stop=False)
    selection = mip._pending_from_zero_cert(certificate, *pair, None).to_selection()
    evaluated = SimpleNamespace(partition=None, signed_phi=np.nextafter(0.0, 1.0))
    monkeypatch.setattr(mip, "evaluate_partition", lambda *_a, **_kw: evaluated)
    with IIT_4_CONFIG, pytest.warns(RuntimeWarning, match="factor tables"):
        result = mip._evaluate_selection(
            None, None, Direction.CAUSE, *pair, None, None, selection
        )
    assert result is None
