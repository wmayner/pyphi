"""Golden regression tests.

Each test parameterization computes a captured set of values for a fixture and
asserts they match the stored expected values. The format is independent of
``pyphi.serialize`` so that fixtures survive any future serialization rewrite.

Regenerate fixtures after intentional formula changes::

    uv run pytest test/integration/test_golden_regression.py --regenerate-golden

Regenerate just one::

    uv run pytest test/integration/test_golden_regression.py --regenerate-golden -k <name>
"""

from __future__ import annotations

import pytest

from pyphi.direction import Direction
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.system import System
from test.golden import ALL_FIXTURES
from test.golden import GoldenFixture
from test.golden.compare import assert_matches_golden
from test.golden.compute import compute_all_layers
from test.golden.fixture import store_fixture


@pytest.mark.golden
@pytest.mark.parametrize("fixture", ALL_FIXTURES, ids=lambda f: f.name)
def test_golden_regression(
    fixture: GoldenFixture, request: pytest.FixtureRequest
) -> None:
    """Compute fixture values and assert they match stored golden data."""
    regenerate = request.config.getoption("--regenerate-golden")

    with fixture.config_context():
        structured, arrays = compute_all_layers(fixture)

    if regenerate:
        commit = _current_commit_hash()
        store_fixture(fixture, structured, arrays, generated_from_commit=commit)
        pytest.skip(f"Regenerated golden data for {fixture.name}")

    assert_matches_golden(fixture, structured, arrays)


# ============== Coverage guardrails ==============


def test_canonical_iit3_preset_is_exercised() -> None:
    """At least one golden fixture must exercise the canonical IIT 3.0 preset.

    Without this guardrail, a future config rename or default change could
    silently remove EMD CES distance coverage from regression testing — which
    is exactly how the EMD path went unmaintained from 2023 through 2026.
    """
    from pyphi.conf import presets

    canonical = presets.iit3["iit"]
    matching = [
        f
        for f in ALL_FIXTURES
        if isinstance(f.config_overrides.get("iit"), type(canonical))
        and f.config_overrides["iit"].version == canonical.version
        and f.config_overrides["iit"].ces_measure == canonical.ces_measure
        and f.config_overrides["iit"].mechanism_phi_measure
        == canonical.mechanism_phi_measure
    ]
    assert matching, (
        "No fixture in ALL_FIXTURES exercises the canonical IIT 3.0 preset "
        f"(version={canonical.version}, ces_measure={canonical.ces_measure}, "
        f"mechanism_phi_measure={canonical.mechanism_phi_measure}). The "
        "EMD CES distance code path will go unmaintained again without at "
        "least one fixture covering it."
    )


# ============== Helpers ==============


def _load_canonical(name: str) -> dict:
    """Load a canonical-reference JSON from test/data/iit3-canonical/."""
    import json
    from pathlib import Path

    return json.loads(Path(f"test/data/iit3-canonical/{name}.json").read_text())


def _load_fixture(name: str) -> dict:
    """Load a stored golden fixture JSON from test/data/golden/v1/."""
    import json
    from pathlib import Path

    return json.loads(Path(f"test/data/golden/v1/{name}.json").read_text())


def test_goldens_exercise_ties_and_nontrivial_system_normalization():
    names = {fixture.name for fixture in ALL_FIXTURES}
    assert names >= {
        "nor_nand_ties_iit4_2023",
        "nor_nand_tied_partitions_iit4_2023",
        "logistic3_k8_iit4_2026",
    }
    tied = _load_fixture("nor_nand_ties_iit4_2023")
    assert tied["sia"]["system_state"]["cause"] == [[0, 1], [1, 0]]
    assert tied["sia"]["selected_state"]["cause"] == [0, 1]
    assert tied["sia"]["phi"] == 1.0
    assert any(len(mip["state_ties"]) > 1 for mip in tied["mechanism_mips"])

    # Partitions tie only if φ > 0. If φ is 0, one of them is reported.
    for name in ("nor_nand_ties_iit4_2023", "nor_nand_tied_partitions_iit4_2023"):
        counts = {
            (mip["phi"] > 0, len(state["partition_ties"]))
            for mip in _load_fixture(name)["mechanism_mips"]
            for state in mip["state_ties"]
        }
        assert (False, 1) in counts
        assert ((True, 2) in counts) == (name != "nor_nand_ties_iit4_2023")
        assert all(positive or number == 1 for positive, number in counts)

    # The Eq. 23 requirement binds on this fixture and its MIP cuts two
    # connections. Multiplying and dividing by the normalization must differ.
    sia = _load_fixture("logistic3_k8_iit4_2026")["sia"]
    assert sia["normalized_phi"] > 0
    assert sia["normalized_phi"] == pytest.approx(sia["phi"] / 2)


def test_basic_iit3_emd_sia_phi_matches_canonical_reference() -> None:
    """basic_iit3_emd's sia.phi matches the canonical reference."""
    fixture = _load_fixture("basic_iit3_emd")
    canonical = _load_canonical("basic_sia_phi_canonical")
    fixture_phi = fixture["sia"]["phi"]
    canonical_phi = canonical["canonical_target"]["sia_phi"]
    tolerance = canonical["canonical_target"]["tolerance"]
    assert abs(fixture_phi - canonical_phi) < tolerance, (
        f"basic_iit3_emd sia.phi {fixture_phi} does not match canonical "
        f"{canonical_phi} (tolerance {tolerance})"
    )


def test_basic_iit3_emd_tri_sia_phi_matches_canonical_reference() -> None:
    """basic_iit3_emd_tri's sia.phi matches the WEDGE_TRIPARTITION canonical reference."""
    fixture = _load_fixture("basic_iit3_emd_tri")
    canonical = _load_canonical("basic_tri_sia_phi_canonical")
    fixture_phi = fixture["sia"]["phi"]
    canonical_phi = canonical["canonical_target"]["sia_phi"]
    tolerance = canonical["canonical_target"]["tolerance"]
    assert abs(fixture_phi - canonical_phi) < tolerance, (
        f"basic_iit3_emd_tri sia.phi {fixture_phi} does not match canonical "
        f"{canonical_phi} (tolerance {tolerance})"
    )


@pytest.mark.parametrize(
    ("fixture_name", "canonical_name"),
    [
        ("rule110_iit3_emd", "rule110_sia_phi_canonical"),
        ("grid3_iit3_emd", "grid3_sia_phi_canonical"),
    ],
)
def test_iit3_emd_sia_phi_matches_pyphi_1x_reference(
    fixture_name: str, canonical_name: str
) -> None:
    """rule110/grid3 IIT 3.0 EMD sia.phi match the independent PyPhi 1.2.0 reference.

    Unlike ``basic``, these substrates are not published worked examples, so their
    only independent anchor is a genuine PyPhi 1.x IIT 3.0 SIA. The reference values
    were generated by ``scripts/gen_iit3_emd_oracle.py`` against pyphi==1.2.0 (whose
    correctness is itself controlled by reproducing the anchored ``basic`` value of
    2.3125). The sia.phi here depends on the load-bearing ``PURVIEW_SIZE`` purview
    tie-break; the reference pins the larger-purview resolution that both 2.0 and
    PyPhi 1.x's default produce.
    """
    fixture = _load_fixture(fixture_name)
    canonical = _load_canonical(canonical_name)
    fixture_phi = fixture["sia"]["phi"]
    canonical_phi = canonical["canonical_target"]["sia_phi"]
    tolerance = canonical["canonical_target"]["tolerance"]
    assert abs(fixture_phi - canonical_phi) < tolerance, (
        f"{fixture_name} sia.phi {fixture_phi} does not match the PyPhi 1.2.0 "
        f"reference {canonical_phi} (tolerance {tolerance})"
    )


def test_basic_iit3_emd_causes_and_effects_match_canonical_reference() -> None:
    """The cause and the effect of each mechanism have the φ of the reference.

    An error in them does not always change Φ. Several partitions can have the
    smallest φ, and the canonical order of the units decides which one is
    reported. The partition in the reference must have the same φ.
    """
    (fixture,) = (f for f in ALL_FIXTURES if f.name == "basic_iit3_emd")
    canonical = _load_canonical("basic_sia_phi_canonical")["canonical_target"]
    reference = canonical["mechanism_mip_partitions"]
    del reference["comment"]
    largest: dict[str, dict] = {}
    for mip in _load_fixture(fixture.name)["mechanism_mips"]:
        key = f"({','.join(map(str, mip['mechanism']))},)|{mip['direction']}"
        if key not in largest or mip["phi"] > largest[key]["phi"]:
            largest[key] = mip
    assert largest.keys() >= reference.keys()

    with fixture.config_context():
        system = System(fixture.build_substrate(), fixture.state)
        for key, expected in reference.items():
            mip = largest[key]
            assert mip["purview"] == expected["purview"], key
            for parts in (mip["partition"], expected["partition"]):
                phi = system.evaluate_partition(
                    Direction[mip["direction"]],
                    mip["mechanism"],
                    mip["purview"],
                    JointPartition(*(Part(tuple(m), tuple(p)) for m, p in parts)),
                ).phi
                assert phi == pytest.approx(expected["phi"], abs=1e-5), (key, parts)


def _current_commit_hash() -> str:
    """Return the current git commit hash (or empty string if unavailable)."""
    import subprocess

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return ""
