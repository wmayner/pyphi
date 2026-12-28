"""Every Displayable result type exports to a labeled pandas structure."""

from __future__ import annotations

import numpy as np
import pandas as pd

import pyphi
from pyphi import Substrate
from pyphi import examples
from pyphi.conf import config
from pyphi.conf import presets


def _one_row(frame):
    """The single row of a single object's ``to_pandas()`` frame."""
    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == 1
    return frame.iloc[0]


def test_sia_to_pandas_series_has_phi():
    substrate = examples.basic_substrate()
    state = examples.basic_state()
    with config.override(**presets.iit4_2023):
        sia = substrate.sia(state)
    s = _one_row(sia.to_pandas())
    assert float(s["phi"]) == float(sia.phi)


def test_tables_of_several_analyses_can_be_joined():
    """A missing number is NaN, so a column has the same type in every table."""
    integrated = pyphi.System(examples.basic_substrate(), examples.basic_state())
    reducible = pyphi.System(Substrate([[0.0, 0.0], [1.0, 1.0]] * 2), (1, 1))
    with config.override(**presets.iit4_2026):
        tables = [system.sia().to_pandas() for system in (integrated, reducible)]
    assert tables[0].partition_margin[0] >= 0
    # pandas warns if a missing number has another type, and warnings are errors here.
    joined = pd.concat(tables)
    assert joined.partition_margin.dtype == float
    assert np.isnan(joined.partition_margin.iloc[1])


def test_iit3_sia_to_pandas_series_has_phi():
    substrate = examples.basic_substrate()
    state = examples.basic_state()
    with config.override(**presets.iit3):
        sia = substrate.sia(state)
    s = _one_row(sia.to_pandas())
    assert float(s["phi"]) == float(sia.phi)


def test_complex_and_excluded_to_pandas_series():
    from pyphi.models.complex import Complex
    from pyphi.models.complex import ExcludedCandidate

    substrate = examples.basic_substrate()
    state = examples.basic_state()
    with config.override(**presets.iit4_2023):
        sia = substrate.sia(state)
    cx = Complex(sia, substrate, unit_indices=sia.unit_indices, is_maximal=True)
    s = _one_row(cx.to_pandas())
    assert float(s["phi"]) == float(sia.phi)
    assert bool(s["is_maximal"]) is True

    ec = ExcludedCandidate(unit_indices=(0, 1), phi=0.0)
    es = _one_row(ec.to_pandas())
    assert tuple(es["unit_indices"]) == (0, 1)


def test_ces_to_pandas_dataframe_of_distinctions():
    substrate = examples.basic_substrate()
    state = examples.basic_state()
    with config.override(**presets.iit4_2023):
        ces = substrate.ces(state)
    df = ces.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(ces.distinctions)


def test_relations_to_pandas_dataframe():
    # B and C both specify A in state 0, and are not related in any other way.
    with config.override(**presets.iit4_2023):
        relations = examples.basic_system().ces().relations.materialize()
    purview = {"purview": ("A",), "specified_state": (0,)}
    row = {"relata": (("B",), ("C",)), "phi": 0.125, "degree": 2, **purview}
    assert relations.to_pandas().to_dict("records") == [row]
    (relation,) = relations
    (face,) = relation.faces
    row = {**purview, "phi": 0.125, "degree": 2}
    assert face.to_pandas().to_dict("records") == [row]


def test_tables_have_values_of_built_in_types():
    # A Parquet file, for example, cannot store a type of PyPhi's own.
    from pyphi import actual

    with config.override(**presets.iit4_2023):
        system = examples.basic_system()
        ces = system.ces()
        complexes = system.substrate.complexes(system.state)
        account = actual.account(_or_gate_transition())
    relations = ces.relations.materialize()
    relation = next(iter(relations))
    face = next(iter(relation.faces))
    distinction = ces.distinctions[0]

    def values(cell):
        if not isinstance(cell, tuple):
            return [cell]
        return [value for part in cell for value in values(part)]

    for result in (
        *(ces.sia, ces, distinction, distinction.cause, relations, relation, face),
        *(complexes, complexes[0], account, account[0]),
    ):
        rows = result.to_pandas().to_dict("records")
        types = {type(v) for row in rows for cell in row.values() for v in values(cell)}
        assert types <= {str, bool, int, float, type(None)}, type(result).__name__


def _or_gate_transition():
    import numpy as np

    from pyphi import actual
    from pyphi.substrate import Substrate

    tpm = np.array(
        [
            [0, 0.5, 0.5],
            [0, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
        ]
    )
    cm = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]])
    substrate = Substrate(tpm, cm)
    return actual.Transition(substrate, (0, 1, 1), (1, 0, 0), (1, 2), (0,))


def test_ac_family_to_pandas():
    from pyphi import actual
    from pyphi.direction import Direction

    transition = _or_gate_transition()
    acsia = actual.sia(transition)
    s = _one_row(acsia.to_pandas())
    assert float(s["alpha"]) == float(acsia.alpha)

    account = actual.account(transition, Direction.CAUSE)
    df = account.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(account)

    link = account[0]
    ls = _one_row(link.to_pandas())
    assert float(ls["alpha"]) == float(link.alpha)
    _one_row(link._ria.to_pandas())


def test_factored_tpm_to_pandas_state_by_node():
    substrate = examples.basic_substrate()
    tpm = substrate.factored_tpm
    df = tpm.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert df.shape[1] == tpm.n_units  # one column per unit (binary)


def test_substrate_to_pandas_delegates_to_tpm():
    substrate = examples.basic_substrate()
    df = substrate.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert df.shape[1] == substrate.factored_tpm.n_units


def test_system_to_pandas_per_unit_state():
    from pyphi import System

    substrate = examples.basic_substrate()
    state = examples.basic_state()
    system = System(substrate, state)
    df = system.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(system.unit_indices)
    assert "state" in df.columns


def test_partition_to_pandas_cut_grid():
    substrate = examples.basic_substrate()
    state = examples.basic_state()
    with config.override(**presets.iit4_2023):
        sia = substrate.sia(state)
    partition = sia.partition
    df = partition.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == df.shape[1]  # square from x to grid


def test_unitstate_to_pandas_series():
    from pyphi.models.state_specification import UnitState

    us = UnitState(index=1, state=1, label="B")
    s = _one_row(us.to_pandas())
    assert int(s["state"]) == 1


def test_unit_to_pandas_series():
    system = examples.basic_system()
    s = _one_row(system.units[0].to_pandas())
    assert set(s.index) >= {"unit", "state"}


def test_every_displayable_has_to_pandas():
    import importlib
    import pkgutil

    import pyphi
    from pyphi.display.mixin import Displayable
    from pyphi.models.pandas import ToPandasMixin

    # Import every pyphi module so lazily-imported Displayable subclasses
    # (e.g. under pyphi.visualize) are registered before the subclass walk;
    # a bare `import pyphi` misses them. Optional-dependency modules that
    # are not installed are skipped.
    for module_info in pkgutil.walk_packages(pyphi.__path__, prefix="pyphi."):
        try:
            importlib.import_module(module_info.name)
        except ImportError:
            continue

    def all_subclasses(cls):
        out = set()
        for sub in cls.__subclasses__():
            out.add(sub)
            out |= all_subclasses(sub)
        return out

    hooks = ("to_pandas", "_to_pandas", "_pandas_record")
    missing = []
    for cls in all_subclasses(Displayable):
        if not cls.__module__.startswith("pyphi"):
            continue  # ignore test-only Displayable fixtures
        has_export = callable(getattr(cls, "to_pandas", None)) and any(
            getattr(cls, hook, None) is not getattr(ToPandasMixin, hook)
            and callable(getattr(cls, hook, None))
            for hook in hooks
        )
        if not has_export:
            missing.append(f"{cls.__module__}.{cls.__name__}")
    assert not missing, f"Displayable types without to_pandas: {sorted(missing)}"
